use itertools::Itertools;

use crate::{
    array::{ChunkIndex, TensorMetaData},
    coordinate::ChunkCoordinate,
    data::{Matrix, Vector, AABB},
    dim::*,
    dtypes::{DType, ElementType, StaticElementType},
    gpu::{Access, Stage},
    op_descriptor,
    operator::{DataParam, OpaqueOperator, OperatorDescriptor},
    operators::conv::BorderHandling,
    vulkan::{
        pipeline::{ComputePipelineBuilder, DescriptorConfig, DynPushConstants},
        shader::Shader,
        DstBarrierInfo, SrcBarrierInfo,
    },
};

use super::tensor::{EmbeddedTensorOperator, LODTensorOperator, TensorOperator};

/// Portable CPU-page resample used while a tensor closure has CPU handles but no selected WGPU
/// storage handle yet. It shares the bounded page, ownership, and ND mapping contract with the
/// portable recorder rather than reimplementing nearest-neighbour indexing in an operator.
pub fn portable_resample_cpu_page<T: crate::gpu::PortablePageScalar>(
    source_owner: u64,
    destination_owner: u64,
    layout: &crate::gpu::PortableResampleLayout,
    input: &[T],
) -> Option<Vec<T>> {
    crate::gpu::PortableTensorPage::resample_scalars(source_owner, destination_owner, layout, input)
}

/// Resample one complete scalar tensor page through the portable page contract.
///
/// This is intentionally a narrow scheduler bridge, rather than a replacement for the existing
/// Vulkan-backed `resample_transform`: the complete source and output tensors must fit portable
/// pages, while the source may be assembled from several normal CPU chunks. It gives the portable
/// backend an honest tensor-operator entry point while the general multi-page GPU migration is
/// still in progress. The scalar must have a lossless portable-word conversion; `u16` and `u32`
/// are currently supported.
pub fn portable_resample_cpu<
    D: DynDimension,
    T: crate::gpu::PortablePageScalar + crate::storage::Element,
>(
    input: TensorOperator<D, StaticElementType<T>>,
    output_size: TensorMetaData<D>,
) -> Result<TensorOperator<D, StaticElementType<T>>, crate::Error> {
    let layout = crate::gpu::PortableResampleLayout::new(
        input
            .metadata
            .dimensions
            .iter()
            .map(|extent| extent.raw)
            .collect(),
        output_size
            .dimensions
            .iter()
            .map(|extent| extent.raw)
            .collect(),
    )
    .ok_or_else(|| std::io::Error::other("portable scalar resample dimensions exceed one page"))?;

    Ok(TensorOperator::with_state(
        op_descriptor!(),
        Default::default(),
        output_size.clone(),
        (input, DataParam(layout), DataParam(output_size.clone())),
        |ctx, positions, _loc, (input, layout, output_size)| {
            async move {
                let input_dimensions = input
                    .metadata
                    .dimensions
                    .iter()
                    .map(|extent| extent.raw)
                    .collect::<Vec<_>>();
                let mut complete_input = vec![None; layout.input_words()];
                for index in input.metadata.chunk_indices() {
                    let chunk = ctx.submit(input.chunks.request(index)).await;
                    let info = input.metadata.chunk_info(index);
                    crate::operators::rechunk::copy_logical_chunk_into_complete_page(
                        &mut complete_input,
                        &chunk,
                        &input_dimensions,
                        &info
                            .begin()
                            .iter()
                            .map(|coordinate| coordinate.raw)
                            .collect::<Vec<_>>(),
                        &info
                            .logical_dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect::<Vec<_>>(),
                        &info
                            .mem_dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect::<Vec<_>>(),
                    )
                    .ok_or_else(|| {
                        std::io::Error::other(
                            "portable resample source chunk does not match metadata",
                        )
                    })?;
                }
                let input_page = complete_input
                    .into_iter()
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        std::io::Error::other(
                            "portable resample source chunks did not cover the input",
                        )
                    })?;
                for pos in positions {
                    let output_info = output_size.chunk_info(pos);
                    let chunk_layout = crate::gpu::PortableResampleLayout::with_output_chunk(
                        input_dimensions.clone(),
                        output_size
                            .dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect(),
                        output_info
                            .begin()
                            .iter()
                            .map(|coordinate| coordinate.raw)
                            .collect(),
                        output_info
                            .logical_dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect(),
                        output_info
                            .mem_dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect(),
                    )
                    .expect("validated portable output chunk");
                    let source_page = crate::gpu::PortableTensorPage::from_scalars(1, &input_page)
                        .ok_or_else(|| {
                            std::io::Error::other("portable scalar page conversion failed")
                        })?;
                    let output_page = if let Some(recorder) = ctx.portable_operator_recorder() {
                        let request = crate::gpu::PortableOperatorRequest::resample_nearest_nd(
                            1,
                            2,
                            &chunk_layout,
                        )
                        .expect("validated portable layout has non-aliasing owners");
                        recorder
                            .record_portable_page(request, source_page)
                            .map_err(std::io::Error::other)?
                    } else {
                        source_page.resample_with(2, &chunk_layout).ok_or_else(|| {
                            std::io::Error::other("portable scalar CPU page resample failed")
                        })?
                    };
                    let values = output_page.to_scalars().ok_or_else(|| {
                        std::io::Error::other("portable scalar page readback overflowed")
                    })?;

                    let mut output_slot = ctx
                        .submit(
                            ctx.alloc_slot_num_elements(pos, values.len())
                                .unwrap_value(),
                        )
                        .await;
                    let mut output_values = &mut *output_slot;
                    ctx.submit(ctx.spawn_compute(move || {
                        crate::data::write_slice_uninit(&mut output_values, &values);
                    }))
                    .await;

                    // The portable page layout and the allocated output have the same validated
                    // element count, and `write_slice_uninit` initializes every element.
                    unsafe { output_slot.initialized(*ctx) };
                }
                Ok(())
            }
            .into()
        },
    ))
}

/// A Palace `element_out_to_in` matrix as the portable affine layout's row-major `[g, 1]` form.
///
/// Palace stores homogeneous vectors as `[w, c0, c1, ..]` and its matrices act on that order, so
/// the translation lives in column 0 and the affine row is row 0. Returns `None` for a matrix
/// that is not affine (row 0 not `[1, 0, ..]`), which the portable contract refuses.
pub fn portable_affine_from_palace_matrix<D: LargerDim>(
    element_out_to_in: &Matrix<D::Larger, f32>,
) -> Option<[[f32; 4]; 4]> {
    let rank = element_out_to_in.dim().n().checked_sub(1)?;
    if rank == 0 || rank > 3 {
        return None;
    }
    if element_out_to_in.at(0, 0) != 1.0
        || (1..=rank).any(|column| element_out_to_in.at(0, column) != 0.0)
    {
        return None;
    }
    let mut out_to_in = [[0.0_f32; 4]; 4];
    for row in 0..4 {
        out_to_in[row][row] = 1.0;
    }
    for row in 0..rank {
        for column in 0..rank {
            out_to_in[row][column] = element_out_to_in.at(row + 1, column + 1);
        }
        out_to_in[row][3] = element_out_to_in.at(row + 1, 0);
    }
    Some(out_to_in)
}

/// Resample one complete scalar tensor page under an explicit affine transform, centre rounding
/// and border policy — the portable, page-bounded counterpart of [`resample_transform`].
///
/// It is a separate entry point on purpose. [`resample_transform`] keeps its multi-chunk page
/// tables and its backend's own `round`; this path takes the same matrix and border, states its
/// rounding as `floor(p + 0.5)`, and is held to the Vulkan operator by test rather than by
/// redirecting it. Like [`portable_resample_cpu`], the whole source must fit one page and may be
/// assembled from several CPU chunks; output chunks are produced individually with edge padding.
pub fn portable_resample_affine_cpu<
    D: LargerDim,
    T: crate::gpu::PortablePageScalar + crate::storage::Element,
>(
    input: TensorOperator<D, StaticElementType<T>>,
    output_size: TensorMetaData<D>,
    element_out_to_in: Matrix<D::Larger, f32>,
    border_handling: BorderHandling,
) -> Result<TensorOperator<D, StaticElementType<T>>, crate::Error> {
    let out_to_in =
        portable_affine_from_palace_matrix::<D>(&element_out_to_in).ok_or_else(|| {
            std::io::Error::other("portable affine resample requires an affine matrix")
        })?;
    let border = match border_handling {
        BorderHandling::Repeat => crate::gpu::PortableResampleBorder::Repeat,
        BorderHandling::Pad0 => crate::gpu::PortableResampleBorder::Pad0,
    };
    let input_dimensions = input
        .metadata
        .dimensions
        .iter()
        .map(|extent| extent.raw)
        .collect::<Vec<_>>();
    let output_dimensions = output_size
        .dimensions
        .iter()
        .map(|extent| extent.raw)
        .collect::<Vec<_>>();
    let layout = crate::gpu::PortableAffineResampleLayout::new(
        input_dimensions.clone(),
        output_dimensions.clone(),
        out_to_in,
        border,
    )
    .ok_or_else(|| std::io::Error::other("portable affine resample dimensions exceed one page"))?;

    Ok(TensorOperator::with_state(
        op_descriptor!(),
        Default::default(),
        output_size.clone(),
        (input, DataParam(layout), DataParam(output_size.clone())),
        |ctx, positions, _loc, (input, layout, output_size)| {
            async move {
                let input_dimensions = layout.input_dimensions().to_vec();
                let output_dimensions = layout.output_dimensions().to_vec();
                let out_to_in = layout.out_to_in();
                let border = layout.border();
                let mut complete_input = vec![None; layout.input_words()];
                for index in input.metadata.chunk_indices() {
                    let chunk = ctx.submit(input.chunks.request(index)).await;
                    let info = input.metadata.chunk_info(index);
                    crate::operators::rechunk::copy_logical_chunk_into_complete_page(
                        &mut complete_input,
                        &chunk,
                        &input_dimensions,
                        &info
                            .begin()
                            .iter()
                            .map(|coordinate| coordinate.raw)
                            .collect::<Vec<_>>(),
                        &info
                            .logical_dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect::<Vec<_>>(),
                        &info
                            .mem_dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect::<Vec<_>>(),
                    )
                    .ok_or_else(|| {
                        std::io::Error::other(
                            "portable affine resample source chunk does not match metadata",
                        )
                    })?;
                }
                let input_page = complete_input
                    .into_iter()
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        std::io::Error::other(
                            "portable affine resample source chunks did not cover the input",
                        )
                    })?;
                for pos in positions {
                    let output_info = output_size.chunk_info(pos);
                    let chunk_layout = crate::gpu::PortableAffineResampleLayout::with_output_chunk(
                        input_dimensions.clone(),
                        output_dimensions.clone(),
                        out_to_in,
                        border,
                        output_info
                            .begin()
                            .iter()
                            .map(|coordinate| coordinate.raw)
                            .collect(),
                        output_info
                            .logical_dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect(),
                        output_info
                            .mem_dimensions
                            .iter()
                            .map(|extent| extent.raw)
                            .collect(),
                    )
                    .expect("validated portable output chunk");
                    let source_page = crate::gpu::PortableTensorPage::from_scalars(1, &input_page)
                        .ok_or_else(|| {
                            std::io::Error::other("portable scalar page conversion failed")
                        })?;
                    let output_page = if let Some(recorder) = ctx.portable_operator_recorder() {
                        let request = crate::gpu::PortableOperatorRequest::resample_affine_nd(
                            1,
                            2,
                            &chunk_layout,
                        )
                        .expect("validated portable layout has non-aliasing owners");
                        recorder
                            .record_portable_page(request, source_page)
                            .map_err(std::io::Error::other)?
                    } else {
                        source_page
                            .resample_affine_with(2, &chunk_layout)
                            .ok_or_else(|| {
                                std::io::Error::other(
                                    "portable scalar CPU page affine resample failed",
                                )
                            })?
                    };
                    let values = output_page.to_scalars().ok_or_else(|| {
                        std::io::Error::other("portable scalar page readback overflowed")
                    })?;

                    let mut output_slot = ctx
                        .submit(
                            ctx.alloc_slot_num_elements(pos, values.len())
                                .unwrap_value(),
                        )
                        .await;
                    let mut output_values = &mut *output_slot;
                    ctx.submit(ctx.spawn_compute(move || {
                        crate::data::write_slice_uninit(&mut output_values, &values);
                    }))
                    .await;

                    // The portable page layout and the allocated output have the same validated
                    // element count, and `write_slice_uninit` initializes every element.
                    unsafe { output_slot.initialized(*ctx) };
                }
                Ok(())
            }
            .into()
        },
    ))
}

/// Dynamically typed entry point for the transform-compatible portable resample, the
/// counterpart of [`portable_resample_dynamic`].
pub fn portable_resample_affine_dynamic<D: LargerDim>(
    input: TensorOperator<D, DType>,
    output_size: TensorMetaData<D>,
    element_out_to_in: Matrix<D::Larger, f32>,
    border_handling: BorderHandling,
) -> Result<TensorOperator<D, DType>, crate::Error> {
    match input.dtype().scalar {
        crate::dtypes::ScalarType::U16 if input.dtype().is_scalar() => {
            let typed: TensorOperator<D, StaticElementType<u16>> = input.try_into()?;
            Ok(portable_resample_affine_cpu(
                typed,
                output_size,
                element_out_to_in,
                border_handling,
            )?
            .into())
        }
        crate::dtypes::ScalarType::U32 if input.dtype().is_scalar() => {
            let typed: TensorOperator<D, StaticElementType<u32>> = input.try_into()?;
            Ok(portable_resample_affine_cpu(
                typed,
                output_size,
                element_out_to_in,
                border_handling,
            )?
            .into())
        }
        _ => Err(std::io::Error::other(
            "portable affine resample requires a scalar u16 or u32 tensor",
        )
        .into()),
    }
}

/// Whether [`select_resample_transform`] would take the portable path: a lossless scalar
/// (`u16`/`u32`) tensor whose complete input and output each fit one portable page, under a
/// matrix and rank the portable layout admits. Exposed so the decision can be inspected and
/// tested apart from the operators it chooses between.
pub fn portable_resample_transform_admits<D: LargerDim>(
    input: &TensorOperator<D, DType>,
    output_size: &TensorMetaData<D>,
    element_out_to_in: &Matrix<D::Larger, f32>,
    border_handling: BorderHandling,
) -> bool {
    let lossless = input.dtype().is_scalar()
        && matches!(
            input.dtype().scalar,
            crate::dtypes::ScalarType::U16 | crate::dtypes::ScalarType::U32
        );
    let Some(out_to_in) = portable_affine_from_palace_matrix::<D>(element_out_to_in) else {
        return false;
    };
    let border = match border_handling {
        BorderHandling::Repeat => crate::gpu::PortableResampleBorder::Repeat,
        BorderHandling::Pad0 => crate::gpu::PortableResampleBorder::Pad0,
    };
    lossless
        && crate::gpu::PortableAffineResampleLayout::new(
            input.metadata.dimensions.iter().map(|e| e.raw).collect(),
            output_size.dimensions.iter().map(|e| e.raw).collect(),
            out_to_in,
            border,
        )
        .is_some()
}

/// The scheduler decision for a transform-compatible resample, in the same shape as the rechunk
/// and floor-nearest selections: the portable affine path for an admitted page
/// ([`portable_resample_transform_admits`]), the general Vulkan [`resample_transform`] for
/// everything else. The two agree by contract except on exact rounding ties (see
/// [`crate::gpu::PortableAffineResampleLayout`]); nothing is redirected silently — this is the
/// one place the choice is made, and callers that want a specific path call it directly.
pub fn select_resample_transform<D: LargerDim>(
    input: TensorOperator<D, DType>,
    output_size: TensorMetaData<D>,
    element_out_to_in: Matrix<D::Larger, f32>,
    border_handling: BorderHandling,
) -> Result<TensorOperator<D, DType>, crate::Error> {
    if portable_resample_transform_admits(&input, &output_size, &element_out_to_in, border_handling)
    {
        portable_resample_affine_dynamic(input, output_size, element_out_to_in, border_handling)
    } else {
        Ok(resample_transform(
            input,
            output_size,
            element_out_to_in,
            border_handling,
        ))
    }
}

/// Compatibility spelling for the first consumer of [`portable_resample_cpu`].
pub fn portable_resample_u16_cpu<D: DynDimension>(
    input: TensorOperator<D, StaticElementType<u16>>,
    output_size: TensorMetaData<D>,
) -> Result<TensorOperator<D, StaticElementType<u16>>, crate::Error> {
    portable_resample_cpu(input, output_size)
}

/// Dynamically typed entry point for the bounded scalar portable resample contract.
///
/// This deliberately remains separate from [`resample_transform`].  The portable layout uses
/// floor-based nearest-neighbour coordinates, whereas the long-standing transform operator
/// rounds arbitrary transformed coordinates and supports borders and multiple chunks.  A caller
/// can therefore opt into this exact portable contract without accidentally changing the pixel
/// semantics of the general Vulkan operator.
pub fn portable_resample_dynamic<D: DynDimension>(
    input: TensorOperator<D, DType>,
    output_size: TensorMetaData<D>,
) -> Result<TensorOperator<D, DType>, crate::Error> {
    match input.dtype().scalar {
        crate::dtypes::ScalarType::U16 if input.dtype().is_scalar() => {
            let typed: TensorOperator<D, StaticElementType<u16>> = input.try_into()?;
            Ok(portable_resample_cpu(typed, output_size)?.into())
        }
        crate::dtypes::ScalarType::U32 if input.dtype().is_scalar() => {
            let typed: TensorOperator<D, StaticElementType<u32>> = input.try_into()?;
            Ok(portable_resample_cpu(typed, output_size)?.into())
        }
        _ => Err(std::io::Error::other(
            "portable dynamic resample requires a scalar u16 or u32 tensor",
        )
        .into()),
    }
}

#[cfg(test)]
mod portable_tests {
    use super::*;
    use crate::{
        data::{GlobalCoordinate, LocalCoordinate},
        operators::rechunk::portable_rechunk_cpu,
    };

    /// The selection is observable through operator identity: an admitted `u16` page resolves
    /// to the portable affine operator, and its values are the oracle's; an `f32` tensor and a
    /// `u16` tensor beyond one page keep the Vulkan operator, values equal to a direct
    /// `resample_transform`.
    #[test]
    fn select_resample_transform_takes_the_portable_path_only_for_an_admitted_page() {
        use crate::operator::OpaqueOperator;
        let shift = Matrix::from_translation(Vector::<D2, f32>::from([1.0, -2.0]));
        let output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([3, 5]));

        let small: TensorOperator<D2, DType> = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([3, 5]),
            (0..15).map(|value| value as u16).collect(),
        )
        .unwrap()
        .into();
        assert!(portable_resample_transform_admits(
            &small,
            &output_size,
            &shift,
            BorderHandling::Pad0
        ));
        let selected = select_resample_transform(
            small.clone(),
            output_size.clone(),
            shift.clone(),
            BorderHandling::Pad0,
        )
        .unwrap();
        let portable = portable_resample_affine_dynamic(
            small.clone(),
            output_size.clone(),
            shift.clone(),
            BorderHandling::Pad0,
        )
        .unwrap();
        let vulkan = resample_transform(
            small.clone(),
            output_size.clone(),
            shift.clone(),
            BorderHandling::Pad0,
        );
        assert_eq!(selected.chunks.op_id(), portable.chunks.op_id());
        assert_ne!(selected.chunks.op_id(), vulkan.chunks.op_id());
        let typed: TensorOperator<D2, StaticElementType<u16>> = selected.try_into().unwrap();
        crate::test_util::compare_tensor_fn(typed, |actual| {
            let expected: [u16; 15] = [0, 0, 5, 6, 7, 0, 0, 10, 11, 12, 0, 0, 0, 0, 0];
            for (value, expected) in actual.iter_mut().zip(expected) {
                *value = expected;
            }
        });

        // Not lossless: keeps Vulkan.
        let floats: TensorOperator<D2, DType> = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([3, 5]),
            (0..15).map(|value| value as f32).collect(),
        )
        .unwrap()
        .into();
        assert!(!portable_resample_transform_admits(
            &floats,
            &output_size,
            &shift,
            BorderHandling::Pad0
        ));
        let selected = select_resample_transform(
            floats.clone(),
            output_size.clone(),
            shift.clone(),
            BorderHandling::Pad0,
        )
        .unwrap();
        let vulkan = resample_transform(
            floats,
            output_size.clone(),
            shift.clone(),
            BorderHandling::Pad0,
        );
        assert_eq!(selected.chunks.op_id(), vulkan.chunks.op_id());
        let typed: TensorOperator<D2, StaticElementType<f32>> = selected.try_into().unwrap();
        crate::test_util::compare_tensor(typed, vulkan.try_into().unwrap());

        // Beyond one page: keeps Vulkan. 1025 x 1024 words exceeds the 4 MiB page by one row.
        let big_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([1025, 1024]));
        let big: TensorOperator<D2, DType> = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([1025, 1024]),
            vec![7_u16; 1025 * 1024],
        )
        .unwrap()
        .into();
        assert!(!portable_resample_transform_admits(
            &big,
            &big_size,
            &shift,
            BorderHandling::Pad0
        ));
        let selected = select_resample_transform(
            big.clone(),
            big_size.clone(),
            shift.clone(),
            BorderHandling::Pad0,
        )
        .unwrap();
        assert_eq!(
            selected.chunks.op_id(),
            resample_transform(big, big_size, shift, BorderHandling::Pad0)
                .chunks
                .op_id()
        );
    }

    /// The portable affine oracle against Palace's own Vulkan `resample_transform`, on the same
    /// matrix and border. The centre-based rescale of 3x5 into 2x3 lands on `0.25, 1.75` and
    /// `0.33, 2.0, 3.67` — nothing on a tie, where GLSL's `round` is unspecified — and a
    /// translation under `Pad0` pushes two rows and one column outside.
    #[test]
    fn portable_affine_resample_oracle_matches_vulkan_resample_transform() {
        let input_size = TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([3, 5]));
        let values: Vec<u32> = (0..15).collect();
        let input =
            TensorOperator::from_vec(Vector::<D2, GlobalCoordinate>::from([3, 5]), values.clone())
                .unwrap();

        let output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 3]));
        let rescale = resample_rescale_mat(input_size.clone(), output_size.clone());
        let oracle = crate::gpu::PortableAffineResampleLayout::new(
            vec![3, 5],
            vec![2, 3],
            portable_affine_from_palace_matrix::<D2>(&rescale).unwrap(),
            crate::gpu::PortableResampleBorder::Repeat,
        )
        .unwrap()
        .resample_words(&values)
        .unwrap();
        assert_eq!(oracle, [0, 2, 4, 10, 12, 14]);
        let vulkan =
            resample_transform(input.clone(), output_size, rescale, BorderHandling::Repeat);
        crate::test_util::compare_tensor_fn(vulkan, |actual| {
            for (value, expected) in actual.iter_mut().zip(&oracle) {
                *value = *expected;
            }
        });

        let shift = Matrix::from_translation(Vector::<D2, f32>::from([1.0, -2.0]));
        let oracle = crate::gpu::PortableAffineResampleLayout::new(
            vec![3, 5],
            vec![3, 5],
            portable_affine_from_palace_matrix::<D2>(&shift).unwrap(),
            crate::gpu::PortableResampleBorder::Pad0,
        )
        .unwrap()
        .resample_words(&values)
        .unwrap();
        assert_eq!(oracle, [0, 0, 5, 6, 7, 0, 0, 10, 11, 12, 0, 0, 0, 0, 0]);
        let vulkan = resample_transform(input, input_size, shift, BorderHandling::Pad0);
        crate::test_util::compare_tensor_fn(vulkan, |actual| {
            for (value, expected) in actual.iter_mut().zip(&oracle) {
                *value = *expected;
            }
        });
    }

    /// The bridge operator produces the oracle's words through the ordinary chunked scheduler
    /// path, with the layout rebuilt per output chunk and edge padding on the last one.
    #[test]
    fn portable_affine_resample_operator_writes_chunked_output_like_the_oracle() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([3, 5]),
            (0..15).map(|value| value as u16).collect(),
        )
        .unwrap();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([3, 5]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([2, 3]);
        let shift = Matrix::from_translation(Vector::<D2, f32>::from([1.0, -2.0]));
        let output =
            portable_resample_affine_cpu(input, output_size, shift, BorderHandling::Pad0).unwrap();
        crate::test_util::compare_tensor_fn(output, |actual| {
            let expected: [u16; 15] = [0, 0, 5, 6, 7, 0, 0, 10, 11, 12, 0, 0, 0, 0, 0];
            for (value, expected) in actual.iter_mut().zip(expected) {
                *value = expected;
            }
        });
        assert!(
            portable_affine_from_palace_matrix::<D2>(&Matrix::<D3, f32>::from_fn(|row, column| {
                if row == 0 && column == 1 {
                    0.5
                } else {
                    f32::from(u8::from(row == column))
                }
            }))
            .is_none()
        );
    }

    #[test]
    fn portable_cpu_page_resample_uses_the_shared_nd_layout() {
        let layout = crate::gpu::PortableResampleLayout::new(vec![2, 4], vec![2, 2]).unwrap();
        let input: Vec<u16> = (0..8).collect();
        assert_eq!(
            portable_resample_cpu_page(1, 2, &layout, &input),
            Some(vec![0, 2, 4, 6])
        );
        assert_eq!(
            portable_resample_cpu_page::<u16>(1, 2, &layout, &input[..7]),
            None
        );
    }

    #[test]
    fn portable_u16_operator_resamples_a_complete_cpu_tensor_page() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap();
        let output = portable_resample_u16_cpu(
            input,
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 2])),
        )
        .unwrap();

        crate::test_util::compare_tensor_fn(output, |values| {
            for (value, expected) in values.iter_mut().zip([0, 2, 4, 6]) {
                *value = expected;
            }
        });
    }

    #[test]
    fn portable_u32_operator_uses_the_same_scalar_page_scheduler_path() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0_u32..8).collect(),
        )
        .unwrap();
        let output = portable_resample_cpu(
            input,
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 2])),
        )
        .unwrap();

        crate::test_util::compare_tensor_fn(output, |values| {
            for (value, expected) in values.iter_mut().zip([0, 2, 4, 6]) {
                *value = expected;
            }
        });
    }

    #[test]
    fn portable_resample_assembles_multiple_padded_source_chunks() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap();
        let mut split_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        split_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 3]);
        let split = portable_rechunk_cpu(input, split_size).unwrap();
        let output = portable_resample_cpu(
            split,
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 2])),
        )
        .unwrap();

        crate::test_util::compare_tensor_fn(output, |values| {
            for (value, expected) in values.iter_mut().zip([0, 2, 4, 6]) {
                *value = expected;
            }
        });
    }

    #[test]
    fn portable_resample_writes_chunked_output_with_edge_padding() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 3]);
        let output = portable_resample_cpu(input, output_size).unwrap();
        let mut runtime = crate::runtime::RunTime::build()
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();
        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let mut values = Vec::new();
                    for index in 0..output.metadata.num_chunks() {
                        values.extend_from_slice(
                            &ctx.submit(output.chunks.request(ChunkIndex(index as u64)))
                                .await,
                        );
                    }
                    assert_eq!(values, [0, 1, 2, 3, 0, 0, 4, 5, 6, 7, 0, 0]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    fn portable_dynamic_resample_round_trips_the_public_dtype_boundary() {
        let input: TensorOperator<D2, DType> = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u32).collect(),
        )
        .unwrap()
        .into();
        let output: TensorOperator<D2, StaticElementType<u32>> = portable_resample_dynamic(
            input,
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 2])),
        )
        .unwrap()
        .try_into()
        .unwrap();

        crate::test_util::compare_tensor_fn(output, |values| {
            for (value, expected) in values.iter_mut().zip([0, 2, 4, 6]) {
                *value = expected;
            }
        });
    }

    #[test]
    fn portable_dynamic_resample_accepts_a_bounded_multi_chunk_source() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0_u32..8).collect(),
        )
        .unwrap();
        let mut split_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        split_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 3]);
        let split: TensorOperator<D2, DType> =
            portable_rechunk_cpu(input, split_size).unwrap().into();
        let output: TensorOperator<D2, StaticElementType<u32>> = portable_resample_dynamic(
            split,
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 2])),
        )
        .unwrap()
        .try_into()
        .unwrap();

        crate::test_util::compare_tensor_fn(output, |values| {
            for (value, expected) in values.iter_mut().zip([0, 2, 4, 6]) {
                *value = expected;
            }
        });
    }
}

pub fn resample_rescale_mat<'op, D: LargerDim>(
    input_size: TensorMetaData<D>,
    output_size: TensorMetaData<D>,
) -> Matrix<D::Larger, f32> {
    let to_input_center =
        Matrix::from_translation(Vector::<D, f32>::fill_with_len(-0.5, input_size.dim().n()));
    let rescale = Matrix::from_scale(
        &(&input_size.dimensions.raw().f32() / &output_size.dimensions.raw().f32()),
    )
    .to_homogeneous();
    let to_output_center =
        Matrix::from_translation(Vector::<D, f32>::fill_with_len(0.5, input_size.dim().n()));
    let out = to_input_center * &rescale * &to_output_center;

    out
}

pub fn resample<'op, D: LargerDim, T: ElementType>(
    input: EmbeddedTensorOperator<D, T>,
    output_size: TensorMetaData<D>,
) -> EmbeddedTensorOperator<D, T> {
    let mat = resample_rescale_mat(input.metadata.clone(), output_size.clone());
    let inner = resample_transform(
        input.inner,
        output_size.clone(),
        mat.clone(),
        crate::operators::conv::BorderHandling::Repeat,
    );
    let mut embedding_data = input.embedding_data;

    // We know that mat is only an affine transformation, so we can extract the scaling
    // parts directly.
    let scale_mat = mat.to_scaling_part();
    let scale =
        Vector::<D, f32>::try_from_fn_and_len(output_size.dim().n(), |i| scale_mat.at(i, i))
            .unwrap();
    embedding_data.spacing = embedding_data.spacing * scale;

    EmbeddedTensorOperator {
        inner,
        embedding_data,
    }
}

pub fn smooth_downsample<'op, D: LargerDim, T: ElementType>(
    input: EmbeddedTensorOperator<D, T>,
    output_size: TensorMetaData<D>,
) -> EmbeddedTensorOperator<D, T> {
    const DOWNSAMPLE_SCALE_MULT: f32 = 0.5;
    let scale = {
        let s_in = input.metadata.dimensions.raw().f32();
        let s_out = output_size.dimensions.raw().f32();

        let downsample_factor = s_in / s_out;
        let stddev = downsample_factor.scale(DOWNSAMPLE_SCALE_MULT);
        stddev
    };

    let mut v = input;
    for dim in (0..v.dim().n()).rev() {
        let scale = scale[dim];
        if scale != DOWNSAMPLE_SCALE_MULT {
            let kernel = crate::operators::kernels::gauss(scale);
            v = v.map_inner(|v| {
                crate::operators::conv::convolution_1d(
                    v,
                    kernel,
                    dim,
                    crate::operators::conv::BorderHandling::Repeat,
                )
            });
        }
    }

    resample(v, output_size)
}

#[derive(Copy, Clone)]
pub enum DownsampleStep {
    Ignore,
    Fixed(f32),
    Synchronized(f32),
}

pub fn coarser_lod_md<D: LargerDim, E: ElementType>(
    input: &EmbeddedTensorOperator<D, E>,
    steps: Vector<D, DownsampleStep>,
) -> TensorMetaData<D> {
    assert_eq!(input.dim().n(), steps.len());

    let e = input.embedding_data.clone();
    let m = input.metadata.clone();

    let synchronized_mask = steps.map(|f| matches!(f, DownsampleStep::Synchronized(_)));
    let raw_factors = steps.map(|f| match f {
        DownsampleStep::Ignore => 1.0,
        DownsampleStep::Fixed(f) => f,
        DownsampleStep::Synchronized(f) => f,
    });

    let dim_in_chunks = input.metadata.dimension_in_chunks();

    let raw_factors = raw_factors.zip(
        &dim_in_chunks,
        |f, n_chunks| {
            if n_chunks.raw == 1 {
                1.0
            } else {
                f
            }
        },
    );

    assert!(raw_factors.hmin() >= 1.0);

    let new_spacing_raw = e.spacing.clone() * raw_factors;

    let progressing = synchronized_mask.zip(&dim_in_chunks, |sync, nc| sync && nc.raw > 1);

    let min_default = f32::MAX;
    let smallest_synchronized = new_spacing_raw
        .iter()
        .zip(progressing.iter())
        .filter(|(_f, m)| **m)
        .map(|(f, _m)| *f)
        .fold(min_default, |a, b| a.min(b));

    let new_spacing = new_spacing_raw.zip(&e.spacing, |new, old| (new, old)).zip(
        &synchronized_mask,
        |(new, old), sync| {
            if sync && smallest_synchronized != min_default {
                old.max(smallest_synchronized)
            } else {
                new
            }
        },
    );

    let element_ratio = e.spacing / new_spacing;
    let new_dimensions = (m.dimensions.raw().f32() * element_ratio)
        .map(|v| v.ceil() as u32)
        .global();
    TensorMetaData {
        dimensions: new_dimensions,
        chunk_size: m.chunk_size,
    }
}

pub fn can_reduce_further<D: DynDimension>(
    chunk_dim: &Vector<D, ChunkCoordinate>,
    steps: &Vector<D, DownsampleStep>,
) -> bool {
    let reducing_mask = steps.map(|f| !matches!(f, DownsampleStep::Ignore));

    chunk_dim
        .iter()
        .zip(reducing_mask.iter())
        .filter(|(_nc, reducing)| **reducing)
        .any(|(nc, _r)| nc.raw > 1)
}

pub fn create_lod<D: LargerDim, T: ElementType>(
    input: EmbeddedTensorOperator<D, T>,
    steps: Vector<D, DownsampleStep>,
) -> LODTensorOperator<D, T> {
    let mut levels = Vec::new();
    let mut current = input;

    levels.push(current.clone());

    while can_reduce_further(&current.metadata.dimension_in_chunks(), &steps) {
        let new_md = coarser_lod_md(&current, steps.clone());

        //TODO: Maybe we do not want to hardcode this. It would also be easy to offer something
        //like "cache everything but the highest resolution layer" on LODTensorOperator
        current = smooth_downsample(current, new_md.clone()).cache();
        levels.push(current.clone());
    }

    LODTensorOperator { levels }
}

pub fn resample_transform<D: LargerDim, T: ElementType>(
    input: TensorOperator<D, T>,
    output_size: TensorMetaData<D>,
    element_out_to_in: Matrix<D::Larger, f32>,
    border_handling: BorderHandling,
) -> TensorOperator<D, T> {
    let nd = input.dim().n();

    let push_constants = DynPushConstants::new()
        .mat::<f32>(nd + 1, "transform")
        .vec::<u32>(nd, "chunk_dim_in")
        .vec::<u32>(nd, "vol_dim_in")
        .vec::<u32>(nd, "mem_size_out")
        .vec::<u32>(nd, "out_begin")
        .scalar::<u64>("page_table_root");

    const SHADER: &'static str = r#"
#include <util.glsl>
#include <mat.glsl>
#include <vec.glsl>
#include <util.glsl>
#include <size_util.glsl>

#define BRICK_MEM_SIZE BRICK_MEM_SIZE_IN
#include <sample.glsl>
#undef BRICK_MEM_SIZE

#if T_DIM==1
#define T_Sample T_SCALAR
#else
declare_chunk_type_array(T_SCALAR, T_DIM)
#define T_Sample ChunkArrayType(T_SCALAR, T_DIM)
#endif

layout(std430, binding = 0) buffer OutputBuffer{
    T values[];
} outputData;

declare_push_consts(consts);

void main() {
    uint gID = global_position_linear;

    if(gID >= hmul(consts.mem_size_out)) {
        return;
    }

    uint[N] out_brick_pos = from_linear(gID, consts.mem_size_out);

    uint[N] global_pos = add(out_brick_pos, consts.out_begin);
    float[N] sample_pos = from_homogeneous(mul(consts.transform, to_homogeneous(to_float(global_pos))));
    map(N, sample_pos, sample_pos, round);
#ifdef BORDER_HANDLE_REPEAT
    sample_pos = clamp(sample_pos, fill(sample_pos, 0.0), sub(to_float(consts.vol_dim_in), fill(sample_pos, 1)));
#endif

    T default_val;
    DEFAULT_VAL_INIT

    PageTablePage page_table_root = PageTablePage(consts.page_table_root);

    TensorMetaData(N) m_in;
    m_in.dimensions = consts.vol_dim_in;
    m_in.chunk_size = consts.chunk_dim_in;

    ChunkSampleState sample_state = init_chunk_sample_state();

    T sampled_intensity;
    try_sample(T_Sample, N, sample_pos, m_in, page_table_root, UseTableType(0UL), 0, sample_state, sampled_intensity);

    if(sample_state.result == SAMPLE_RES_FOUND) {
        // Nothing to do!
    } else if(sample_state.result == SAMPLE_RES_NOT_PRESENT) {
        // This SHOULD not happen...
        sampled_intensity = default_val;
    } else /* SAMPLE_RES_OUTSIDE */ {
        // Should also not happen due to clamping
        sampled_intensity = default_val;
    }

    outputData.values[gID] = sampled_intensity;
}
"#;

    TensorOperator::with_state(
        op_descriptor!(),
        input.dtype(),
        output_size.clone(),
        (
            input,
            DataParam(output_size),
            DataParam(element_out_to_in),
            DataParam(border_handling),
            DataParam(push_constants),
        ),
        move |ctx,
              mut positions,
              loc,
              (input, output_size, element_out_to_in, border_handling, push_constants)| {
            async move {
                let device = ctx.preferred_device(loc);

                let dst_info =
                    DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ);

                let nd = input.dim().n();
                let dtype_dyn: DType = input.dtype().into();

                let m_in = &input.metadata;
                let m_out = output_size;

                let num_chunks = m_in.dimension_in_chunks().hmul();

                let pipeline = device.request_state(
                    (
                        &push_constants,
                        num_chunks,
                        m_in.chunk_size.hmul(),
                        nd,
                        dtype_dyn,
                        border_handling,
                    ),
                    |device, (push_constants, num_chunks, mem_size, nd, dtype_dyn, border_handling)| {
                        let default_val_init = if dtype_dyn.vec_size() == 1 {
                            "default_val = T(0);".to_owned()
                        } else {
                            let mut s = String::new();
                            for i in 0..dtype_dyn.vec_size() {
                                s.push_str(&format!(
                                    "default_val[{}] = {}(0);",
                                    i,
                                    dtype_dyn.scalar.glsl_type()
                                ));
                            }
                            s
                        };
                        ComputePipelineBuilder::new( {
                            let s = Shader::new(SHADER)
                                .define("NUM_CHUNKS", num_chunks)
                                .define("BRICK_MEM_SIZE_IN", mem_size)
                                .define("N", nd)
                                .define("T", dtype_dyn.glsl_type())
                                .define("T_SCALAR", dtype_dyn.scalar.glsl_type())
                                .define("T_DIM", dtype_dyn.size)
                                .define("DEFAULT_VAL_INIT", default_val_init)
                                .push_const_block_dyn(&push_constants)
                                .ext(dtype_dyn.glsl_ext())
                                .ext(Some(crate::vulkan::shader::ext::SCALAR_BLOCK_LAYOUT))
                                .ext(Some(crate::vulkan::shader::ext::BUFFER_REFERENCE))
                                .ext(Some(crate::vulkan::shader::ext::INT64_TYPES))
                                .ext(Some(crate::vulkan::shader::ext::INT64_ATOMICS));

                            match **border_handling {
                                BorderHandling::Repeat => s.define("BORDER_HANDLE_REPEAT", 1),
                                BorderHandling::Pad0 => s.define("BORDER_HANDLE_PAD0", 1),
                            }
                        })
                        .use_push_descriptor(true)
                        .build(device)
                    },
                )?;
                positions.sort();

                let _ = ctx
                    .run_unordered(positions.into_iter().map(move |pos| {
                        async move {
                            let out_info = m_out.chunk_info(pos);
                            let pos_vec = m_out.chunk_pos_from_index(pos);
                            assert!(pos_vec
                                .zip(&m_out.dimension_in_chunks(), |l, r| l < r)
                                .all());
                            let out_begin = out_info.begin();
                            let out_end = out_info.end();

                            let aabb = AABB::new(
                                &out_begin.map(|v| v.raw as f32),
                                &out_end.map(|v| (v.raw - 1) as f32),
                            );
                            let aabb = aabb.transform(&element_out_to_in);

                            let out_begin =
                                aabb.lower().map(|v| v.floor().max(0.0) as u32).global();
                            let out_end = aabb.upper().map(|v| v.ceil() as u32).global();

                            let in_begin_brick = m_in.chunk_pos(&out_begin);
                            let in_end_brick = m_in
                                .chunk_pos(&out_end)
                                .zip(&m_in.dimension_in_chunks(), |l, r| l.min(r - 1u32));

                            let in_brick_positions = (0..nd)
                                .into_iter()
                                .map(|i| in_begin_brick[i].raw..=in_end_brick[i].raw)
                                .multi_cartesian_product()
                                .map(|coordinates| {
                                    Vector::<D, ChunkCoordinate>::try_from(coordinates).unwrap()
                                })
                                .collect::<Vec<_>>();

                            let intersecting_bricks = ctx
                                .submit(ctx.group(in_brick_positions.iter().map(|pos| {
                                    input.chunks.request_gpu(
                                        device.id,
                                        m_in.chunk_index(pos),
                                        DstBarrierInfo::from_semantics(
                                            Stage::COMPUTE_SHADER,
                                            Access::SHADER_READ,
                                        ),
                                    )
                                })))
                                .await;

                            let gpu_brick_out = ctx
                                .submit(ctx.alloc_slot_gpu(device, pos, &m_out.chunk_size))
                                .await;

                            // TODO: It would be nice to share the chunk_index between requests, but then
                            // we never free any chunks and run out of memory. Maybe when/if we have a
                            // better approach for indices this can be revisited.
                            let page_table = device
                                .storage
                                .get_page_table(
                                    *ctx,
                                    device,
                                    input.chunks.operator_descriptor(),
                                    dst_info,
                                )
                                .await;

                            let out_info = m_out.chunk_info(pos);

                            let pos_and_chunk = intersecting_bricks
                                .into_iter()
                                .zip(in_brick_positions.into_iter())
                                .map(|(gpu_brick_in, in_brick_pos)| {
                                    let brick_pos_linear = crate::data::to_linear(
                                        &in_brick_pos,
                                        &m_in.dimension_in_chunks(),
                                    );
                                    (ChunkIndex(brick_pos_linear as u64), gpu_brick_in)
                                })
                            .collect();
                            page_table.insert(*ctx, pos_and_chunk).await;

                            let page_table_root = page_table.root();

                            // Make writes to the index visible
                            ctx.submit(device.barrier(
                                SrcBarrierInfo::from_semantics(
                                    Stage::TRANSFER,
                                    Access::TRANSFER_WRITE,
                                ),
                                DstBarrierInfo::from_semantics(
                                    Stage::COMPUTE_SHADER,
                                    Access::SHADER_READ,
                                ),
                            ))
                            .await;

                            let descriptor_config = DescriptorConfig::new([&gpu_brick_out]);

                            let size = m_out.chunk_size.raw();

                            device.with_cmd_buffer(|cmd| unsafe {
                                let mut pipeline = pipeline.bind(cmd);

                                pipeline.push_constant_dyn(&push_constants, |consts| {
                                    consts.mat(element_out_to_in)?;
                                    consts.vec(&m_in.chunk_size.raw())?;
                                    consts.vec(&m_in.dimensions.raw())?;
                                    consts.vec(&m_out.chunk_size.raw())?;
                                    consts.vec(&out_info.begin().raw())?;
                                    consts.scalar(page_table_root.0)?;
                                    Ok(())
                                });

                                pipeline.push_descriptor_set(0, descriptor_config);
                                pipeline.dispatch_dyn(device, size);
                            });
                            unsafe {
                                gpu_brick_out.initialized(
                                    *ctx,
                                    SrcBarrierInfo::from_semantics(
                                        Stage::COMPUTE_SHADER,
                                        Access::SHADER_WRITE,
                                    ),
                                )
                            };
                        }
                        .into()
                    }))
                    .await;

                Ok(())
            }
            .into()
        },
    )
}
