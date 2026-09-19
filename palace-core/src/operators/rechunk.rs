use ash::vk;
use derive_more::From;
use futures::StreamExt;
use itertools::Itertools;
use std::hash::Hash;

use crate::{
    array::TensorMetaData,
    chunk_utils::ChunkCopyPipeline,
    data::{ChunkCoordinate, GlobalCoordinate, LocalCoordinate},
    dim::DynDimension,
    dtypes::{DType, ElementType, StaticElementType},
    gpu::{Access, Stage},
    op_descriptor,
    operator::{DataParam, OperatorDescriptor},
    storage::DataVersionType,
    task::RequestStream,
    vec::Vector,
    vulkan::{DstBarrierInfo, SrcBarrierInfo},
};

use super::tensor::TensorOperator;

/// Copy a logical (possibly padded) chunk into its place in a complete row-major page.
///
/// Palace stores edge chunks at their allocated memory dimensions, so only their logical cells
/// are source data. Keeping this conversion here makes the CPU scheduler use precisely the same
/// no-padding-as-data rule as `PortableRechunkLayout`.
pub(crate) fn copy_logical_chunk_into_complete_page<T: Copy>(
    destination: &mut [Option<T>],
    source: &[T],
    complete_dimensions: &[u32],
    begin: &[u32],
    logical_dimensions: &[u32],
    memory_dimensions: &[u32],
) -> Option<()> {
    let rank = complete_dimensions.len();
    if rank == 0
        || rank > 3
        || begin.len() != rank
        || logical_dimensions.len() != rank
        || memory_dimensions.len() != rank
    {
        return None;
    }
    let memory_words = memory_dimensions
        .iter()
        .try_fold(1_usize, |words, &dimension| {
            words.checked_mul(dimension as usize)
        })?;
    let logical_words = logical_dimensions
        .iter()
        .try_fold(1_usize, |words, &dimension| {
            words.checked_mul(dimension as usize)
        })?;
    let complete_words = complete_dimensions
        .iter()
        .try_fold(1_usize, |words, &dimension| {
            words.checked_mul(dimension as usize)
        })?;
    if source.len() != memory_words
        || destination.len() != complete_words
        || logical_dimensions
            .iter()
            .zip(memory_dimensions)
            .any(|(logical, memory)| logical > memory)
        || begin
            .iter()
            .zip(logical_dimensions)
            .zip(complete_dimensions)
            .any(|((begin, logical), complete)| begin.checked_add(*logical) > Some(*complete))
    {
        return None;
    }

    for logical_index in 0..logical_words {
        let mut remaining = logical_index;
        let mut source_index = 0_usize;
        let mut destination_index = 0_usize;
        let mut source_stride = 1_usize;
        let mut destination_stride = 1_usize;
        for axis in (0..rank).rev() {
            let coordinate = remaining % logical_dimensions[axis] as usize;
            remaining /= logical_dimensions[axis] as usize;
            source_index += coordinate * source_stride;
            destination_index += (begin[axis] as usize + coordinate) * destination_stride;
            source_stride *= memory_dimensions[axis] as usize;
            destination_stride *= complete_dimensions[axis] as usize;
        }
        destination[destination_index] = Some(source[source_index]);
    }
    Some(())
}

/// Rechunk a bounded CPU source tensor into output chunks through Palace's portable page
/// contract. The source may span multiple CPU chunks, provided its complete logical tensor fits
/// one portable page. This keeps the established Vulkan operator intact, but does not depend on
/// Vulkan storage handles or a selected device.
///
pub fn portable_rechunk_cpu<
    D: DynDimension,
    T: crate::gpu::PortablePageScalar + crate::storage::Element,
>(
    input: TensorOperator<D, StaticElementType<T>>,
    output_size: TensorMetaData<D>,
) -> Result<TensorOperator<D, StaticElementType<T>>, crate::Error> {
    Ok(TensorOperator::with_state(
        op_descriptor!(),
        Default::default(),
        output_size.clone(),
        (input, DataParam(output_size)),
        |ctx, positions, _loc, (input, output_size)| {
            async move {
                let input_dimensions = input
                    .metadata
                    .dimensions
                    .iter()
                    .map(|extent| extent.raw)
                    .collect::<Vec<_>>();
                let input_words = input_dimensions
                    .iter()
                    .try_fold(1_usize, |words, &dimension| {
                        words.checked_mul(dimension as usize)
                    })
                    .ok_or_else(|| {
                        std::io::Error::other("portable rechunk input page size overflow")
                    })?;
                if input_words > crate::gpu::PortableTensorPage::MAX_WORDS {
                    return Err(std::io::Error::other(
                        "portable rechunk complete input exceeds one portable page",
                    )
                    .into());
                }
                let mut complete_input = vec![None; input_words];
                for index in input.metadata.chunk_indices() {
                    let chunk = ctx.submit(input.chunks.request(index)).await;
                    let info = input.metadata.chunk_info(index);
                    copy_logical_chunk_into_complete_page(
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
                            "portable rechunk source chunk does not match metadata",
                        )
                    })?;
                }
                let input_page = complete_input
                    .into_iter()
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| {
                        std::io::Error::other(
                            "portable rechunk source chunks did not cover the input",
                        )
                    })?;

                for pos in positions {
                    let output_info = output_size.chunk_info(pos);
                    let layout = crate::gpu::PortableRechunkLayout::with_memory_dimensions(
                        input_dimensions.clone(),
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
                    .expect("validated output chunk is in the complete input page");
                    let source_page = crate::gpu::PortableTensorPage::from_scalars(1, &input_page)
                        .expect("complete input chunk fits the validated portable page");
                    let output_page = if let Some(recorder) = ctx.portable_operator_recorder() {
                        let request =
                            crate::gpu::PortableOperatorRequest::rechunk_nd(1, 2, &layout)
                                .expect("validated portable layout has non-aliasing owners");
                        recorder
                            .record_portable_page(request, source_page)
                            .map_err(std::io::Error::other)?
                    } else {
                        source_page
                            .rechunk_with(2, &layout)
                            .expect("validated scalar page matches the rechunk layout")
                    };
                    let values = output_page
                        .to_scalars()
                        .expect("portable rechunk result remains lossless");
                    let mut output_page = ctx
                        .submit(
                            ctx.alloc_slot_num_elements(pos, values.len())
                                .unwrap_value(),
                        )
                        .await;
                    let mut output_values = &mut *output_page;
                    ctx.submit(ctx.spawn_compute(move || {
                        crate::data::write_slice_uninit(&mut output_values, &values);
                    }))
                    .await;
                    // The full output chunk and portable layout have matching validated sizes.
                    unsafe { output_page.initialized(*ctx) };
                }
                Ok(())
            }
            .into()
        },
    ))
}

/// Dynamically typed entry point for the lossless scalar portable rechunk contract.
/// Callers must first retain their existing path for unsupported/multi-page tensors.
pub fn portable_rechunk_dynamic<D: DynDimension>(
    input: TensorOperator<D, DType>,
    output_size: TensorMetaData<D>,
) -> Result<TensorOperator<D, DType>, crate::Error> {
    match input.dtype().scalar {
        crate::dtypes::ScalarType::U16 if input.dtype().is_scalar() => {
            let typed: TensorOperator<D, StaticElementType<u16>> = input.try_into()?;
            Ok(portable_rechunk_cpu(typed, output_size)?.into())
        }
        crate::dtypes::ScalarType::U32 if input.dtype().is_scalar() => {
            let typed: TensorOperator<D, StaticElementType<u32>> = input.try_into()?;
            Ok(portable_rechunk_cpu(typed, output_size)?.into())
        }
        _ => Err(std::io::Error::other(
            "portable dynamic rechunk requires a scalar u16 or u32 tensor",
        )
        .into()),
    }
}

#[derive(Copy, Clone, From, Hash, Debug, id::Identify, PartialEq, Eq)]
pub enum ChunkSize {
    Fixed(LocalCoordinate),
    //Relative(f32),
    Full,
}

impl ChunkSize {
    pub fn apply(self, global_size: GlobalCoordinate) -> LocalCoordinate {
        match self {
            ChunkSize::Fixed(l) => l,
            //RechunkArgument::Relative(f) => ((global_size.raw as f32 * f).round() as u32).into(),
            ChunkSize::Full => global_size.local(),
        }
    }
}

pub fn rechunk<D: DynDimension, T: ElementType>(
    input: TensorOperator<D, T>,
    chunk_size: Vector<D, ChunkSize>,
) -> TensorOperator<D, T> {
    let md = &input.metadata;

    // Early return in case of matched sizes
    if md.chunk_size == chunk_size.zip(&md.dimensions, |b, d| b.apply(d)) {
        return input;
    }

    TensorOperator::with_state(
        op_descriptor!(),
        input.chunks.dtype(),
        {
            let mut m = input.metadata.clone();
            m.chunk_size = chunk_size.zip(&m.dimensions, |v, d| v.apply(d));
            m
        },
        (input, DataParam(chunk_size)),
        |ctx, mut positions, loc, (input, chunk_size)| {
            async move {
                let device = ctx.preferred_device(loc);

                let dtype: DType = input.chunks.dtype().into();

                let nd = input.metadata.dimensions.len();

                let m_in = input.metadata.clone();
                let m_out = {
                    let mut m_out = m_in.clone();
                    m_out.chunk_size = chunk_size.zip(&m_in.dimensions, |v, d| v.apply(d));
                    m_out
                };

                positions.sort();

                let pipeline = device.request_state(
                    (&dtype, &m_in.chunk_size),
                    |device, (dtype, chunk_size)| {
                        ChunkCopyPipeline::new(device, *dtype, chunk_size.clone())
                    },
                )?;

                let caches = positions.into_iter().map(|pos| {
                    let out_info = m_out.chunk_info(pos);
                    let out_begin = out_info.begin();
                    let out_end = out_info.end();

                    let in_begin_brick = m_in.chunk_pos(out_begin);
                    let in_end_brick = m_in.chunk_pos(&out_end.map(|v| v - 1u32));

                    let in_brick_positions = (0..nd)
                        .into_iter()
                        .map(|i| in_begin_brick[i].raw..=in_end_brick[i].raw)
                        .multi_cartesian_product()
                        .map(|coordinates| {
                            m_in.chunk_index(
                                &Vector::<D, ChunkCoordinate>::try_from(coordinates).unwrap(),
                            )
                        })
                        .collect::<Vec<_>>();

                    let tile_done =
                        ctx.access_state_cache::<u8>(pos, "tile_done", in_brick_positions.len());
                    (tile_done, (pos, in_brick_positions))
                });

                let mut stream = ctx
                    .submit_unordered_with_data(caches)
                    .then_req_with_data(*ctx, |(tile_done, (pos, in_brick_positions))| {
                        let mut tile_done = unsafe {
                            tile_done.init(|r| {
                                crate::data::fill_uninit(r, 0);
                            })
                        };
                        let reuse_res =
                            ctx.alloc_try_reuse_gpu(device, pos, m_out.num_chunk_elements());

                        if reuse_res.new {
                            //println!("lost prev version :(");
                            tile_done.fill(0);
                        }

                        let in_brick_positions_to_fill: Vec<_> = in_brick_positions
                            .into_iter()
                            .enumerate()
                            .filter_map(|(i, position)| {
                                (tile_done[i] == 0).then_some((i, position))
                            })
                            .collect();

                        let brick_requests =
                            ctx.group(in_brick_positions_to_fill.iter().map(|(_, pos)| {
                                input.chunks.request_gpu(
                                    device.id,
                                    *pos,
                                    DstBarrierInfo::from_semantics(
                                        Stage::COMPUTE_SHADER,
                                        Access::SHADER_READ,
                                    ),
                                )
                            }));

                        (
                            brick_requests,
                            (
                                reuse_res.request,
                                reuse_res.new,
                                pos,
                                in_brick_positions_to_fill,
                                tile_done,
                            ),
                        )
                    })
                    .then_req_with_data(
                        *ctx,
                        |(
                            in_bricks,
                            (
                                out_request,
                                output_is_new,
                                pos,
                                in_brick_positions_to_fill,
                                tile_done,
                            ),
                        )| {
                            (
                                out_request,
                                (
                                    in_bricks,
                                    output_is_new,
                                    pos,
                                    in_brick_positions_to_fill,
                                    tile_done,
                                ),
                            )
                        },
                    );

                while let Some((
                    gpu_brick_out,
                    (intersecting_bricks, output_is_new, pos, in_brick_positions, mut tile_done),
                )) = stream.next().await
                {
                    if output_is_new {
                        // A fresh edge destination has no prior tile state. Make its uncovered
                        // allocation padding deterministic before overlap copies; on reuse the
                        // cached completed tiles intentionally remain intact.
                        device.with_cmd_buffer(|cmd| unsafe {
                            device.functions().cmd_fill_buffer(
                                cmd.raw(),
                                gpu_brick_out.buffer,
                                0,
                                vk::WHOLE_SIZE,
                                0,
                            );
                        });
                    }
                    let out_info = m_out.chunk_info(pos);

                    let out_begin = out_info.begin();
                    let out_end = out_info.end();

                    //let skip = tile_done.len() - intersecting_bricks.len();
                    //if skip > 0 {
                    //    println!("skipping {}", skip);
                    //}

                    for (gpu_brick_in, (tile_index, in_brick_pos)) in intersecting_bricks
                        .iter()
                        .zip(in_brick_positions.into_iter())
                    {
                        let in_info = m_in.chunk_info(in_brick_pos);

                        let in_begin = in_info.begin();
                        let in_end = in_info.end();

                        let overlap_begin = in_begin.zip(out_begin, |i, o| i.max(o));
                        let overlap_end = in_end.zip(&out_end, |i, o| i.min(o));
                        let overlap_size =
                            (&overlap_end - &overlap_begin).map(LocalCoordinate::interpret_as);

                        let in_chunk_begin = in_info.in_chunk(&overlap_begin);

                        let out_chunk_begin = out_info.in_chunk(&overlap_begin);

                        unsafe {
                            pipeline.run(
                                device,
                                gpu_brick_in,
                                &gpu_brick_out,
                                &in_chunk_begin,
                                &out_chunk_begin,
                                &m_out.chunk_size,
                                &overlap_size,
                            )
                        };

                        if gpu_brick_in.version == DataVersionType::Final {
                            tile_done[tile_index] = 1;
                        }
                    }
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

                Ok(())
            }
            .into()
        },
    )
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{
        array::ChunkIndex,
        data::{GlobalCoordinate, LocalVoxelPosition, VoxelPosition},
        dim::D2,
        operators::tensor::TensorOperator,
        test_util::*,
    };

    #[test]
    fn test_rechunk_gpu() {
        let size = VoxelPosition::fill(5.into());
        let brick_size = LocalVoxelPosition::fill(2.into());

        let input = crate::operators::rasterize_function::voxel(size, brick_size, move |v| {
            crate::data::to_linear(&v, &size) as f32
        });

        let fill_expected = |comp: &mut ndarray::ArrayViewMut3<f32>| {
            for z in 0..size.z().raw {
                for y in 0..size.y().raw {
                    for x in 0..size.x().raw {
                        let pos = VoxelPosition::from([z, y, x]);
                        let val = crate::data::to_linear(&pos, &size) as f32;
                        comp[pos.as_index()] = val
                    }
                }
            }
        };
        for chunk_size in [[5, 1, 1], [4, 4, 1], [2, 3, 4], [1, 1, 1], [5, 5, 5]] {
            let output = rechunk(
                input.clone(),
                LocalVoxelPosition::from(chunk_size).into_elem(),
            );
            compare_tensor_fn(output, fill_expected);
        }
    }

    #[test]
    fn rechunk_gpu_zero_fills_new_edge_chunk_memory() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as f32).collect(),
        )
        .unwrap();
        let output = rechunk(
            input,
            Vector::<D2, LocalCoordinate>::from([1, 3]).into_elem(),
        );
        let mut runtime = crate::runtime::RunTime::build()
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();

        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    // Chunk one is `[row 0, column block 1]`: only scalar 3 is in volume;
                    // its two allocated trailing cells must not expose fresh GPU memory.
                    let edge = ctx.submit(output.chunks.request(ChunkIndex(1))).await;
                    assert_eq!(&*edge, [3.0, 0.0, 0.0]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    fn portable_rechunk_splits_a_complete_cpu_page_into_output_chunks() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 2]);
        let output = portable_rechunk_cpu(input, output_size).unwrap();
        let mut runtime = crate::runtime::RunTime::build()
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();

        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let mut values = Vec::new();
                    for index in 0..output.metadata.num_chunks() {
                        let page = ctx
                            .submit(output.chunks.request(ChunkIndex(index as u64)))
                            .await;
                        values.extend_from_slice(&page);
                    }
                    assert_eq!(values, [0, 1, 2, 3, 4, 5, 6, 7]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    fn portable_rechunk_zero_fills_partial_edge_chunk_memory() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 3]);
        let output = portable_rechunk_cpu(input, output_size).unwrap();
        let mut runtime = crate::runtime::RunTime::build()
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();

        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let mut values = Vec::new();
                    for index in 0..output.metadata.num_chunks() {
                        let page = ctx
                            .submit(output.chunks.request(ChunkIndex(index as u64)))
                            .await;
                        values.extend_from_slice(&page);
                    }
                    assert_eq!(values, [0, 1, 2, 3, 0, 0, 4, 5, 6, 7, 0, 0]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    fn portable_rechunk_reassembles_multiple_source_chunks_before_extracting() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap();
        let mut split_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        split_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 3]);
        let split = portable_rechunk_cpu(input, split_size).unwrap();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([2, 3]);
        let output = portable_rechunk_cpu(split, output_size).unwrap();
        let mut runtime = crate::runtime::RunTime::build()
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();

        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let mut values = Vec::new();
                    for index in 0..output.metadata.num_chunks() {
                        let page = ctx
                            .submit(output.chunks.request(ChunkIndex(index as u64)))
                            .await;
                        values.extend_from_slice(&page);
                    }
                    assert_eq!(values, [0, 1, 2, 4, 5, 6, 3, 0, 0, 7, 0, 0]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    fn portable_dynamic_rechunk_round_trips_the_public_dtype_boundary() {
        let input: TensorOperator<D2, DType> = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap()
        .into();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 3]);
        let output: TensorOperator<D2, StaticElementType<u16>> =
            portable_rechunk_dynamic(input, output_size)
                .unwrap()
                .try_into()
                .unwrap();
        let mut runtime = crate::runtime::RunTime::build()
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();

        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let mut values = Vec::new();
                    for index in 0..output.metadata.num_chunks() {
                        let page = ctx
                            .submit(output.chunks.request(ChunkIndex(index as u64)))
                            .await;
                        values.extend_from_slice(&page);
                    }
                    assert_eq!(values, [0, 1, 2, 3, 0, 0, 4, 5, 6, 7, 0, 0]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    fn portable_dynamic_rechunk_accepts_a_bounded_multi_chunk_source() {
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u32).collect(),
        )
        .unwrap();
        let mut split_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        split_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 2]);
        let split: TensorOperator<D2, DType> =
            portable_rechunk_cpu(input, split_size).unwrap().into();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([2, 4]);
        let output: TensorOperator<D2, StaticElementType<u32>> =
            portable_rechunk_dynamic(split, output_size)
                .unwrap()
                .try_into()
                .unwrap();
        crate::test_util::compare_tensor_fn(output, |values| {
            for (value, expected) in values.iter_mut().zip(0_u32..8) {
                *value = expected;
            }
        });
    }
}
