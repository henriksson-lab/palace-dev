use std::alloc::Layout;

use ash::vk;

use crate::{
    array::ChunkIndex,
    data::{GlobalCoordinate, Vector},
    dim::D1,
    dtypes::StaticElementType,
    gpu::{Access, ProjectedAnnotationPrimitive, Stage},
    op_descriptor,
    operator::{DataParam, OperatorDescriptor, OperatorNetworkNode},
    operators::tensor::{FrameOperator, TensorOperator},
    vulkan::{
        pipeline::{ComputePipelineBuilder, DescriptorConfig, DynPushConstants},
        shader::Shader,
        DstBarrierInfo, SrcBarrierInfo,
    },
};

/// Composite projected vector annotations directly against a raycaster's GPU-resident depth.
///
/// `raycast` must be the unrechunked raycaster output: its operator id and chunk coordinates own
/// the private `state_depth` cache. The returned operator has identical chunking and RGBA bytes,
/// so ordinary Palace rechunk/readback can consume it without ever copying depth to the CPU.
const ANNOTATION_TILE_EDGE: u32 = 16;
const MAX_NATIVE_ANNOTATION_PRIMITIVES: usize = 262_144;
const MAX_ANNOTATION_BIN_REFERENCES: usize = 16_777_216;

fn binned_annotations(
    primitives: &[ProjectedAnnotationPrimitive],
    width: u32,
    height: u32,
) -> Result<(Vec<ProjectedAnnotationPrimitive>, Vec<u32>, Vec<u32>, u32), crate::Error> {
    let visible = primitives
        .iter()
        .copied()
        .filter(|primitive| {
            crate::gpu::PortableAnnotationCompositeInput::coverage_bounds(*primitive, width, height)
                .is_some()
        })
        .collect::<Vec<_>>();
    if visible.len() > MAX_NATIVE_ANNOTATION_PRIMITIVES {
        return Err("projected annotation packet exceeds the Palace Vulkan bound".into());
    }
    let tiles_x = width.div_ceil(ANNOTATION_TILE_EDGE).max(1);
    let tiles_y = height.div_ceil(ANNOTATION_TILE_EDGE).max(1);
    let tile_count = usize::try_from(tiles_x)?
        .checked_mul(usize::try_from(tiles_y)?)
        .ok_or("annotation tile grid is too large")?;
    let mut counts = vec![0_u32; tile_count];
    let tile_range = |primitive: ProjectedAnnotationPrimitive| {
        crate::gpu::PortableAnnotationCompositeInput::coverage_bounds(primitive, width, height).map(
            |[x0, y0, x1, y1]| {
                [
                    x0 / ANNOTATION_TILE_EDGE as usize,
                    y0 / ANNOTATION_TILE_EDGE as usize,
                    (x1 - 1) / ANNOTATION_TILE_EDGE as usize,
                    (y1 - 1) / ANNOTATION_TILE_EDGE as usize,
                ]
            },
        )
    };
    for primitive in &visible {
        let [x0, y0, x1, y1] = tile_range(*primitive).expect("visible primitive has bounds");
        for y in y0..=y1 {
            for x in x0..=x1 {
                let index = y * tiles_x as usize + x;
                counts[index] = counts[index]
                    .checked_add(1)
                    .ok_or("annotation tile contains too many primitives")?;
            }
        }
    }
    let mut offsets = Vec::with_capacity(tile_count + 1);
    let mut total = 0_u32;
    for count in &counts {
        offsets.push(total);
        total = total
            .checked_add(*count)
            .ok_or("annotation tile index is too large")?;
    }
    offsets.push(total);
    if usize::try_from(total)? > MAX_ANNOTATION_BIN_REFERENCES {
        return Err("projected annotation tile index exceeds the Palace Vulkan bound".into());
    }
    let mut cursors = offsets[..tile_count].to_vec();
    let mut indices = vec![0_u32; usize::try_from(total)?];
    for (primitive_index, primitive) in visible.iter().enumerate() {
        let primitive_index = u32::try_from(primitive_index)?;
        let [x0, y0, x1, y1] = tile_range(*primitive).expect("visible primitive has bounds");
        for y in y0..=y1 {
            for x in x0..=x1 {
                let tile = y * tiles_x as usize + x;
                let destination = usize::try_from(cursors[tile])?;
                indices[destination] = primitive_index;
                cursors[tile] += 1;
            }
        }
    }
    Ok((visible, offsets, indices, tiles_x))
}

pub fn composite_raycast_annotations(
    raycast: FrameOperator,
    primitives: &[ProjectedAnnotationPrimitive],
) -> Result<FrameOperator, crate::Error> {
    if primitives.is_empty() {
        return Ok(raycast);
    }
    let metadata = raycast.metadata;
    let output_dimensions_yx: [u32; 2] = metadata.dimensions.raw().into();
    let (primitives, bin_offsets, bin_indices, tile_grid_width) =
        binned_annotations(primitives, output_dimensions_yx[1], output_dimensions_yx[0])?;
    if primitives.is_empty() {
        return Ok(raycast);
    }
    let words = primitives
        .iter()
        .flat_map(|primitive| primitive.words())
        .collect::<Vec<_>>();
    let word_count = u32::try_from(words.len())?;
    let records = TensorOperator::<D1, StaticElementType<u32>>::from_vec(
        Vector::<D1, GlobalCoordinate>::from([word_count]),
        words,
    )?;
    let bin_offsets = TensorOperator::<D1, StaticElementType<u32>>::from_vec(
        Vector::<D1, GlobalCoordinate>::from([u32::try_from(bin_offsets.len())?]),
        bin_offsets,
    )?;
    let bin_indices = TensorOperator::<D1, StaticElementType<u32>>::from_vec(
        Vector::<D1, GlobalCoordinate>::from([u32::try_from(bin_indices.len())?]),
        bin_indices,
    )?;

    Ok(TensorOperator::with_state(
        op_descriptor!(),
        raycast.dtype(),
        metadata,
        (
            raycast,
            records,
            bin_offsets,
            bin_indices,
            DataParam(tile_grid_width),
        ),
        |ctx, positions, loc, (raycast, records, bin_offsets, bin_indices, tile_grid_width)| {
            async move {
                let device = ctx.preferred_device(loc);
                let metadata = raycast.metadata;
                let push_constants = DynPushConstants::new()
                    .scalar::<u32>("chunk_width")
                    .scalar::<u32>("chunk_height")
                    .scalar::<u32>("memory_width")
                    .scalar::<u32>("begin_x")
                    .scalar::<u32>("begin_y")
                    .scalar::<u32>("tile_grid_width")
                    .scalar::<u32>("tile_edge");
                let pipeline =
                    device.request_state(&push_constants, |device, push_constants| {
                        ComputePipelineBuilder::new(
                            Shader::new(include_str!("annotation_composite.glsl"))
                                .push_const_block_dyn(push_constants),
                        )
                        .build(device)
                    })?;
                let records = ctx
                    .submit(records.chunks.request_gpu(
                        device.id,
                        ChunkIndex(0),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
                    ))
                    .await;
                let bin_offsets = ctx
                    .submit(bin_offsets.chunks.request_gpu(
                        device.id,
                        ChunkIndex(0),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
                    ))
                    .await;
                let bin_indices = ctx
                    .submit(bin_indices.chunks.request_gpu(
                        device.id,
                        ChunkIndex(0),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
                    ))
                    .await;

                for position in positions {
                    let depth = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            raycast.chunks.descriptor().id,
                            position,
                            "state_depth",
                            Layout::array::<f32>(metadata.chunk_size.hmul())?,
                        ))
                        .await;
                    let depth = depth.init(|depth| {
                        device.with_cmd_buffer(|cmd| unsafe {
                            device.functions().cmd_fill_buffer(
                                cmd.raw(),
                                depth.buffer,
                                0,
                                vk::WHOLE_SIZE,
                                0x7F80_0000,
                            );
                        });
                    });
                    ctx.submit(device.barrier(
                        SrcBarrierInfo::from_semantics(Stage::TRANSFER, Access::TRANSFER_WRITE),
                        DstBarrierInfo::from_semantics(
                            Stage::COMPUTE_SHADER,
                            Access::SHADER_READ | Access::SHADER_WRITE,
                        ),
                    ))
                    .await;
                    let colour = ctx
                        .submit(raycast.chunks.request_gpu(
                            device.id,
                            position,
                            DstBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_READ,
                            ),
                        ))
                        .await;
                    let info = metadata.chunk_info(position);
                    let output = ctx
                        .submit(ctx.alloc_slot_gpu(device, position, &info.mem_dimensions))
                        .await;
                    let descriptor_config = DescriptorConfig::new([
                        &colour,
                        &depth,
                        &records,
                        &bin_offsets,
                        &bin_indices,
                        &output,
                    ]);
                    let width = info.logical_dimensions.x().raw;
                    let height = info.logical_dimensions.y().raw;
                    let memory_width = info.mem_dimensions.x().raw;
                    let begin = info.begin();
                    device.with_cmd_buffer(|cmd| unsafe {
                        let mut bound = pipeline.bind(cmd);
                        bound.push_constant_dyn(&push_constants, |values| {
                            values.scalar(width)?;
                            values.scalar(height)?;
                            values.scalar(memory_width)?;
                            values.scalar(begin.x().raw)?;
                            values.scalar(begin.y().raw)?;
                            values.scalar(**tile_grid_width)?;
                            values.scalar(ANNOTATION_TILE_EDGE)?;
                            Ok(())
                        });
                        bound.write_descriptor_set(0, descriptor_config);
                        bound
                            .dispatch(device, usize::try_from(info.mem_dimensions.hmul()).unwrap());
                    });
                    unsafe {
                        output.initialized_version(
                            *ctx,
                            SrcBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_WRITE,
                            ),
                            colour.version,
                        );
                    }
                }
                Ok(())
            }
            .into()
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn annotation_bins_admit_dense_graph_packets_and_keep_work_local() {
        let primitives = (0..5_000_u32)
            .map(|index| {
                let x = (index % 64) as f32 * 8.0 + 1.0;
                let y = (index / 64) as f32 * 6.0 + 1.0;
                ProjectedAnnotationPrimitive::point(
                    u64::from(index) + 1,
                    [0, 255, 255],
                    0.0,
                    [x, y, 1.0],
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let (visible, offsets, indices, tiles_x) =
            binned_annotations(&primitives, 512, 512).unwrap();
        assert_eq!(visible.len(), 5_000);
        assert_eq!(tiles_x, 32);
        assert_eq!(indices.len(), 5_000);
        assert_eq!(offsets.last().copied(), Some(5_000));
        assert!(offsets.windows(2).all(|pair| pair[1] - pair[0] < 32));
    }

    #[test]
    fn annotation_bins_drop_offscreen_primitives() {
        let visible =
            ProjectedAnnotationPrimitive::point(1, [255, 0, 0], 1.0, [4.0, 4.0, 1.0]).unwrap();
        let hidden =
            ProjectedAnnotationPrimitive::point(2, [0, 255, 0], 1.0, [100.0, 100.0, 1.0]).unwrap();
        let (primitives, offsets, indices, _) =
            binned_annotations(&[visible, hidden], 16, 16).unwrap();
        assert_eq!(primitives, vec![visible]);
        assert_eq!(offsets, vec![0, 1]);
        assert_eq!(indices, vec![0]);
    }
}
