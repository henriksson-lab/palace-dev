use std::alloc::Layout;

use ash::vk;

use crate::{
    array::ChunkIndex,
    dim::D1,
    dtypes::StaticElementType,
    gpu::{Access, Stage},
    op_descriptor,
    operator::{DataParam, OperatorDescriptor, OperatorNetworkNode},
    operators::tensor::{FrameOperator, TensorOperator},
    vulkan::{
        pipeline::{ComputePipelineBuilder, DescriptorConfig, DynPushConstants},
        shader::{ext, Shader},
        DstBarrierInfo, SrcBarrierInfo,
    },
};

/// Rasterize already-projected sphere markers, then resolve the nearest marker per pixel against
/// the raycaster's physical first-opacity distance. Work scales with marker coverage, not with
/// `pixels × marker_count` as a generic projected-annotation scan would.
pub fn composite_raycast_markers(
    colour: FrameOperator,
    base_colour: FrameOperator,
    depth_owner: FrameOperator,
    records: TensorOperator<D1, StaticElementType<u32>>,
    marker_count: u32,
    has_masks: bool,
) -> Result<FrameOperator, crate::Error> {
    if marker_count == 0 {
        return Ok(colour);
    }
    let metadata = colour.metadata;
    if depth_owner.metadata != metadata || base_colour.metadata != metadata {
        return Err("marker compositor attachments do not share one frame extent".into());
    }
    Ok(TensorOperator::with_state(
        op_descriptor!(),
        colour.dtype(),
        metadata,
        (
            colour,
            base_colour,
            depth_owner,
            records,
            DataParam(marker_count),
            DataParam(has_masks),
        ),
        |ctx,
         positions,
         loc,
         (colour, base_colour, depth_owner, records, marker_count, has_masks)| {
            async move {
                let device = ctx.preferred_device(loc);
                let metadata = colour.metadata;
                let raster_push = DynPushConstants::new()
                    .scalar::<u32>("chunk_width")
                    .scalar::<u32>("chunk_height")
                    .scalar::<u32>("begin_x")
                    .scalar::<u32>("begin_y")
                    .scalar::<u32>("marker_count");
                let resolve_push = DynPushConstants::new()
                    .scalar::<u32>("chunk_width")
                    .scalar::<u32>("chunk_height")
                    .scalar::<u32>("memory_width")
                    .scalar::<u32>("begin_x")
                    .scalar::<u32>("begin_y")
                    .scalar::<u32>("has_masks");
                let raster = device.request_state(&raster_push, |device, push| {
                    ComputePipelineBuilder::new(
                        Shader::new(include_str!("marker_raster.glsl"))
                            .ext(Some(ext::INT64_ATOMICS))
                            .push_const_block_dyn(push),
                    )
                    .build(device)
                })?;
                let resolve = device.request_state(&resolve_push, |device, push| {
                    ComputePipelineBuilder::new(
                        Shader::new(include_str!("marker_resolve.glsl"))
                            .ext(Some(ext::INT64_TYPES))
                            .push_const_block_dyn(push),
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
                for position in positions {
                    let info = metadata.chunk_info(position);
                    let keys = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            colour.chunks.descriptor().id,
                            position,
                            "state_marker_key",
                            Layout::array::<u64>(metadata.chunk_size.hmul())?,
                        ))
                        .await
                        .unpack();
                    device.with_cmd_buffer(|cmd| unsafe {
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            keys.buffer,
                            0,
                            vk::WHOLE_SIZE,
                            u32::MAX,
                        );
                    });
                    ctx.submit(device.barrier(
                        SrcBarrierInfo::from_semantics(Stage::TRANSFER, Access::TRANSFER_WRITE),
                        DstBarrierInfo::from_semantics(
                            Stage::COMPUTE_SHADER,
                            Access::SHADER_READ | Access::SHADER_WRITE,
                        ),
                    ))
                    .await;
                    let begin = info.begin();
                    device.with_cmd_buffer(|cmd| unsafe {
                        let mut bound = raster.bind(cmd);
                        bound.push_constant_dyn(&raster_push, |values| {
                            values.scalar(info.logical_dimensions.x().raw)?;
                            values.scalar(info.logical_dimensions.y().raw)?;
                            values.scalar(begin.x().raw)?;
                            values.scalar(begin.y().raw)?;
                            values.scalar(**marker_count)?;
                            Ok(())
                        });
                        bound.write_descriptor_set(0, DescriptorConfig::new([&records, &keys]));
                        bound.dispatch(device, **marker_count as usize);
                    });
                    ctx.submit(device.barrier(
                        SrcBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_WRITE),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
                    ))
                    .await;
                    let input = ctx
                        .submit(colour.chunks.request_gpu(
                            device.id,
                            position,
                            DstBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_READ,
                            ),
                        ))
                        .await;
                    let base = ctx
                        .submit(base_colour.chunks.request_gpu(
                            device.id,
                            position,
                            DstBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_READ,
                            ),
                        ))
                        .await;
                    let depth = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            depth_owner.chunks.descriptor().id,
                            position,
                            "state_depth",
                            Layout::array::<f32>(metadata.chunk_size.hmul())?,
                        ))
                        .await
                        .unpack();
                    let mask_depth = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            depth_owner.chunks.descriptor().id,
                            position,
                            "state_mask_depth",
                            Layout::array::<f32>(metadata.chunk_size.hmul())?,
                        ))
                        .await
                        .unpack();
                    let mask_colour = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            depth_owner.chunks.descriptor().id,
                            position,
                            "state_mask_rgba",
                            Layout::array::<u32>(metadata.chunk_size.hmul())?,
                        ))
                        .await
                        .unpack();
                    if !**has_masks {
                        device.with_cmd_buffer(|cmd| unsafe {
                            device.functions().cmd_fill_buffer(
                                cmd.raw(),
                                mask_depth.buffer,
                                0,
                                vk::WHOLE_SIZE,
                                0x7F80_0000,
                            );
                            device.functions().cmd_fill_buffer(
                                cmd.raw(),
                                mask_colour.buffer,
                                0,
                                vk::WHOLE_SIZE,
                                0,
                            );
                        });
                        ctx.submit(device.barrier(
                            SrcBarrierInfo::from_semantics(Stage::TRANSFER, Access::TRANSFER_WRITE),
                            DstBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_READ,
                            ),
                        ))
                        .await;
                    }
                    let output = ctx
                        .submit(ctx.alloc_slot_gpu(device, position, &info.mem_dimensions))
                        .await;
                    device.with_cmd_buffer(|cmd| unsafe {
                        let mut bound = resolve.bind(cmd);
                        bound.push_constant_dyn(&resolve_push, |values| {
                            values.scalar(info.logical_dimensions.x().raw)?;
                            values.scalar(info.logical_dimensions.y().raw)?;
                            values.scalar(info.mem_dimensions.x().raw)?;
                            values.scalar(begin.x().raw)?;
                            values.scalar(begin.y().raw)?;
                            values.scalar(u32::from(**has_masks))?;
                            Ok(())
                        });
                        bound.write_descriptor_set(
                            0,
                            DescriptorConfig::new([
                                &input,
                                &base,
                                &depth,
                                &records,
                                &keys,
                                &mask_depth,
                                &mask_colour,
                                &output,
                            ]),
                        );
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
                            input.version,
                        );
                    }
                }
                Ok(())
            }
            .into()
        },
    ))
}
