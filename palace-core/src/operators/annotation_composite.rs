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
pub fn composite_raycast_annotations(
    raycast: FrameOperator,
    primitives: &[ProjectedAnnotationPrimitive],
) -> Result<FrameOperator, crate::Error> {
    if primitives.is_empty() {
        return Ok(raycast);
    }
    if primitives.len() > crate::gpu::PortableAnnotationCompositeInput::MAX_PRIMITIVES {
        return Err("projected annotation packet exceeds the Palace Vulkan bound".into());
    }
    let primitive_count = u32::try_from(primitives.len())?;
    let words = primitives
        .iter()
        .flat_map(|primitive| primitive.words())
        .collect::<Vec<_>>();
    let word_count = u32::try_from(words.len())?;
    let records = TensorOperator::<D1, StaticElementType<u32>>::from_vec(
        Vector::<D1, GlobalCoordinate>::from([word_count]),
        words,
    )?;
    let metadata = raycast.metadata;

    Ok(TensorOperator::with_state(
        op_descriptor!(),
        raycast.dtype(),
        metadata,
        (raycast, records, DataParam(primitive_count)),
        |ctx, positions, loc, (raycast, records, primitive_count)| {
            async move {
                let device = ctx.preferred_device(loc);
                let metadata = raycast.metadata;
                let push_constants = DynPushConstants::new()
                    .scalar::<u32>("chunk_width")
                    .scalar::<u32>("chunk_height")
                    .scalar::<u32>("memory_width")
                    .scalar::<u32>("begin_x")
                    .scalar::<u32>("begin_y")
                    .scalar::<u32>("primitive_count");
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
                    let descriptor_config =
                        DescriptorConfig::new([&colour, &depth, &records, &output]);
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
                            values.scalar(**primitive_count)?;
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
