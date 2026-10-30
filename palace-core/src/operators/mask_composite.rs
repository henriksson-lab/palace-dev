use std::alloc::Layout;

use ash::vk;

use crate::{
    array::ChunkIndex,
    dim::{D1, D3},
    dtypes::StaticElementType,
    gpu::{Access, Stage},
    op_descriptor,
    operator::{DataParam, OperatorDescriptor, OperatorNetworkNode},
    operators::tensor::{FrameOperator, TensorOperator},
    vulkan::{
        pipeline::{ComputePipelineBuilder, DescriptorConfig, DynPushConstants},
        shader::Shader,
        DstBarrierInfo, SrcBarrierInfo,
    },
};

/// Static geometry and display contract for one dense categorical label volume.
/// Matrix rows map a scene-space Palace ZYX point to native voxel XYZ directly.
#[derive(Clone, Debug, id::Identify)]
pub struct MaskCompositeParams {
    pub dimensions_xyz: [u32; 3],
    pub occupied_min_xyz: [u32; 3],
    pub occupied_max_xyz: [u32; 3],
    pub scene_zyx_to_voxel_xyz: [[f32; 4]; 3],
    pub default_rgba: u32,
    pub shaded: bool,
    pub surface_only: bool,
    pub exclude_volume_boundary: bool,
}

impl MaskCompositeParams {
    pub const WORDS: usize = 26;

    pub fn words(&self) -> [u32; Self::WORDS] {
        let mut words = [0_u32; Self::WORDS];
        words[0..3].copy_from_slice(&self.dimensions_xyz);
        words[3..6].copy_from_slice(&self.occupied_min_xyz);
        words[6..9].copy_from_slice(&self.occupied_max_xyz);
        let mut at = 9;
        for row in self.scene_zyx_to_voxel_xyz {
            for value in row {
                words[at] = value.to_bits();
                at += 1;
            }
        }
        words[21] = self.default_rgba;
        words[22] = u32::from(self.shaded)
            | (u32::from(self.surface_only) << 1)
            | (u32::from(self.exclude_volume_boundary) << 2);
        words
    }
}

#[derive(Clone, Copy, Debug, id::Identify)]
pub struct MaskCameraBasis {
    pub origin_zyx: [f32; 3],
    pub forward_zyx: [f32; 3],
    pub right_zyx: [f32; 3],
    pub up_zyx: [f32; 3],
    pub focal_scale: f32,
    pub frame_size: [u32; 2],
}

/// Ray-cast one categorical mask against the raycaster's private physical depth attachment.
/// Chained calls share `state_mask_depth`, so at most the nearest mask hit affects a pixel.
pub fn composite_raycast_mask(
    colour: FrameOperator,
    depth_owner: FrameOperator,
    indices: TensorOperator<D3, StaticElementType<u32>>,
    palette: TensorOperator<D1, StaticElementType<u32>>,
    params: TensorOperator<D1, StaticElementType<u32>>,
    camera: MaskCameraBasis,
    reset_mask_depth: bool,
) -> Result<FrameOperator, crate::Error> {
    let output_metadata = colour.metadata;
    let output_dimensions_yx: [u32; 2] = output_metadata.dimensions.raw().into();
    let output_dimensions = [output_dimensions_yx[1], output_dimensions_yx[0]];
    if depth_owner.metadata != output_metadata || camera.frame_size != output_dimensions {
        return Err("mask compositor attachments do not share one frame extent".into());
    }
    Ok(TensorOperator::with_state(
        op_descriptor!(),
        colour.dtype(),
        output_metadata,
        (
            colour,
            depth_owner,
            indices,
            palette,
            params,
            DataParam(camera),
            DataParam(reset_mask_depth),
        ),
        |ctx,
         positions,
         loc,
         (colour, depth_owner, indices, palette, params, camera, reset_mask_depth)| {
            async move {
                let device = ctx.preferred_device(loc);
                let metadata = colour.metadata;
                let push_constants = DynPushConstants::new()
                    .scalar::<u32>("chunk_width")
                    .scalar::<u32>("chunk_height")
                    .scalar::<u32>("memory_width")
                    .scalar::<u32>("begin_x")
                    .scalar::<u32>("begin_y")
                    .scalar::<u32>("frame_width")
                    .scalar::<u32>("frame_height")
                    .scalar::<f32>("origin_z")
                    .scalar::<f32>("origin_y")
                    .scalar::<f32>("origin_x")
                    .scalar::<f32>("forward_z")
                    .scalar::<f32>("forward_y")
                    .scalar::<f32>("forward_x")
                    .scalar::<f32>("right_z")
                    .scalar::<f32>("right_y")
                    .scalar::<f32>("right_x")
                    .scalar::<f32>("up_z")
                    .scalar::<f32>("up_y")
                    .scalar::<f32>("up_x")
                    .scalar::<f32>("focal_scale");
                let pipeline =
                    device.request_state(&push_constants, |device, push_constants| {
                        ComputePipelineBuilder::new(
                            Shader::new(include_str!("mask_composite.glsl"))
                                .push_const_block_dyn(push_constants),
                        )
                        .build(device)
                    })?;
                let indices = ctx
                    .submit(indices.chunks.request_gpu(
                        device.id,
                        ChunkIndex(0),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
                    ))
                    .await;
                let palette = ctx
                    .submit(palette.chunks.request_gpu(
                        device.id,
                        ChunkIndex(0),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
                    ))
                    .await;
                let params = ctx
                    .submit(params.chunks.request_gpu(
                        device.id,
                        ChunkIndex(0),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
                    ))
                    .await;
                for position in positions {
                    let volume_depth = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            depth_owner.chunks.descriptor().id,
                            position,
                            "state_depth",
                            Layout::array::<f32>(metadata.chunk_size.hmul())?,
                        ))
                        .await;
                    let volume_depth = volume_depth.init(|depth| {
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
                    let mask_depth = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            depth_owner.chunks.descriptor().id,
                            position,
                            "state_mask_depth",
                            Layout::array::<f32>(metadata.chunk_size.hmul())?,
                        ))
                        .await;
                    let initialize_mask_depth =
                        |depth: &mut crate::storage::gpu::StateCacheHandle<'_>| {
                            device.with_cmd_buffer(|cmd| unsafe {
                                device.functions().cmd_fill_buffer(
                                    cmd.raw(),
                                    depth.buffer,
                                    0,
                                    vk::WHOLE_SIZE,
                                    0x7F80_0000,
                                );
                            });
                        };
                    let mask_depth = if **reset_mask_depth {
                        let mut depth = mask_depth.unpack();
                        initialize_mask_depth(&mut depth);
                        depth
                    } else {
                        mask_depth.init(initialize_mask_depth)
                    };
                    let mask_colour = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            depth_owner.chunks.descriptor().id,
                            position,
                            "state_mask_rgba",
                            Layout::array::<u32>(metadata.chunk_size.hmul())?,
                        ))
                        .await;
                    let initialize_mask_colour =
                        |colour: &mut crate::storage::gpu::StateCacheHandle<'_>| {
                            device.with_cmd_buffer(|cmd| unsafe {
                                device.functions().cmd_fill_buffer(
                                    cmd.raw(),
                                    colour.buffer,
                                    0,
                                    vk::WHOLE_SIZE,
                                    0,
                                );
                            });
                        };
                    let mask_colour = if **reset_mask_depth {
                        let mut colour = mask_colour.unpack();
                        initialize_mask_colour(&mut colour);
                        colour
                    } else {
                        mask_colour.init(initialize_mask_colour)
                    };
                    ctx.submit(device.barrier(
                        SrcBarrierInfo::from_semantics(Stage::TRANSFER, Access::TRANSFER_WRITE),
                        DstBarrierInfo::from_semantics(
                            Stage::COMPUTE_SHADER,
                            Access::SHADER_READ | Access::SHADER_WRITE,
                        ),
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
                    let info = metadata.chunk_info(position);
                    let output = ctx
                        .submit(ctx.alloc_slot_gpu(device, position, &info.mem_dimensions))
                        .await;
                    let descriptor_config = DescriptorConfig::new([
                        &input,
                        &volume_depth,
                        &mask_depth,
                        &mask_colour,
                        &indices,
                        &palette,
                        &params,
                        &output,
                    ]);
                    let begin = info.begin();
                    device.with_cmd_buffer(|cmd| unsafe {
                        let mut bound = pipeline.bind(cmd);
                        bound.push_constant_dyn(&push_constants, |values| {
                            values.scalar(info.logical_dimensions.x().raw)?;
                            values.scalar(info.logical_dimensions.y().raw)?;
                            values.scalar(info.mem_dimensions.x().raw)?;
                            values.scalar(begin.x().raw)?;
                            values.scalar(begin.y().raw)?;
                            values.scalar(camera.frame_size[0])?;
                            values.scalar(camera.frame_size[1])?;
                            for value in camera.origin_zyx {
                                values.scalar(value)?;
                            }
                            for value in camera.forward_zyx {
                                values.scalar(value)?;
                            }
                            for value in camera.right_zyx {
                                values.scalar(value)?;
                            }
                            for value in camera.up_zyx {
                                values.scalar(value)?;
                            }
                            values.scalar(camera.focal_scale)?;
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
