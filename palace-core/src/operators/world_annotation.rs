use std::{alloc::Layout, cell::Cell, sync::Mutex};

use ash::vk;

use crate::{
    array::ChunkIndex,
    data::Vector,
    dim::{D1, D3},
    dtypes::StaticElementType,
    gpu::{Access, Stage},
    op_descriptor,
    operator::{DataParam, OperatorDescriptor, OperatorNetworkNode},
    operators::tensor::{FrameOperator, TensorOperator},
    vulkan::{
        pipeline::{ComputePipelineBuilder, DescriptorConfig, DynPushConstants},
        shader::{ext, Shader},
        state::VulkanState,
        DstBarrierInfo, SrcBarrierInfo,
    },
};

#[derive(Clone, Copy, Debug, Default)]
pub struct WorldAnnotationGpuTimings {
    pub project_bin_ms: f64,
    pub raster_ms: f64,
    pub resolve_ms: f64,
}

static LATEST_GPU_TIMINGS: Mutex<WorldAnnotationGpuTimings> =
    Mutex::new(WorldAnnotationGpuTimings {
        project_bin_ms: 0.0,
        raster_ms: 0.0,
        resolve_ms: 0.0,
    });

pub fn latest_gpu_timings() -> WorldAnnotationGpuTimings {
    LATEST_GPU_TIMINGS
        .lock()
        .map_or_else(|_| WorldAnnotationGpuTimings::default(), |value| *value)
}

struct WorldAnnotationQueries {
    pool: vk::QueryPool,
    pending: Cell<bool>,
    timestamp_period_ns: f64,
}

impl VulkanState for WorldAnnotationQueries {
    unsafe fn deinitialize(&mut self, context: &crate::vulkan::DeviceContext) {
        unsafe { context.functions().destroy_query_pool(self.pool, None) };
    }
}

fn create_world_annotation_queries(
    device: &crate::vulkan::DeviceContext,
    (): (),
) -> Result<WorldAnnotationQueries, crate::Error> {
    let info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(4);
    let pool = unsafe { device.functions().create_query_pool(&info, None) }?;
    Ok(WorldAnnotationQueries {
        pool,
        pending: Cell::new(false),
        timestamp_period_ns: f64::from(device.physical_device_properties().limits.timestamp_period),
    })
}

/// Camera basis used to project persistent physical graph geometry on the GPU. Coordinates use
/// the raycaster's raw physical ZYX convention and depth is physical ray distance.
#[derive(Clone, Copy, Debug, PartialEq, id::Identify)]
pub struct WorldAnnotationCamera {
    pub origin_zyx: [f32; 3],
    pub forward_zyx: [f32; 3],
    pub right_zyx: [f32; 3],
    pub up_zyx: [f32; 3],
    pub focal_scale: f32,
    pub frame_size: [u32; 2],
}

/// Rasterize camera-independent physical points/segments and resolve their nearest fragments
/// against the raycaster's first-opacity depth. The immutable record tensor is content-addressed
/// by the caller, so Palace keeps the GPU allocation across camera changes.
pub fn composite_raycast_world_annotations(
    raycast: FrameOperator,
    records: TensorOperator<D1, StaticElementType<u32>>,
    primitive_count: u32,
    camera: WorldAnnotationCamera,
) -> Result<FrameOperator, crate::Error> {
    if primitive_count == 0 {
        return Ok(raycast);
    }
    let metadata = raycast.metadata;
    Ok(TensorOperator::with_state(
        op_descriptor!(),
        raycast.dtype(),
        metadata,
        (
            raycast,
            records,
            DataParam(primitive_count),
            DataParam(camera),
        ),
        |ctx, positions, loc, (raycast, records, primitive_count, camera)| {
            async move {
                let device = ctx.preferred_device(loc);
                let metadata = raycast.metadata;
                let bin_push = DynPushConstants::new()
                    .scalar::<u32>("chunk_width")
                    .scalar::<u32>("chunk_height")
                    .scalar::<u32>("begin_x")
                    .scalar::<u32>("begin_y")
                    .scalar::<u32>("tiles_x")
                    .scalar::<u32>("tiles_y")
                    .scalar::<u32>("tile_edge")
                    .scalar::<u32>("link_capacity")
                    .scalar::<u32>("primitive_count")
                    .scalar::<u32>("frame_width")
                    .scalar::<u32>("frame_height")
                    .vec::<f32>(3, "camera_origin")
                    .vec::<f32>(3, "camera_forward")
                    .vec::<f32>(3, "camera_right")
                    .vec::<f32>(3, "camera_up")
                    .scalar::<f32>("focal_scale");
                let raster_push = DynPushConstants::new()
                    .scalar::<u32>("chunk_width")
                    .scalar::<u32>("chunk_height")
                    .scalar::<u32>("tiles_x")
                    .scalar::<u32>("tile_edge")
                    .scalar::<u32>("primitive_count")
                    .scalar::<u32>("link_capacity");
                let resolve_push = DynPushConstants::new()
                    .scalar::<u32>("chunk_width")
                    .scalar::<u32>("chunk_height")
                    .scalar::<u32>("memory_width");
                let bin = device.request_state(&bin_push, |device, push| {
                    ComputePipelineBuilder::new(
                        Shader::new(include_str!("world_annotation_bin.glsl"))
                            .ext(Some(ext::INT64_ATOMICS))
                            .push_const_block_dyn(push),
                    )
                    .build(device)
                })?;
                let raster = device.request_state(&raster_push, |device, push| {
                    ComputePipelineBuilder::new(
                        Shader::new(include_str!("world_annotation_raster.glsl"))
                            .ext(Some(ext::INT64_TYPES))
                            .push_const_block_dyn(push),
                    )
                    .build(device)
                })?;
                let resolve = device.request_state(&resolve_push, |device, push| {
                    ComputePipelineBuilder::new(
                        Shader::new(include_str!("world_annotation_resolve.glsl"))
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
                let timestamp_queries =
                    device.request_state((), create_world_annotation_queries)?;
                let timestamp_this_dispatch = positions.len() == 1;
                if timestamp_this_dispatch && timestamp_queries.pending.replace(false) {
                    let mut values = [0_u64; 4];
                    if unsafe {
                        device.functions().get_query_pool_results(
                            timestamp_queries.pool,
                            0,
                            &mut values,
                            vk::QueryResultFlags::TYPE_64,
                        )
                    }
                    .is_ok()
                    {
                        let milliseconds = |begin: usize, end: usize| {
                            values[end].saturating_sub(values[begin]) as f64
                                * timestamp_queries.timestamp_period_ns
                                / 1_000_000.0
                        };
                        if let Ok(mut timings) = LATEST_GPU_TIMINGS.lock() {
                            *timings = WorldAnnotationGpuTimings {
                                project_bin_ms: milliseconds(0, 1),
                                raster_ms: milliseconds(1, 2),
                                resolve_ms: milliseconds(2, 3),
                            };
                        }
                    }
                }
                for position in positions {
                    let info = metadata.chunk_info(position);
                    const TILE_EDGE: u32 = 16;
                    const MAX_LINKS: usize = 16_777_216;
                    let tiles_x = info.logical_dimensions.x().raw.div_ceil(TILE_EDGE).max(1);
                    let tiles_y = info.logical_dimensions.y().raw.div_ceil(TILE_EDGE).max(1);
                    let tile_count = usize::try_from(tiles_x)?
                        .checked_mul(usize::try_from(tiles_y)?)
                        .ok_or("world annotation tile grid is too large")?;
                    // A global append buffer uses memory in proportion to actual coverage and
                    // keeps dense tiles from reserving primitive_count slots each. Overflow is
                    // handled by the exact raster fallback below, never by dropping geometry.
                    let link_capacity = usize::try_from(**primitive_count)?
                        .checked_mul(tile_count.min(64))
                        .ok_or("world annotation tile index is too large")?;
                    let link_capacity = link_capacity.min(MAX_LINKS).max(1);
                    let keys = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            raycast.chunks.descriptor().id,
                            position,
                            "state_world_annotation_key",
                            Layout::array::<u64>(metadata.chunk_size.hmul())?,
                        ))
                        .await
                        .unpack();
                    let heads = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            raycast.chunks.descriptor().id,
                            position,
                            "state_world_annotation_tile_heads",
                            Layout::array::<u32>(tile_count)?,
                        ))
                        .await
                        .unpack();
                    let links = ctx
                        .submit(
                            ctx.access_state_cache_gpu_for(
                                device,
                                raycast.chunks.descriptor().id,
                                position,
                                "state_world_annotation_tile_links",
                                Layout::array::<u32>(
                                    link_capacity
                                        .checked_mul(2)
                                        .ok_or("world annotation link buffer is too large")?,
                                )?,
                            ),
                        )
                        .await
                        .unpack();
                    let projected = ctx
                        .submit(
                            ctx.access_state_cache_gpu_for(
                                device,
                                raycast.chunks.descriptor().id,
                                position,
                                "state_world_annotation_projected",
                                Layout::array::<u32>(
                                    usize::try_from(**primitive_count)?
                                        .checked_mul(8)
                                        .ok_or("world annotation projection buffer is too large")?,
                                )?,
                            ),
                        )
                        .await
                        .unpack();
                    let counter = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            raycast.chunks.descriptor().id,
                            position,
                            "state_world_annotation_link_counter",
                            Layout::new::<u32>(),
                        ))
                        .await
                        .unpack();
                    device.with_cmd_buffer(|cmd| unsafe {
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            heads.buffer,
                            0,
                            vk::WHOLE_SIZE,
                            u32::MAX,
                        );
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            keys.buffer,
                            0,
                            vk::WHOLE_SIZE,
                            u32::MAX,
                        );
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            counter.buffer,
                            0,
                            vk::WHOLE_SIZE,
                            0,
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
                    let origin: Vector<D3, f32> = camera.origin_zyx.into();
                    let forward: Vector<D3, f32> = camera.forward_zyx.into();
                    let right: Vector<D3, f32> = camera.right_zyx.into();
                    let up: Vector<D3, f32> = camera.up_zyx.into();
                    device.with_cmd_buffer(|cmd| unsafe {
                        if timestamp_this_dispatch {
                            device.functions().cmd_reset_query_pool(
                                cmd.raw(),
                                timestamp_queries.pool,
                                0,
                                4,
                            );
                            device.functions().cmd_write_timestamp2(
                                cmd.raw(),
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                timestamp_queries.pool,
                                0,
                            );
                        }
                        let mut bound = bin.bind(cmd);
                        bound.push_constant_dyn(&bin_push, |values| {
                            values.scalar(info.logical_dimensions.x().raw)?;
                            values.scalar(info.logical_dimensions.y().raw)?;
                            values.scalar(begin.x().raw)?;
                            values.scalar(begin.y().raw)?;
                            values.scalar(tiles_x)?;
                            values.scalar(tiles_y)?;
                            values.scalar(TILE_EDGE)?;
                            values.scalar(u32::try_from(link_capacity)?)?;
                            values.scalar(**primitive_count)?;
                            values.scalar(camera.frame_size[0])?;
                            values.scalar(camera.frame_size[1])?;
                            values.vec(&origin)?;
                            values.vec(&forward)?;
                            values.vec(&right)?;
                            values.vec(&up)?;
                            values.scalar(camera.focal_scale)?;
                            Ok(())
                        });
                        bound.write_descriptor_set(
                            0,
                            DescriptorConfig::new([
                                &records, &heads, &links, &projected, &counter, &keys,
                            ]),
                        );
                        bound.dispatch(device, **primitive_count as usize);
                        if timestamp_this_dispatch {
                            device.functions().cmd_write_timestamp2(
                                cmd.raw(),
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                timestamp_queries.pool,
                                1,
                            );
                        }
                    });
                    ctx.submit(device.barrier(
                        SrcBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_WRITE),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
                    ))
                    .await;
                    device.with_cmd_buffer(|cmd| unsafe {
                        let mut bound = raster.bind(cmd);
                        bound.push_constant_dyn(&raster_push, |values| {
                            values.scalar(info.logical_dimensions.x().raw)?;
                            values.scalar(info.logical_dimensions.y().raw)?;
                            values.scalar(tiles_x)?;
                            values.scalar(TILE_EDGE)?;
                            values.scalar(**primitive_count)?;
                            values.scalar(u32::try_from(link_capacity)?)?;
                            Ok(())
                        });
                        bound.write_descriptor_set(
                            0,
                            DescriptorConfig::new([
                                &records, &heads, &links, &projected, &keys, &counter,
                            ]),
                        );
                        bound.dispatch(
                            device,
                            usize::try_from(info.logical_dimensions.hmul()).unwrap(),
                        );
                        if timestamp_this_dispatch {
                            device.functions().cmd_write_timestamp2(
                                cmd.raw(),
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                timestamp_queries.pool,
                                2,
                            );
                        }
                    });
                    ctx.submit(device.barrier(
                        SrcBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_WRITE),
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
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
                    let depth = ctx
                        .submit(ctx.access_state_cache_gpu_for(
                            device,
                            raycast.chunks.descriptor().id,
                            position,
                            "state_depth",
                            Layout::array::<f32>(metadata.chunk_size.hmul())?,
                        ))
                        .await
                        .unpack();
                    let output = ctx
                        .submit(ctx.alloc_slot_gpu(device, position, &info.mem_dimensions))
                        .await;
                    device.with_cmd_buffer(|cmd| unsafe {
                        let mut bound = resolve.bind(cmd);
                        bound.push_constant_dyn(&resolve_push, |values| {
                            values.scalar(info.logical_dimensions.x().raw)?;
                            values.scalar(info.logical_dimensions.y().raw)?;
                            values.scalar(info.mem_dimensions.x().raw)?;
                            Ok(())
                        });
                        bound.write_descriptor_set(
                            0,
                            DescriptorConfig::new([&colour, &depth, &records, &keys, &output]),
                        );
                        bound
                            .dispatch(device, usize::try_from(info.mem_dimensions.hmul()).unwrap());
                        if timestamp_this_dispatch {
                            device.functions().cmd_write_timestamp2(
                                cmd.raw(),
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                timestamp_queries.pool,
                                3,
                            );
                            timestamp_queries.pending.set(true);
                        }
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
