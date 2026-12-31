use std::alloc::Layout;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use crevice::glsl::GlslStruct;

use crate::{
    array::{ImageMetaData, VolumeEmbeddingData, VolumeMetaData},
    chunk_utils::{
        ChunkRequestBudget, FeedbackTableElement, PageTableTarget, RequestTable,
        RequestTableResult, UseTable,
    },
    data::{GlobalCoordinate, Matrix, Vector},
    dim::*,
    dtypes::{DType, ElementType, StaticElementType},
    gpu::{Access, Stage},
    op_descriptor,
    operator::{DataParam, OperatorDescriptor, OperatorNetworkNode},
    operators::tensor::TensorOperator,
    runtime::FrameNumber,
    storage::{
        gpu::{buffer_address, BufferAddress},
        DataVersionType,
    },
    transfunc::TransFuncOperator,
    vulkan::{
        memory::TempRessource,
        pipeline::{
            AsDescriptors, ComputePipelineBuilder, DescriptorConfig, GraphicsPipelineBuilder,
            LocalSizeConfig,
        },
        shader::Shader,
        DstBarrierInfo, SrcBarrierInfo,
    },
    Error,
};
use id::{Id, Identify};

#[cfg(feature = "python")]
use crate::array::{PyTensorEmbeddingData, PyTensorMetaData};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3_stub_gen::derive::*;

use super::tensor::{FrameOperator, ImageOperator, LODVolumeOperator, VolumeOperator};

/// Constant-brick table of one raycast source: per pyramid level (finest first), an optional
/// f32 tensor with one element per brick of that level. An element is the brick's uniform value
/// when the whole brick is known to hold that value (for example a chunk absent from a Zarr
/// store, which reads as the fill value), and [`crate::operators::const_chunks::MARKER_NOT_CONST_BITS`]
/// otherwise. A brick known to be constant is classified from the table and never requested,
/// so empty space neither costs uploads nor occupies device cache. Levels without a table
/// (`None`) are sampled normally.
pub type ConstBrickTable = Vec<Option<VolumeOperator<StaticElementType<f32>>>>;

#[cfg_attr(feature = "python", pyclass)]
#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[derive(state_link::State, Clone)]
pub struct TrackballState {
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub eye: Vector<D3, f32>, //Relative to center
    #[cfg(not(feature = "python"))]
    pub eye: Vector<D3, f32>, //Relative to center
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub center: Vector<D3, f32>,
    #[cfg(not(feature = "python"))]
    pub center: Vector<D3, f32>,
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub up: Vector<D3, f32>,
    #[cfg(not(feature = "python"))]
    pub up: Vector<D3, f32>,
}

impl TrackballState {
    pub fn new(eye: Vector<D3, f32>, center: Vector<D3, f32>, up: Vector<D3, f32>) -> Self {
        Self { eye, center, up }
    }

    pub fn pan_around(&mut self, delta: Vector<D2, i32>) {
        let look = -self.eye;
        let look_len = look.length();
        let left = self.up.cross(look).normalized();
        let move_factor = 0.005;
        let delta = delta.map(|v| v as f32 * move_factor);

        let new_look = (look.normalized() + self.up.scale(delta.y()) + left.scale(-delta.x()))
            .normalized()
            .scale(look_len);

        self.eye = -new_look;
        let left = self.up.cross(new_look);
        self.up = new_look.cross(left).normalized();
    }
    pub fn move_inout(&mut self, delta: f32) {
        let look = -self.eye;
        let new_look = look.scale(1.0 - delta * 0.1);
        self.eye = -new_look;
    }
    pub fn view_mat(&self) -> Matrix<D4, f32> {
        cgmath::Matrix4::look_at_rh(
            (self.eye + self.center).into(),
            self.center.into(),
            self.up.into(),
        )
        .into()
    }
}

#[cfg(feature = "python")]
#[pymethods]
#[gen_stub_pymethods]
impl TrackballState {
    #[new]
    fn py_new(eye: Vector<D3, f32>, center: Vector<D3, f32>, up: Vector<D3, f32>) -> Self {
        Self::new(eye, center, up)
    }

    fn store(&self, py: pyo3::Python, store: &::state_link::py::Store) -> pyo3::PyObject {
        self.store_py(py, store)
    }
}

#[derive(Clone, state_link::State)]
#[cfg_attr(feature = "python", pyclass)]
#[cfg_attr(feature = "python", gen_stub_pyclass)]
pub struct CameraState {
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub fov: f32,
    #[cfg(not(feature = "python"))]
    pub fov: f32,
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub trackball: TrackballState,
    #[cfg(not(feature = "python"))]
    pub trackball: TrackballState,
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub near_plane: f32,
    #[cfg(not(feature = "python"))]
    pub near_plane: f32,
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub far_plane: f32,
    #[cfg(not(feature = "python"))]
    pub far_plane: f32,
}
impl CameraState {
    pub fn for_volume(
        input_metadata: VolumeMetaData,
        embedding_data: VolumeEmbeddingData,
        fov: f32,
    ) -> Self {
        let real_size = embedding_data.spacing * input_metadata.dimensions.raw().f32();
        let dist = real_size.length() * 1.5;

        let eye = [dist, 0.0, 0.0].into();
        let center = real_size.scale(0.5);
        let up = [0.0_f32, 1.0, 0.0].into();

        let near_plane = embedding_data.spacing.hmin();
        let far_plane = 20.0 * dist;

        let trackball = TrackballState { eye, center, up };
        Self {
            trackball,
            fov,
            near_plane,
            far_plane,
        }
    }
}

impl CameraState {
    pub fn new(trackball: TrackballState, fov: f32, near_plane: f32, far_plane: f32) -> Self {
        Self {
            trackball,
            fov,
            near_plane,
            far_plane,
        }
    }

    pub fn projection_mat(&self, size: Vector<D2, GlobalCoordinate>) -> Matrix<D4, f32> {
        let perspective: Matrix<D4, f32> = cgmath::perspective(
            cgmath::Deg(self.fov),
            size.x().raw as f32 / size.y().raw as f32,
            self.near_plane,
            self.far_plane,
        )
        .into();
        let matrix = perspective * &self.trackball.view_mat();
        matrix
    }
}

#[cfg(feature = "python")]
#[pymethods]
#[gen_stub_pymethods]
impl CameraState {
    #[new]
    fn py_new(trackball: TrackballState, fov: f32, near_plane: f32, far_plane: f32) -> Self {
        Self::new(trackball, fov, near_plane, far_plane)
    }

    #[staticmethod]
    #[pyo3(name = "for_volume")]
    pub fn for_volume_py(
        input_metadata: PyTensorMetaData,
        embedding_data: PyTensorEmbeddingData,
        fov: f32,
    ) -> PyResult<Self> {
        Ok(Self::for_volume(
            input_metadata.try_into_dim()?,
            embedding_data.try_into_dim()?,
            fov,
        ))
    }

    fn store(&self, py: pyo3::Python, store: &state_link::py::Store) -> pyo3::PyObject {
        self.store_py(py, store)
    }
}

pub fn entry_exit_points(
    input_metadata: VolumeMetaData,
    embedding_data: VolumeEmbeddingData,
    result_metadata: ImageMetaData,
    projection_mat: Matrix<D4, f32>,
) -> ImageOperator<StaticElementType<[f32; 8]>> {
    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable, GlslStruct)]
    struct PushConstantsFirstEEP {
        norm_to_projection: Matrix<D4, f32>,
        norm_to_world: Matrix<D4, f32>,
        eye_world: Vector<D3, f32>,
        eye_valid: u32,
        out_mem_dim: Vector<D2, u32>,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable, GlslStruct)]
    struct PushConstantsInVolumeFix {
        projection_to_norm: Matrix<D4, f32>,
        norm_to_world: Matrix<D4, f32>,
        eye_world: Vector<D3, f32>,
        eye_valid: u32,
        out_mem_dim: Vector<D2, u32>,
    }

    TensorOperator::unbatched(
        op_descriptor!().unstable(),
        Default::default(),
        result_metadata,
        (
            DataParam(input_metadata),
            DataParam(embedding_data),
            DataParam(result_metadata),
            DataParam(projection_mat),
        ),
        move |ctx, pos, loc, (m_in, embedding_data, m_out, transform)| {
            async move {
                let device = ctx.preferred_device(loc);

                let out_info = m_out.chunk_info(pos);

                let norm_to_world = Matrix::from_scale(
                    &(&m_in.dimensions.map(|v| v.raw as f32) * &embedding_data.spacing),
                )
                .to_homogeneous();
                let norm_to_projection = **transform * &norm_to_world;
                let projection_to_norm = norm_to_projection.invert().unwrap();

                // The camera position, in the same world frame the projection was built in. A
                // perspective projection maps its own centre to clip `w == 0`, so the centre is
                // the preimage of the homogeneous clip point `(x, y, z, w) = (0, 0, 1, 0)`
                // (Palace stores homogeneous vectors as `[w, z, y, x]`). The entry/exit pass
                // writes each entry point's distance from this position so that the
                // raycaster's first-opacity attachment is measured from the camera rather than
                // from the volume's surface. An orthographic projection has no centre — `w`
                // stays zero — and then the attachment stays entry-relative.
                let eye_norm =
                    projection_to_norm * &Vector::<D4, f32>::from([0.0_f32, 1.0, 0.0, 0.0]);
                let (eye_world, eye_valid) = if eye_norm[0].abs() > 1e-12 {
                    let eye_norm = Vector::<D3, f32>::from([
                        eye_norm[1] / eye_norm[0],
                        eye_norm[2] / eye_norm[0],
                        eye_norm[3] / eye_norm[0],
                    ]);
                    (norm_to_world.transform(&eye_norm), 1)
                } else {
                    (Vector::<D3, f32>::fill(0.0), 0)
                };

                let (render_pass, pipeline_eep) = device.request_state((), |device, ()| {
                    let subpass = vk::SubpassDescription::default()
                        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                        .color_attachments(&[]);

                    let dependency_info = vk::SubpassDependency::default()
                        .src_subpass(vk::SUBPASS_EXTERNAL)
                        .dst_subpass(0)
                        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE);

                    let subpasses = &[subpass];
                    let dependency_infos = &[dependency_info];
                    let render_pass_info = vk::RenderPassCreateInfo::default()
                        .attachments(&[])
                        .subpasses(subpasses)
                        .dependencies(dependency_infos);

                    let render_pass = unsafe {
                        device
                            .functions()
                            .create_render_pass(&render_pass_info, None)
                    }?;

                    let pipeline = GraphicsPipelineBuilder::new(
                        Shader::new(include_str!("entryexitpoints.vert"))
                            .push_const_block::<PushConstantsFirstEEP>(),
                        Shader::new(include_str!("entryexitpoints.frag"))
                            .push_const_block::<PushConstantsFirstEEP>(),
                    )
                    .use_push_descriptor(true)
                    .build(
                        device,
                        |shader_stages, pipeline_layout, build_pipeline| {
                            let dynamic_states =
                                [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
                            let dynamic_info = vk::PipelineDynamicStateCreateInfo::default()
                                .dynamic_states(&dynamic_states);

                            let vertex_input_info =
                                vk::PipelineVertexInputStateCreateInfo::default();

                            let input_assembly_info =
                                vk::PipelineInputAssemblyStateCreateInfo::default()
                                    .primitive_restart_enable(false)
                                    .topology(vk::PrimitiveTopology::TRIANGLE_STRIP);

                            let viewport_state_info =
                                vk::PipelineViewportStateCreateInfo::default()
                                    .viewport_count(1)
                                    .scissor_count(1);

                            let rasterizer_info =
                                vk::PipelineRasterizationStateCreateInfo::default()
                                    .depth_clamp_enable(false)
                                    .rasterizer_discard_enable(false)
                                    .polygon_mode(vk::PolygonMode::FILL)
                                    .line_width(1.0)
                                    .cull_mode(vk::CullModeFlags::NONE)
                                    .front_face(vk::FrontFace::CLOCKWISE)
                                    .depth_bias_enable(false);

                            let multi_sampling_info =
                                vk::PipelineMultisampleStateCreateInfo::default()
                                    .sample_shading_enable(false)
                                    .rasterization_samples(vk::SampleCountFlags::TYPE_1);

                            let color_blend_attachment =
                                vk::PipelineColorBlendAttachmentState::default()
                                    .color_write_mask(
                                        vk::ColorComponentFlags::R
                                            | vk::ColorComponentFlags::G
                                            | vk::ColorComponentFlags::B
                                            | vk::ColorComponentFlags::A,
                                    )
                                    .src_color_blend_factor(vk::BlendFactor::ONE)
                                    .dst_color_blend_factor(vk::BlendFactor::ONE)
                                    .color_blend_op(vk::BlendOp::ADD)
                                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                                    .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                                    .alpha_blend_op(vk::BlendOp::ADD)
                                    .blend_enable(true);

                            let color_blend_attachments =
                                [color_blend_attachment, color_blend_attachment];
                            let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
                                .logic_op_enable(false)
                                .attachments(&color_blend_attachments);

                            let info = vk::GraphicsPipelineCreateInfo::default()
                                .stages(shader_stages)
                                .vertex_input_state(&vertex_input_info)
                                .input_assembly_state(&input_assembly_info)
                                .viewport_state(&viewport_state_info)
                                .rasterization_state(&rasterizer_info)
                                .multisample_state(&multi_sampling_info)
                                .color_blend_state(&color_blending)
                                .dynamic_state(&dynamic_info)
                                .layout(pipeline_layout)
                                .render_pass(render_pass)
                                .subpass(0);
                            build_pipeline(&info)
                        },
                    )?;

                    Ok((render_pass, pipeline))
                })?;

                let pipeline_in_volume_fix = device.request_state((), |device, ()| {
                    ComputePipelineBuilder::new(
                        Shader::new(include_str!("entrypoints_inside.glsl"))
                            .push_const_block::<PushConstantsInVolumeFix>(),
                    )
                    .local_size(LocalSizeConfig::Auto2D)
                    .build(device)
                })?;

                let out_dim = out_info.logical_dimensions;
                let width = out_dim.x().into();
                let height = out_dim.y().into();
                let extent = vk::Extent2D::default().width(width).height(height);

                let framebuffer_info = vk::FramebufferCreateInfo::default()
                    .render_pass(*render_pass)
                    .attachments(&[])
                    .width(width)
                    .height(height)
                    .layers(1);

                let framebuffer = TempRessource::new(
                    device,
                    unsafe {
                        device
                            .functions()
                            .create_framebuffer(&framebuffer_info, None)
                    }
                    .unwrap(),
                );

                // Actual rendering
                let gpu_brick_out = ctx
                    .submit(ctx.alloc_slot_gpu(device, pos, &out_info.mem_dimensions))
                    .await;

                device.with_cmd_buffer(|cmd| {
                    unsafe {
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            gpu_brick_out.buffer,
                            0,
                            gpu_brick_out.size,
                            0x0,
                        )
                    };
                });
                ctx.submit(device.barrier(
                    SrcBarrierInfo::from_semantics(Stage::TRANSFER, Access::TRANSFER_WRITE),
                    DstBarrierInfo::from_semantics(
                        Stage::FRAGMENT_SHADER,
                        Access::SHADER_READ | Access::SHADER_WRITE,
                    ),
                ))
                .await;

                let render_pass_info = vk::RenderPassBeginInfo::default()
                    .render_pass(*render_pass)
                    .framebuffer(*framebuffer)
                    .render_area(
                        vk::Rect2D::default()
                            .offset(vk::Offset2D::default().x(0).y(0))
                            .extent(extent),
                    )
                    .clear_values(&[]);

                // Setup the viewport such that only the content of the current tile is rendered
                let offset = out_info.begin().map(|v| v.raw as f32);
                let full_size = m_out.dimensions.map(|v| v.raw as f32);
                let tile_size = out_info.logical_dimensions.map(|v| v.raw as f32);
                let scale_factor = full_size / tile_size;
                let size = tile_size * scale_factor;
                let viewport = vk::Viewport::default()
                    .x(-offset.x())
                    .y(-offset.y())
                    .width(size.x())
                    .height(size.y())
                    .min_depth(0.0)
                    .max_depth(1.0);

                let scissor = vk::Rect2D::default()
                    .offset(vk::Offset2D::default().x(0).y(0))
                    .extent(extent);

                let push_constants = PushConstantsFirstEEP {
                    out_mem_dim: out_info.mem_dimensions.try_into_elem().unwrap(),
                    norm_to_projection,
                    norm_to_world,
                    eye_world,
                    eye_valid,
                };
                let descriptor_config = DescriptorConfig::new([&gpu_brick_out]);

                device.with_cmd_buffer(|cmd| unsafe {
                    let mut pipeline = pipeline_eep.bind(cmd);

                    device.functions().cmd_begin_render_pass(
                        pipeline.cmd().raw(),
                        &render_pass_info,
                        vk::SubpassContents::INLINE,
                    );
                    device
                        .functions()
                        .cmd_set_viewport(pipeline.cmd().raw(), 0, &[viewport]);
                    device
                        .functions()
                        .cmd_set_scissor(pipeline.cmd().raw(), 0, &[scissor]);

                    pipeline.push_descriptor_set(0, descriptor_config);

                    pipeline.push_constant_at(
                        push_constants,
                        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    );

                    device.functions().cmd_draw(cmd.raw(), 14, 1, 0, 0);

                    device.functions().cmd_end_render_pass(cmd.raw());
                });

                // Fix entry points in case the camera is inside the volume:

                ctx.submit(device.barrier(
                    SrcBarrierInfo::from_semantics(Stage::FRAGMENT_SHADER, Access::SHADER_WRITE),
                    DstBarrierInfo::from_semantics(
                        Stage::COMPUTE_SHADER,
                        Access::SHADER_READ | Access::SHADER_WRITE,
                    ),
                ))
                .await;

                let global_size = out_info.mem_dimensions.raw().push_dim_large(1);

                device.with_cmd_buffer(|cmd| {
                    let descriptor_config = DescriptorConfig::new([&gpu_brick_out]);

                    let consts = PushConstantsInVolumeFix {
                        projection_to_norm,
                        norm_to_world,
                        eye_world,
                        eye_valid,
                        out_mem_dim: out_info.mem_dimensions.try_into_elem().unwrap(),
                    };

                    unsafe {
                        let mut pipeline = pipeline_in_volume_fix.bind(cmd);

                        pipeline.push_constant(consts);
                        pipeline.write_descriptor_set(0, descriptor_config);
                        pipeline.dispatch3d(global_size);
                    }
                });

                unsafe {
                    gpu_brick_out.initialized(
                        *ctx,
                        SrcBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_WRITE),
                    )
                };

                Ok(())
            }
            .into()
        },
    )
}

#[cfg_attr(feature = "python", gen_stub_pyclass_enum)]
#[cfg_attr(feature = "python", pyclass(eq, eq_int))]
#[derive(state_link::State, Clone, Copy, Debug, PartialEq, Eq, id::Identify)]
pub enum CompositingMode {
    MOP,
    DVR,
}

impl CompositingMode {
    fn define_name(&self) -> &'static str {
        match self {
            CompositingMode::MOP => "COMPOSITING_MOP",
            CompositingMode::DVR => "COMPOSITING_DVR",
        }
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass_enum)]
#[cfg_attr(feature = "python", pyclass(eq, eq_int))]
#[derive(state_link::State, Clone, Copy, Debug, PartialEq, Eq, id::Identify)]
pub enum Shading {
    None,
    Phong,
}

/// Scalar interpretation used while marching a ray. Isosurfaces retain the previous scalar per
/// pixel across progressive passes, so a missing chunk or deadline cannot lose a crossing at the
/// resume boundary.
#[cfg_attr(feature = "python", gen_stub_pyclass_enum)]
#[cfg_attr(feature = "python", pyclass(eq, eq_int))]
#[derive(state_link::State, Clone, Copy, Debug, PartialEq, Eq, id::Identify)]
pub enum RenderMode {
    Volume,
    Isosurface,
}

impl Default for RenderMode {
    fn default() -> Self {
        Self::Volume
    }
}

impl Shading {
    fn define_name(&self) -> &'static str {
        match self {
            Shading::None => "SHADING_NONE",
            Shading::Phong => "SHADING_PHONG",
        }
    }
}

#[cfg_attr(feature = "python", gen_stub_pyclass_enum)]
#[cfg_attr(feature = "python", pyclass(eq, eq_int))]
#[derive(state_link::State, Clone, Copy, Debug, PartialEq, Eq, Identify)]
pub enum RaycastQuality {
    Progressive,
    PreviewOnly,
}

#[cfg_attr(feature = "python", gen_stub_pyclass)]
#[cfg_attr(feature = "python", pyclass)]
#[derive(state_link::State, Clone, Copy, Debug, Identify)]
pub struct RaycasterConfig {
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub lod_coarseness: f32,
    #[cfg(not(feature = "python"))]
    pub lod_coarseness: f32,
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub preview_lod_coarseness_modifier: f32,
    #[cfg(not(feature = "python"))]
    pub preview_lod_coarseness_modifier: f32,
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub oversampling_factor: f32,
    #[cfg(not(feature = "python"))]
    pub oversampling_factor: f32,
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub compositing_mode: CompositingMode,
    #[cfg(not(feature = "python"))]
    pub compositing_mode: CompositingMode,
    #[cfg(feature = "python")]
    #[pyo3(get, set)]
    pub shading: Shading,
    pub render_mode: RenderMode,
    /// Return a complete coarse preview and retain it across repeated interactive requests.
    /// Full-quality callers keep this false and refine the same volume normally.
    pub quality: RaycastQuality,
    pub isosurface_value: f32,
    pub isosurface_opacity: f32,
    #[cfg(not(feature = "python"))]
    pub shading: Shading,
}

impl RaycasterConfig {
    pub fn new() -> Self {
        Default::default()
    }
}

#[cfg(feature = "python")]
#[pymethods]
#[gen_stub_pymethods]
impl RaycasterConfig {
    #[new]
    fn py_new() -> Self {
        Self::new()
    }

    fn store(&self, py: pyo3::Python, store: &state_link::py::Store) -> pyo3::PyObject {
        self.store_py(py, store)
    }
}

impl Default for RaycasterConfig {
    fn default() -> Self {
        RaycasterConfig {
            lod_coarseness: 1.0,
            preview_lod_coarseness_modifier: 4.0,
            oversampling_factor: 1.0,
            compositing_mode: CompositingMode::MOP,
            shading: Shading::None,
            render_mode: RenderMode::Volume,
            quality: RaycastQuality::Progressive,
            isosurface_value: 0.0,
            isosurface_opacity: 1.0,
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, PartialOrd)]
enum RaycastingState {
    Empty = 0,
    RenderingPreview = 1,
    PreviewDone = 2,
    RenderingFull = 3,
    Done = 4,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::AnyBitPattern)]
struct RawRaycastingState(u8);

#[repr(C)]
#[derive(Copy, Clone)]
struct RawSharedRaycastingStateInner {
    frame: FrameNumber,
    preview_done: bool,
    next_preview_done: bool,
}

impl Default for RawSharedRaycastingStateInner {
    fn default() -> Self {
        Self {
            frame: FrameNumber::first(),
            preview_done: false,
            next_preview_done: false,
        }
    }
}

#[repr(C)]
#[derive(Default)]
struct RawSharedRaycastingState {
    inner: std::cell::Cell<RawSharedRaycastingStateInner>,
}

impl RawSharedRaycastingState {
    fn preview_all_done(&self, current_frame: FrameNumber) -> bool {
        let mut current = self.inner.get();
        if current.frame != current_frame {
            current.frame = current_frame;
            current.preview_done = current.next_preview_done;
            current.next_preview_done = true;
            self.inner.set(current);
        }
        current.preview_done
    }
    fn mark_preview_not_done(&self) {
        let mut current = self.inner.get();
        current.next_preview_done = false;
        self.inner.set(current);
    }
}

impl From<RaycastingState> for RawRaycastingState {
    fn from(value: RaycastingState) -> Self {
        RawRaycastingState(value as u8)
    }
}
impl RawRaycastingState {
    fn unpack(&self) -> RaycastingState {
        (*self).into()
    }
}

impl From<RawRaycastingState> for RaycastingState {
    fn from(value: RawRaycastingState) -> Self {
        match value.0 {
            0 => RaycastingState::Empty,
            1 => RaycastingState::RenderingPreview,
            2 => RaycastingState::PreviewDone,
            3 => RaycastingState::RenderingFull,
            4 => RaycastingState::Done,
            _ => panic!("Invalid state"),
        }
    }
}

pub fn raycast<E: ElementType>(
    input: LODVolumeOperator<E>,
    entry_exit_points: ImageOperator<StaticElementType<[f32; 8]>>,
    const_brick_table: Option<LODVolumeOperator<E>>,
    tf: TransFuncOperator,
    config: RaycasterConfig,
) -> Result<FrameOperator, Error> {
    raycast_impl(
        vec![input],
        entry_exit_points,
        const_brick_table,
        vec![tf],
        vec![Matrix::<D4, f32>::identity(D4::new())],
        Vector::<D3, f32>::fill(0.0),
        config,
        vec![None],
        Vec::new(),
    )
}

/// March two co-registered scalar channels in one progressive Palace pass.
///
/// This is deliberately not two finished images blended afterwards: both transfer functions are
/// evaluated at every ray sample, composed in channel order, and only then accumulated along the
/// ray. The channels must share their complete physical pyramid so one entry/exit surface and LOD
/// decision remain exact. Mixed volume/isosurface channels will be admitted when the progressive
/// crossing state is generalized per channel; today this entry point is volume DVR only.
pub fn raycast_two<E: ElementType>(
    inputs: [LODVolumeOperator<E>; 2],
    entry_exit_points: ImageOperator<StaticElementType<[f32; 8]>>,
    transfers: [TransFuncOperator; 2],
    config: RaycasterConfig,
) -> Result<FrameOperator, Error> {
    raycast_multi(inputs.into(), entry_exit_points, transfers.into(), config)
}

/// March up to [`MAX_RAYCAST_CHANNELS`] co-registered scalar channels in one ordered progressive Palace pass.
pub fn raycast_multi<E: ElementType>(
    inputs: Vec<LODVolumeOperator<E>>,
    entry_exit_points: ImageOperator<StaticElementType<[f32; 8]>>,
    transfers: Vec<TransFuncOperator>,
    config: RaycasterConfig,
) -> Result<FrameOperator, Error> {
    let source_from_ray = vec![Matrix::<D4, f32>::identity(D4::new()); inputs.len()];
    raycast_multi_placed(
        inputs,
        entry_exit_points,
        transfers,
        source_from_ray,
        Vector::<D3, f32>::fill(0.0),
        config,
    )
}

/// Uniform cubic B-spline displacement of one placed source (pull-back): the source is sampled
/// at `p + unit_scale * sum_levels D_l(p + physical_offset_xyz)`. Levels are summed grids over
/// the same two or three axes (the first is the base grid).
#[derive(Clone, Debug, PartialEq)]
pub struct RayDisplacement {
    pub physical_offset_xyz: [f32; 3],
    pub unit_scale: f32,
    pub levels: Vec<RayDisplacementLevel>,
}

/// One control grid of a [`RayDisplacement`].
#[derive(Clone, Debug, PartialEq)]
pub struct RayDisplacementLevel {
    /// Field axes as x = 0, y = 1, z = 2; two or three entries.
    pub axes: Vec<u32>,
    /// Physical position of knot 0 and knot spacing, one entry per field axis.
    pub origin: Vec<f32>,
    pub spacing: Vec<f32>,
    /// Knot counts `[n_first, n_second, n_third]` (`n_third` = 1 for two axes).
    pub counts: [u32; 3],
    /// Row-major `(n_third, n_second, n_first)`, three interleaved components per knot (the third
    /// 0 for two axes).
    pub coefficients: std::sync::Arc<[f32]>,
}

/// Largest number of summed grids per displacement (ROZT's `BSPLINE_MAX_GRIDS`; the shader loop
/// bound is injected from this constant).
pub const MAX_DISPLACEMENT_LEVELS: usize = 8;
/// Largest number of coefficient floats over all displaced sources of one raycast: 64 MiB of
/// storage buffer, half of the smallest `maxStorageBufferRange` Vulkan guarantees (2^27 bytes).
/// Buffer offsets are stored as `u32` bits, so they are exact at any buffer size.
pub const MAX_DISPLACEMENT_COEFFICIENTS: usize = 1 << 24;

impl Identify for RayDisplacement {
    fn id(&self) -> Id {
        let mut words: Vec<f32> = vec![
            self.physical_offset_xyz[0],
            self.physical_offset_xyz[1],
            self.physical_offset_xyz[2],
            self.unit_scale,
            f32::from_bits(self.levels.len() as u32),
        ];
        for level in &self.levels {
            words.push(f32::from_bits(level.axes.len() as u32));
            words.extend(level.axes.iter().map(|axis| f32::from_bits(*axis)));
            words.extend(level.counts.iter().map(|count| f32::from_bits(*count)));
            words.extend_from_slice(&level.origin);
            words.extend_from_slice(&level.spacing);
            words.extend_from_slice(&level.coefficients);
        }
        Id::from_data(bytemuck::cast_slice(&words))
    }
}

impl RayDisplacementLevel {
    fn valid(&self, axes: &[u32]) -> bool {
        let dims = self.axes.len();
        (2..=3).contains(&dims)
            && self.axes == axes
            && self.axes.iter().all(|axis| *axis < 3)
            && (0..dims).all(|a| !self.axes[a + 1..].contains(&self.axes[a]))
            && self.origin.len() == dims
            && self.spacing.len() == dims
            && self.counts.iter().all(|value| *value > 0)
            && (dims == 3 || self.counts[2] == 1)
            && self.coefficients.len() == 3 * self.counts.iter().map(|n| *n as usize).product::<usize>()
            && self.origin.iter().chain(self.coefficients.iter()).all(|value| value.is_finite())
            && self.spacing.iter().all(|value| value.is_finite() && *value > 0.0)
    }
}

impl RayDisplacement {
    fn valid(&self) -> bool {
        let Some(first) = self.levels.first() else {
            return false;
        };
        self.levels.len() <= MAX_DISPLACEMENT_LEVELS
            && self.levels.iter().all(|level| level.valid(&first.axes))
            && self
                .physical_offset_xyz
                .iter()
                .chain(std::iter::once(&self.unit_scale))
                .all(|value| value.is_finite())
    }

    fn coefficient_count(&self) -> usize {
        self.levels.iter().map(|level| level.coefficients.len()).sum()
    }

    /// Storage-buffer words. Per channel a 16-float header: level count, offset x, y, z (added
    /// to the source-physical point to obtain the field frame), unit_scale (field units to source
    /// physical units), level table offset. Per level a 16-float record: dims, axis 0, 1, 2,
    /// n 0, 1, 2, origin 0, 1, 2, inverse spacing 0, 1, 2, coefficient offset. The two offsets
    /// are `u32` bit patterns (`floatBitsToUint` in the shader), exact past 2^24 words; counts
    /// stay float values (at most 1024 per axis). Coefficients: row-major (n2, n1, n0), three
    /// interleaved components per knot.
    fn encode(displacements: &[Option<RayDisplacement>], channels: usize) -> Vec<f32> {
        let mut words = vec![0.0f32; 16 * channels];
        for (channel, displacement) in displacements.iter().enumerate().take(channels) {
            let Some(displacement) = displacement else {
                continue;
            };
            let h = channel * 16;
            let table = words.len();
            words[h] = displacement.levels.len() as f32;
            words[h + 1] = displacement.physical_offset_xyz[0];
            words[h + 2] = displacement.physical_offset_xyz[1];
            words[h + 3] = displacement.physical_offset_xyz[2];
            words[h + 4] = displacement.unit_scale;
            words[h + 5] = f32::from_bits(table as u32);
            words.resize(table + 16 * displacement.levels.len(), 0.0);
            for (index, level) in displacement.levels.iter().enumerate() {
                let r = table + 16 * index;
                let offset = words.len();
                words[r] = level.axes.len() as f32;
                for d in 0..3 {
                    words[r + 1 + d] = level.axes.get(d).copied().unwrap_or(0) as f32;
                    words[r + 4 + d] = level.counts[d] as f32;
                    words[r + 7 + d] = level.origin.get(d).copied().unwrap_or(0.0);
                    words[r + 10 + d] = level.spacing.get(d).map_or(0.0, |spacing| 1.0 / spacing);
                }
                words[r + 13] = f32::from_bits(offset as u32);
                words.extend_from_slice(&level.coefficients);
            }
        }
        words
    }
}

/// As [`raycast_multi_placed`], with an optional B-spline displacement per source.
pub fn raycast_multi_placed_displaced<E: ElementType>(
    inputs: Vec<LODVolumeOperator<E>>,
    entry_exit_points: ImageOperator<StaticElementType<[f32; 8]>>,
    transfers: Vec<TransFuncOperator>,
    source_from_ray: Vec<Matrix<D4, f32>>,
    ray_box_extent: Vector<D3, f32>,
    config: RaycasterConfig,
    displacements: Vec<Option<RayDisplacement>>,
) -> Result<FrameOperator, Error> {
    if displacements.len() != inputs.len()
        || displacements
            .iter()
            .flatten()
            .any(|displacement| !displacement.valid())
        || displacements
            .iter()
            .flatten()
            .map(RayDisplacement::coefficient_count)
            .sum::<usize>()
            > MAX_DISPLACEMENT_COEFFICIENTS
    {
        return Err("Palace displacement requires one valid field (or none) per source".into());
    }
    raycast_multi_placed_with(
        inputs,
        entry_exit_points,
        transfers,
        source_from_ray,
        ray_box_extent,
        config,
        displacements,
        Vec::new(),
    )
}

/// The general multi-source entry point: [`raycast_multi_placed_displaced`] (or, with a zero
/// `ray_box_extent`, the co-registered [`raycast_multi`]) with an optional constant-brick table
/// per source. `const_brick_tables` is empty or has one entry per source; each entry has one
/// (optional) table per pyramid level whose dimensions equal that level's dimension in bricks.
#[allow(clippy::too_many_arguments)]
pub fn raycast_multi_sources<E: ElementType>(
    inputs: Vec<LODVolumeOperator<E>>,
    entry_exit_points: ImageOperator<StaticElementType<[f32; 8]>>,
    transfers: Vec<TransFuncOperator>,
    source_from_ray: Vec<Matrix<D4, f32>>,
    ray_box_extent: Vector<D3, f32>,
    config: RaycasterConfig,
    displacements: Vec<Option<RayDisplacement>>,
    const_brick_tables: Vec<ConstBrickTable>,
) -> Result<FrameOperator, Error> {
    if displacements.len() != inputs.len()
        || displacements
            .iter()
            .flatten()
            .any(|displacement| !displacement.valid())
        || displacements
            .iter()
            .flatten()
            .map(RayDisplacement::coefficient_count)
            .sum::<usize>()
            > MAX_DISPLACEMENT_COEFFICIENTS
    {
        return Err("Palace displacement requires one valid field (or none) per source".into());
    }
    validate_const_brick_tables(&inputs, &const_brick_tables)?;
    raycast_multi_placed_with(
        inputs,
        entry_exit_points,
        transfers,
        source_from_ray,
        ray_box_extent,
        config,
        displacements,
        const_brick_tables,
    )
}

fn validate_const_brick_tables<E: ElementType>(
    inputs: &[LODVolumeOperator<E>],
    tables: &[ConstBrickTable],
) -> Result<(), Error> {
    if tables.is_empty() {
        return Ok(());
    }
    if tables.len() != inputs.len() {
        return Err("Palace constant-brick tables require one entry per source".into());
    }
    for (source, (input, table)) in inputs.iter().zip(tables).enumerate() {
        if table.len() != input.levels.len() {
            return Err(format!(
                "constant-brick table of source {source} has {} levels, the source {}",
                table.len(),
                input.levels.len()
            )
            .into());
        }
        for (level, (data, table)) in input.levels.iter().zip(table).enumerate() {
            if let Some(table) = table {
                if table.metadata.dimensions.raw() != data.metadata.dimension_in_chunks().raw() {
                    return Err(format!(
                        "constant-brick table of source {source} level {level} has size {:?}, expected {:?}",
                        table.metadata.dimensions.raw(),
                        data.metadata.dimension_in_chunks().raw()
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

/// March up to [`MAX_RAYCAST_CHANNELS`] scalar volumes in one ray coordinate frame.
///
/// `source_from_ray` maps the entry/exit box's physical coordinates into each source's physical
/// coordinates. Unlike blending completed images, sampling every source at the same ray distance
/// preserves front-to-back opacity when placed volumes overlap or are disjoint.
/// Sources may have different dimensions, chunk shapes and spacings. Their pyramids
/// must have the same nonzero level count; the shared LOD choice conservatively
/// retains the finest level required by any channel's physical sampling footprint.
pub fn raycast_multi_placed<E: ElementType>(
    inputs: Vec<LODVolumeOperator<E>>,
    entry_exit_points: ImageOperator<StaticElementType<[f32; 8]>>,
    transfers: Vec<TransFuncOperator>,
    source_from_ray: Vec<Matrix<D4, f32>>,
    ray_box_extent: Vector<D3, f32>,
    config: RaycasterConfig,
) -> Result<FrameOperator, Error> {
    let displacements = vec![None; inputs.len()];
    raycast_multi_placed_with(
        inputs,
        entry_exit_points,
        transfers,
        source_from_ray,
        ray_box_extent,
        config,
        displacements,
        Vec::new(),
    )
}

/// Most channels (sources) one raycast composes. Per-channel transfer functions, LOD records and
/// displacement headers live in storage buffers sized by the scene, and the shader composes
/// channels as it samples them, keeping a fixed number of cached sample states per ray
/// (`SAMPLE_SLOTS`) and one bit per channel for the channels the ray may still reach. Per-ray
/// state thus grows by one bit per channel; this bound only keeps the per-ray reachability
/// pre-pass (one box test per channel and dispatch) and the feedback tensor indices (16 bits:
/// two per channel and level) small.
pub const MAX_RAYCAST_CHANNELS: usize = 256;

/// Channels assumed to be sampled at each ray step when bounding the per-dispatch work: a sample
/// visits only the channels whose sources the ray may still reach (pieces placed side by side
/// rarely overlap along a ray), not every channel of the scene. The bound adapts to the measured
/// dispatch time from there.
const ASSUMED_CHANNELS_PER_SAMPLE: usize = 16;

/// Most pyramid levels of a multi-channel raycast: the shader keeps a per-ray table of each
/// level's footprint and step over all channels (`MAX_RAY_LEVELS` in raycaster.glsl).
pub const MAX_RAYCAST_LEVELS: usize = 24;

/// Per-dispatch ray sample bounds (in samples times channels, see raycaster.glsl): initial and
/// largest value, and the smallest per-ray bound.
const INITIAL_DISPATCH_CHANNEL_SAMPLES: u32 = 256;
const MAX_DISPATCH_CHANNEL_SAMPLES: u32 = 16384;
const MIN_DISPATCH_SAMPLES: u32 = 4;
/// Device time one dispatch should take; the bound is scaled by target / measured.
const DISPATCH_TARGET: std::time::Duration = std::time::Duration::from_millis(250);
/// Device waits longer than this are logged.
const DISPATCH_REPORT: std::time::Duration = std::time::Duration::from_secs(2);

/// LOD coarseness multiplier of the speculative preview completion pass.
const SPECULATIVE_LOD_FACTOR: f32 = 8.0;

/// Largest factor by which feedback-budget pressure may coarsen a tile's LOD choice.
const MAX_LOD_PRESSURE: f32 = 16.0;

#[allow(clippy::too_many_arguments)]
fn raycast_multi_placed_with<E: ElementType>(
    inputs: Vec<LODVolumeOperator<E>>,
    entry_exit_points: ImageOperator<StaticElementType<[f32; 8]>>,
    transfers: Vec<TransFuncOperator>,
    source_from_ray: Vec<Matrix<D4, f32>>,
    ray_box_extent: Vector<D3, f32>,
    config: RaycasterConfig,
    displacements: Vec<Option<RayDisplacement>>,
    const_brick_tables: Vec<ConstBrickTable>,
) -> Result<FrameOperator, Error> {
    if inputs.is_empty() || inputs.len() > MAX_RAYCAST_CHANNELS || inputs.len() != transfers.len() {
        return Err(format!(
            "Palace multi-channel raycasting requires one to {MAX_RAYCAST_CHANNELS} matched sources and transfers"
        )
        .into());
    }
    let legacy_box = ray_box_extent.iter().all(|value| *value == 0.0);
    if source_from_ray.len() != inputs.len()
        || (!legacy_box
            && ray_box_extent
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0))
    {
        return Err("Palace placed raycasting requires one finite transform per source and a positive ray box".into());
    }
    if config.compositing_mode != CompositingMode::DVR
        || config.shading != Shading::None
        || config.render_mode != RenderMode::Volume
    {
        return Err(
            "multi-channel Palace raycasting currently requires unshaded volume DVR".into(),
        );
    }
    let first = &inputs[0];
    if first.levels.len() > MAX_RAYCAST_LEVELS {
        return Err(format!(
            "multi-channel Palace raycasting supports at most {MAX_RAYCAST_LEVELS} pyramid levels"
        )
        .into());
    }
    if first.levels.is_empty()
        || inputs
            .iter()
            .any(|candidate| candidate.levels.len() != first.levels.len())
    {
        return Err(
            "multi-channel Palace raycasting requires nonempty pyramids with equal level counts"
                .into(),
        );
    }
    // The shader addresses level records with a common channel stride, but each record
    // owns its dimensions, chunk shape, spacing and physical source transform. Only the
    // legacy first-source entry/exit box requires co-registration. A placed scene has
    // an explicit union box and can safely contain different source geometries.
    if legacy_box
        && inputs.iter().skip(1).any(|candidate| {
            first
                .levels
                .iter()
                .zip(&candidate.levels)
                .any(|(a, b)| a.metadata != b.metadata || a.embedding_data != b.embedding_data)
        })
    {
        return Err(
            "unplaced multi-channel Palace raycasting requires co-registered pyramids".into(),
        );
    }
    // Per-source tables are consumed by the multi-channel shader path only.
    let const_brick_tables = if inputs.len() >= 2 {
        const_brick_tables
    } else {
        Vec::new()
    };
    raycast_impl(
        inputs,
        entry_exit_points,
        None,
        transfers,
        source_from_ray,
        ray_box_extent,
        config,
        displacements,
        const_brick_tables,
    )
}

#[allow(clippy::too_many_arguments)]
fn raycast_impl<E: ElementType>(
    inputs: Vec<LODVolumeOperator<E>>,
    entry_exit_points: ImageOperator<StaticElementType<[f32; 8]>>,
    const_brick_table: Option<LODVolumeOperator<E>>,
    transfers: Vec<TransFuncOperator>,
    source_from_ray: Vec<Matrix<D4, f32>>,
    ray_box_extent: Vector<D3, f32>,
    config: RaycasterConfig,
    displacements: Vec<Option<RayDisplacement>>,
    channel_const_tables: Vec<ConstBrickTable>,
) -> Result<FrameOperator, Error> {
    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable, GlslStruct)]
    struct PushConstants {
        request_table: BufferAddress,
        use_table: BufferAddress,
        out_mem_dim: Vector<D2, u32>,
        lod_coarseness: f32,
        oversampling_factor: f32,
        reset_state: u32,
        isosurface_value: f32,
        isosurface_opacity: f32,
        num_levels: u32,
        ray_box_extent: Vector<D3, f32>,
        /// Nonzero for a speculative completion pass: march every unfinished ray to its end
        /// using only resident bricks (the finest resident level, coarser if the wanted one
        /// is missing), write only the output colour and leave the persistent ray state alone.
        speculative: u32,
        /// Samples each ray may march in one dispatch (see `DispatchBudget`).
        max_samples: u32,
        max_samples_padding: u32,
    }

    /// Matches `ChannelTF` in raycaster.glsl (scalar layout).
    #[repr(C)]
    #[derive(bytemuck::Pod, bytemuck::Zeroable, Copy, Clone)]
    struct ChannelTf {
        table: BufferAddress,
        tf_min: f32,
        tf_max: f32,
        tf_len: u32,
        _padding: u32,
    }

    #[repr(C)]
    #[derive(bytemuck::Pod, bytemuck::Zeroable, Copy, Clone)]
    struct LOD {
        page_table_root: BufferAddress,
        const_brick_table_page_table_root: BufferAddress,
        dim: Vector<D3, u32>,
        chunk_dim: Vector<D3, u32>,
        const_brick_table_chunk_dim: Vector<D3, u32>,
        spacing: Vector<D3, f32>,
        /// Row-major homogeneous Palace Z,Y,X transform. Scalar layout keeps these twelve
        /// floats contiguous for the shader's fixed-size array.
        source_from_ray: [f32; 12],
        /// Feedback tensor index of this level's constant-brick table (valid if its root is
        /// not null).
        const_table_index: u32,
        _padding: u32,
    }

    let input = &inputs[0];
    let dtype: DType = input.dtype().into();
    let num_channels = inputs.len();

    if dtype.size != 1 {
        return Err(format!("Tensor element must be one-dimensional: {:?}", dtype).into());
    }

    let const_table_dtype = if let Some(const_brick_table) = &const_brick_table {
        Some(crate::operators::const_chunks::ensure_compatibility(
            &input,
            &const_brick_table,
        )?)
    } else {
        None
    };
    let has_channel_const_tables = channel_const_tables
        .iter()
        .any(|table| table.iter().any(Option::is_some));
    let channel_const_tables = if has_channel_const_tables {
        channel_const_tables
    } else {
        Vec::new()
    };

    Ok(TensorOperator::unbatched(
        op_descriptor!(),
        Default::default(),
        entry_exit_points.metadata,
        (
            inputs,
            entry_exit_points.clone(),
            (const_brick_table, channel_const_tables),
            transfers.into_iter().map(DataParam).collect::<Vec<_>>(),
            DataParam((source_from_ray, displacements)),
            DataParam(ray_box_extent),
            DataParam(config),
            DataParam(dtype),
            DataParam(const_table_dtype),
            DataParam(num_channels),
        ),
        |ctx,
         pos,
         loc,
         (
            inputs,
            entry_exit_points,
            (const_brick_table, channel_const_tables),
            transfers,
            source_from_ray,
            ray_box_extent,
            config,
            dtype,
            const_table_dtype,
            num_channels,
        )| {
            async move {
                let device = ctx.preferred_device(loc);
                let input = &inputs[0];
                let (source_from_ray, displacements) = &**source_from_ray;
                let has_displacement = displacements.iter().any(Option::is_some);
                let placed_scene = !ray_box_extent.iter().all(|value| *value == 0.0);

                let global_progress_state = ctx
                    .submit(ctx.access_state_cache_shared::<RawSharedRaycastingState>(
                        "global_progress_state",
                        1,
                    ))
                    .await;
                let [ref global_progress_state] = &*global_progress_state else {
                    panic!("Invalid size");
                };

                let progress_state = ctx
                    .submit(ctx.access_state_cache::<RawRaycastingState>(pos, "progress_state", 1))
                    .await;
                let mut progress_state = unsafe {
                    progress_state.init(|r| {
                        crate::data::fill_uninit(r, RaycastingState::Empty.into());
                    })
                };
                let [ref mut progress_state] = &mut *progress_state else {
                    panic!("Invalid size");
                };

                let m_out = entry_exit_points.metadata;

                let state_ray = ctx
                    .submit(ctx.access_state_cache_gpu(
                        device,
                        pos,
                        "state_ray",
                        Layout::array::<f32>(m_out.chunk_size.hmul()).unwrap(),
                    ))
                    .await;
                let state_ray = state_ray.init(|v| {
                    device.with_cmd_buffer(|cmd| unsafe {
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            v.buffer,
                            0,
                            vk::WHOLE_SIZE,
                            0,
                        );
                        // Reset state if we lose cache
                        *progress_state = RaycastingState::Empty.into();
                    });
                });

                let state_img = ctx
                    .submit(ctx.access_state_cache_gpu(
                        device,
                        pos,
                        "state_img",
                        Layout::array::<Vector<D4, u8>>(m_out.chunk_size.hmul()).unwrap(),
                    ))
                    .await;
                let state_img = state_img.init(|v| {
                    device.with_cmd_buffer(|cmd| unsafe {
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            v.buffer,
                            0,
                            vk::WHOLE_SIZE,
                            0,
                        );
                        // Reset state if we lose cache
                        *progress_state = RaycastingState::Empty.into();
                    });
                });
                let state_depth = ctx
                    .submit(ctx.access_state_cache_gpu(
                        device,
                        pos,
                        "state_depth",
                        Layout::array::<f32>(m_out.chunk_size.hmul()).unwrap(),
                    ))
                    .await;
                let state_depth = state_depth.init(|v| {
                    device.with_cmd_buffer(|cmd| unsafe {
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            v.buffer,
                            0,
                            vk::WHOLE_SIZE,
                            0x7F80_0000,
                        );
                        // Reset state if we lose cache.
                        *progress_state = RaycastingState::Empty.into();
                    });
                });
                let state_previous = ctx
                    .submit(ctx.access_state_cache_gpu(
                        device,
                        pos,
                        "state_previous_scalar",
                        Layout::array::<f32>(m_out.chunk_size.hmul()).unwrap(),
                    ))
                    .await;
                let state_previous = state_previous.init(|v| {
                    device.with_cmd_buffer(|cmd| unsafe {
                        device.functions().cmd_fill_buffer(
                            cmd.raw(),
                            v.buffer,
                            0,
                            vk::WHOLE_SIZE,
                            0,
                        );
                        *progress_state = RaycastingState::Empty.into();
                    });
                });
                // Per-tile LOD pressure: multiplies the configured coarseness after a feedback
                // round had to be cut short because the requested bricks did not fit the
                // device's feedback budget. Coarser levels need fewer bricks, so a live set that
                // does not fit degrades to a coarser image instead of thrashing or stalling.
                let lod_pressure = ctx
                    .submit(ctx.access_state_cache::<f32>(pos, "lod_pressure", 1))
                    .await;
                let mut lod_pressure = unsafe {
                    lod_pressure.init(|r| {
                        crate::data::fill_uninit(r, 1.0f32);
                    })
                };
                let [ref mut lod_pressure] = &mut *lod_pressure else {
                    panic!("Invalid size");
                };

                // GPU state allocation can reset progress after eviction. Derive the
                // phase only after every state buffer has been restored or initialized.
                let base_lod_coarseness = match progress_state.unpack() {
                    RaycastingState::Empty | RaycastingState::RenderingPreview => {
                        config.lod_coarseness * config.preview_lod_coarseness_modifier
                    }
                    _ => config.lod_coarseness,
                };
                let mut lod_coarseness = base_lod_coarseness * *lod_pressure;

                // Per-tile bound on the samples a ray marches per dispatch, adapted to the
                // measured dispatch time (starts conservatively: a sample costs one pass over
                // the sources the ray reaches, up to ASSUMED_CHANNELS_PER_SAMPLE of them).
                let sampled_channels = (**num_channels).min(ASSUMED_CHANNELS_PER_SAMPLE) as u32;
                let max_dispatch_samples = (MAX_DISPATCH_CHANNEL_SAMPLES / sampled_channels)
                    .max(MIN_DISPATCH_SAMPLES);
                let dispatch_budget = ctx
                    .submit(ctx.access_state_cache::<u32>(pos, "dispatch_samples", 1))
                    .await;
                let mut dispatch_budget = unsafe {
                    dispatch_budget.init(|r| {
                        crate::data::fill_uninit(
                            r,
                            (INITIAL_DISPATCH_CHANNEL_SAMPLES / sampled_channels)
                                .clamp(MIN_DISPATCH_SAMPLES, max_dispatch_samples),
                        );
                    })
                };
                let [ref mut dispatch_budget] = &mut *dispatch_budget else {
                    panic!("Invalid size");
                };

                let mut reset_state = matches!(progress_state.unpack(), RaycastingState::Empty)
                    || (config.quality != RaycastQuality::PreviewOnly
                        && progress_state.unpack() == RaycastingState::PreviewDone);

                let in_preview = progress_state.unpack() < RaycastingState::PreviewDone;

                let out_info = m_out.chunk_info(pos);

                let request_table_size = 2048;
                let use_table_size = 2048;

                let raw_request_table = ctx
                    .submit(ctx.access_state_cache_gpu(
                        device,
                        pos,
                        "request_table",
                        Layout::array::<FeedbackTableElement>(request_table_size).unwrap(),
                    ))
                    .await;
                let mut request_table = RequestTable::new(device, raw_request_table);
                let request_table_addr = request_table.buffer_address();

                let raw_use_table = ctx
                    .submit(ctx.access_state_cache_gpu(
                        device,
                        pos,
                        "use_table",
                        Layout::array::<FeedbackTableElement>(use_table_size).unwrap(),
                    ))
                    .await;
                let mut use_table = UseTable::new(device, raw_use_table);
                let use_table_addr = use_table.buffer_address();

                let pipeline = device.request_state(
                    (
                        **num_channels,
                        request_table_size,
                        use_table_size,
                        DataParam((placed_scene, has_displacement, !channel_const_tables.is_empty())),
                        // Preview-only changes CPU scheduling, not the GPU kernel.
                        DataParam(RaycasterConfig {
                            quality: RaycastQuality::Progressive,
                            ..**config
                        }),
                        dtype,
                        const_table_dtype,
                    ),
                    |device,
                     (
                        num_channels,
                        request_table_size,
                        use_table_size,
                        scene_flags,
                        config,
                        dtype,
                        const_table_dtype,
                    )| {
                        let (placed_scene, has_displacement, channel_tables) = *scene_flags;
                        ComputePipelineBuilder::new({
                            let s = Shader::new(include_str!("raycaster.glsl"))
                                .push_const_block::<PushConstants>()
                                .define("NUM_CHANNELS", num_channels)
                                .define("USE_TABLE_SIZE", use_table_size)
                                .define("REQUEST_TABLE_SIZE", request_table_size)
                                .define(config.compositing_mode.define_name(), 1)
                                .define(config.shading.define_name(), 1)
                                .define("INPUT_DTYPE", dtype.glsl_type())
                                .ext(dtype.glsl_ext());
                            let s = if device.subgroup_feedback() {
                                s.define("COALESCE_FEEDBACK", 1)
                            } else {
                                s
                            };
                            let s = if placed_scene {
                                s.define("PLACED_SCENE", 1)
                            } else {
                                s
                            };
                            // Descriptor order: output, entry/exit, LODs, three ray-state
                            // buffers, one transfer table per channel, previous scalars, then
                            // the optional displacement table.
                            let s = if has_displacement {
                                s.define("DISPLACEMENT_BINDING", 8)
                                    .define("MAX_DISPLACEMENT_LEVELS", MAX_DISPLACEMENT_LEVELS)
                            } else {
                                s
                            };
                            let s = if channel_tables {
                                s.define("CHANNEL_CONST_TABLES", 1)
                            } else {
                                s
                            };
                            if let Some(const_table_dtype) = &**const_table_dtype {
                                s.define("CONST_TABLE_DTYPE", const_table_dtype.glsl_type())
                                    .ext(const_table_dtype.glsl_ext())
                            } else {
                                s
                            }
                            .define(
                                match config.render_mode {
                                    RenderMode::Volume => "RENDER_VOLUME",
                                    RenderMode::Isosurface => "RENDER_ISOSURFACE",
                                },
                                1,
                            )
                        })
                        .local_size(LocalSizeConfig::Auto2D)
                        .build(device)
                    },
                )?;

                let reuse_res = ctx.alloc_try_reuse_gpu(device, pos, out_info.mem_elements());
                let gpu_brick_out = ctx.submit(reuse_res.request).await;
                if reuse_res.new {
                    device.with_cmd_buffer(|cmd| {
                        unsafe {
                            device.functions().cmd_fill_buffer(
                                cmd.raw(),
                                gpu_brick_out.buffer,
                                0,
                                gpu_brick_out.size,
                                0x0,
                            )
                        };
                    });
                }

                let wait_for_others = !global_progress_state.preview_all_done(ctx.current_frame)
                    && progress_state.unpack() >= RaycastingState::PreviewDone;

                // A deadline may stop fine refinement, never the minimum complete preview.
                // Publishing a partial coarse march makes unloaded tissue look absent while
                // independently complete annotations remain visible.
                let should_progress = (in_preview || ctx.past_deadline(false).is_none())
                    && !wait_for_others
                    && !(config.quality == RaycastQuality::PreviewOnly
                        && progress_state.unpack() >= RaycastingState::PreviewDone);

                if reuse_res.new || should_progress {
                    let request_batch_size = ctx
                        .submit(ctx.access_state_cache(pos, "request_batch_size", 1))
                        .await;
                    let mut request_batch_size = unsafe {
                        request_batch_size.init(|r| {
                            crate::data::fill_uninit(r, 1usize);
                        })
                    };
                    let request_batch_size = &mut request_batch_size[0];

                    let dst_info =
                        DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ);

                    let eep = ctx
                        .submit(
                            entry_exit_points
                                .chunks
                                .request_gpu(device.id, pos, dst_info),
                        )
                        .await;

                    let mut tf_data_gpu = Vec::with_capacity(transfers.len());
                    for transfer in transfers {
                        assert_eq!(transfer.table.metadata.dimension_in_chunks()[0].raw, 1);
                        tf_data_gpu.push(
                            ctx.submit(
                                transfer
                                    .table
                                    .chunks
                                    .request_scalar_gpu(device.id, dst_info),
                            )
                            .await,
                        );
                    }

                    let chunk_size = out_info.mem_dimensions.raw();
                    let tf_data = transfers.iter().map(|tf| tf.data()).collect::<Vec<_>>();
                    // One record per channel: the table's device address and its range.
                    let channel_tf = tf_data_gpu
                        .iter()
                        .zip(&tf_data)
                        .map(|(table, data)| ChannelTf {
                            table: buffer_address(device, table.buffer),
                            tf_min: data.min,
                            tf_max: data.max,
                            tf_len: data.len,
                            _padding: 0,
                        })
                        .collect::<Vec<_>>();

                    let mut lods = Vec::new();
                    let mut lod_data = Vec::new();
                    let const_brick_table_levels = const_brick_table
                        .as_ref()
                        .map(|t| t.levels.iter().map(|v| Some(v)).collect::<Vec<_>>())
                        .unwrap_or(input.levels.iter().map(|_| None).collect::<Vec<_>>());
                    for (level, const_brick_table_level) in
                        input.levels.iter().zip(const_brick_table_levels)
                    {
                        let m_in = level.metadata;
                        let emd = level.embedding_data;
                        //let dim_in_bricks = m_in.dimension_in_chunks();

                        let brick_index = device
                            .storage
                            .get_page_table(*ctx, device, level.chunks.descriptor(), dst_info)
                            .await;
                        let const_brick_table_brick_index =
                            if let Some(const_brick_table_level) = const_brick_table_level {
                                let brick_index = device
                                    .storage
                                    .get_page_table(
                                        *ctx,
                                        device,
                                        const_brick_table_level.chunks.descriptor(),
                                        dst_info,
                                    )
                                    .await;
                                Some(brick_index)
                            } else {
                                None
                            };

                        let page_table_root = buffer_address(device, brick_index.buffer);
                        let const_brick_table_page_table_root = const_brick_table_brick_index
                            .as_ref()
                            .map(|i| buffer_address(device, i.buffer))
                            .unwrap_or(BufferAddress::null());
                        let const_brick_table_chunk_dim =
                            if let Some(const_brick_table_level) = const_brick_table_level {
                                const_brick_table_level.metadata.chunk_size.raw().into()
                            } else {
                                Vector::<D3, u32>::fill(0).into()
                            };
                        lod_data.push((brick_index, m_in, const_brick_table_brick_index));

                        lods.push(LOD {
                            page_table_root,
                            dim: m_in.dimensions.raw().into(),
                            chunk_dim: m_in.chunk_size.raw().into(),
                            spacing: emd.spacing.into(),
                            source_from_ray: std::array::from_fn(|index| {
                                source_from_ray[0].at(index / 4 + 1, index % 4)
                            }),
                            const_brick_table_page_table_root,
                            const_brick_table_chunk_dim,
                            const_table_index: (input.levels.len() + lods.len()) as u32,
                            _padding: 0,
                        });
                    }
                    for (channel, additional_input) in inputs.iter().enumerate().skip(1) {
                        for level in &additional_input.levels {
                            let m_in = level.metadata;
                            let emd = level.embedding_data;
                            let brick_index = device
                                .storage
                                .get_page_table(*ctx, device, level.chunks.descriptor(), dst_info)
                                .await;
                            let page_table_root = buffer_address(device, brick_index.buffer);
                            lod_data.push((brick_index, m_in, None));
                            lods.push(LOD {
                                page_table_root,
                                dim: m_in.dimensions.raw().into(),
                                chunk_dim: m_in.chunk_size.raw().into(),
                                spacing: emd.spacing.into(),
                                source_from_ray: std::array::from_fn(|index| {
                                    source_from_ray[channel].at(index / 4 + 1, index % 4)
                                }),
                                const_brick_table_page_table_root: BufferAddress::null(),
                                const_brick_table_chunk_dim: Vector::<D3, u32>::fill(0).into(),
                                const_table_index: 0,
                                _padding: 0,
                            });
                        }
                    }
                    // Per-source constant-brick tables follow the data levels (and the legacy
                    // single-source table, which never coexists with them) in feedback order.
                    let first_channel_table_index = lod_data.len()
                        + const_brick_table
                            .as_ref()
                            .map_or(0, |table| table.levels.len());
                    let mut channel_table_data = Vec::new();
                    for (channel, tables) in channel_const_tables.iter().enumerate() {
                        for (level, table) in tables.iter().enumerate() {
                            let Some(table) = table else {
                                continue;
                            };
                            let page_table = device
                                .storage
                                .get_page_table(*ctx, device, table.chunks.descriptor(), dst_info)
                                .await;
                            let record = &mut lods[channel * input.levels.len() + level];
                            record.const_brick_table_page_table_root =
                                buffer_address(device, page_table.buffer);
                            record.const_brick_table_chunk_dim =
                                table.metadata.chunk_size.raw().into();
                            record.const_table_index =
                                (first_channel_table_index + channel_table_data.len()) as u32;
                            channel_table_data.push((table, page_table));
                        }
                    }

                    let layout = Layout::array::<LOD>(lods.len()).unwrap();
                    let flags = ash::vk::BufferUsageFlags::STORAGE_BUFFER
                        | ash::vk::BufferUsageFlags::TRANSFER_DST;

                    let location = crate::storage::gpu::MemoryLocation::GpuOnly;
                    let lod_data_gpu = TempRessource::new(
                        device,
                        ctx.submit(
                            device
                                .storage
                                .request_allocate_raw(device, layout, flags, location),
                        )
                        .await,
                    );

                    let in_bytes: &[u8] = bytemuck::cast_slice(lods.as_slice());
                    let in_ptr = in_bytes.as_ptr().cast();
                    unsafe {
                        crate::vulkan::memory::copy_to_gpu(
                            *ctx,
                            device,
                            in_ptr,
                            layout,
                            lod_data_gpu.buffer,
                        )
                        .await
                    };
                    let channel_tf_gpu = {
                        let layout = Layout::array::<ChannelTf>(channel_tf.len()).unwrap();
                        let buffer = TempRessource::new(
                            device,
                            ctx.submit(
                                device
                                    .storage
                                    .request_allocate_raw(device, layout, flags, location),
                            )
                            .await,
                        );
                        let bytes: &[u8] = bytemuck::cast_slice(channel_tf.as_slice());
                        unsafe {
                            crate::vulkan::memory::copy_to_gpu(
                                *ctx,
                                device,
                                bytes.as_ptr().cast(),
                                layout,
                                buffer.buffer,
                            )
                            .await
                        };
                        buffer
                    };
                    let displacement_gpu = if has_displacement {
                        let words = RayDisplacement::encode(displacements, **num_channels);
                        let layout = Layout::array::<f32>(words.len()).unwrap();
                        let buffer = TempRessource::new(
                            device,
                            ctx.submit(
                                device
                                    .storage
                                    .request_allocate_raw(device, layout, flags, location),
                            )
                            .await,
                        );
                        let bytes: &[u8] = bytemuck::cast_slice(words.as_slice());
                        unsafe {
                            crate::vulkan::memory::copy_to_gpu(
                                *ctx,
                                device,
                                bytes.as_ptr().cast(),
                                layout,
                                buffer.buffer,
                            )
                            .await
                        };
                        Some(buffer)
                    } else {
                        None
                    };
                    let global_size = [1, chunk_size.y(), chunk_size.x()].into();

                    let profile_queries = if crate::raycast_profile::enabled() {
                        Some(
                            device
                                .request_state((ctx.current_op().inner(), pos.0), |device, _| {
                                    crate::raycast_profile::create_queries(device, ())
                                })?,
                        )
                    } else {
                        None
                    };
                    let dispatch_samples = std::cell::Cell::new(*dispatch_budget);
                    let dispatch = |speculative: bool, reset_state: bool, lod_coarseness: f32| {
                        device.with_cmd_buffer(|cmd| {
                            let mut descriptors: Vec<&dyn AsDescriptors> = vec![
                                &gpu_brick_out,
                                &eep,
                                &*lod_data_gpu,
                                &state_ray,
                                &state_img,
                                &state_depth,
                            ];
                            descriptors.push(&*channel_tf_gpu);
                            descriptors.push(&state_previous);
                            if let Some(buffer) = displacement_gpu.as_ref() {
                                descriptors.push(&**buffer);
                            }
                            let descriptor_config = DescriptorConfig::from_vec(descriptors);

                            let consts = PushConstants {
                                request_table: request_table_addr,
                                use_table: use_table_addr,
                                out_mem_dim: chunk_size.into(),
                                oversampling_factor: config.oversampling_factor,
                                lod_coarseness,
                                reset_state: reset_state as u32,
                                isosurface_value: config.isosurface_value,
                                isosurface_opacity: config.isosurface_opacity,
                                num_levels: input.levels.len() as u32,
                                ray_box_extent: **ray_box_extent,
                                speculative: speculative as u32,
                                max_samples: dispatch_samples.get(),
                                max_samples_padding: 0,
                            };

                            unsafe {
                                let raw_cmd = cmd.raw();
                                let mut pipeline = pipeline.bind(cmd);

                                pipeline.push_constant(consts);
                                pipeline.write_descriptor_set(0, descriptor_config);
                                if let Some(queries) = &profile_queries {
                                    queries.begin(device, raw_cmd);
                                }
                                pipeline.dispatch3d(global_size);
                                if let Some(queries) = &profile_queries {
                                    queries.end(device, raw_cmd);
                                }
                            }
                        });
                    };

                    // If output storage was evicted independently of the ray-state buffers,
                    // one dispatch must reconstruct it even when feedback is already empty.
                    let mut output_needs_restore = reuse_res.new;
                    // Actual rendering
                    let timed_out = 'outer: loop {
                        // Make requests visible
                        ctx.submit(device.barrier(
                            SrcBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_WRITE | Access::SHADER_READ,
                            ),
                            DstBarrierInfo::from_semantics(
                                Stage::TRANSFER | Stage::COMPUTE_SHADER,
                                Access::TRANSFER_READ | Access::SHADER_WRITE,
                            ),
                        ))
                        .await;

                        let mut targets = Vec::with_capacity(
                            lod_data.len() * 2 + channel_table_data.len(),
                        );
                        targets.extend(
                            input
                                .levels
                                .iter()
                                .map(|t| &t.inner)
                                .chain(
                                    inputs
                                        .iter()
                                        .skip(1)
                                        .flat_map(|input| input.levels.iter().map(|t| &t.inner)),
                                )
                                .zip(lod_data.iter().map(|d| &d.0))
                                .map(|(tensor, pt)| PageTableTarget::tensor(tensor, pt)),
                        );
                        if let Some(const_brick_table) = const_brick_table {
                            targets.extend(
                                const_brick_table
                                    .levels
                                    .iter()
                                    .map(|t| &t.inner)
                                    .zip(
                                        lod_data[..input.levels.len()]
                                            .iter()
                                            .map(|d| d.2.as_ref().unwrap()),
                                    )
                                    .map(|(tensor, pt)| PageTableTarget::tensor(tensor, pt)),
                            );
                        }
                        targets.extend(
                            channel_table_data
                                .iter()
                                .map(|(tensor, pt)| PageTableTarget::tensor(*tensor, pt)),
                        );

                        let ((request_result, budget_limited), ()) = futures::join!(
                            request_table.download_and_insert_targets(
                                *ctx,
                                device,
                                targets,
                                request_batch_size,
                                if in_preview {
                                    ChunkRequestBudget::CompletePreview
                                } else {
                                    ChunkRequestBudget::Refinement
                                },
                                reset_state,
                                Some(input.levels.len()),
                            ),
                            use_table.download_and_note_use(*ctx, device)
                        );
                        // Keep each dispatch short on any device: the download above waited for
                        // the preceding dispatch, so steer the per-ray sample bound by its time.
                        let waited = request_table.last_download_wait();
                        if waited > DISPATCH_REPORT {
                            eprintln!(
                                "Palace raycast: waited {:.2} s for the device ({} sources, {} samples per ray per dispatch)",
                                waited.as_secs_f64(),
                                **num_channels,
                                dispatch_samples.get()
                            );
                        }
                        let samples = dispatch_samples.get();
                        // Proportional step toward DISPATCH_TARGET, at most 4x down / 2x up.
                        let factor = (DISPATCH_TARGET.as_secs_f64()
                            / waited.as_secs_f64().max(1e-4))
                        .clamp(0.25, 2.0);
                        let samples = ((samples as f64 * factor) as u32)
                            .clamp(MIN_DISPATCH_SAMPLES, max_dispatch_samples);
                        dispatch_samples.set(samples);
                        *dispatch_budget = samples;
                        if budget_limited && *lod_pressure < MAX_LOD_PRESSURE {
                            *lod_pressure = (*lod_pressure * 2.0).min(MAX_LOD_PRESSURE);
                            lod_coarseness = base_lod_coarseness * *lod_pressure;
                        }

                        if let Some(queries) = &profile_queries {
                            queries.collect(device);
                        }
                        // Make writes to the request table visible (including initialization)
                        ctx.submit(device.barrier(
                            SrcBarrierInfo::from_semantics(
                                Stage::TRANSFER | Stage::COMPUTE_SHADER,
                                Access::TRANSFER_WRITE | Access::SHADER_WRITE,
                            ),
                            DstBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_READ | Access::SHADER_WRITE,
                            ),
                        ))
                        .await;

                        // Empty feedback confirms the preceding dispatch completed this tile.
                        // Keep that output instead of dispatching every finished ray once again.
                        if request_result == RequestTableResult::Done && !output_needs_restore {
                            break 'outer false;
                        }

                        // Now first try a render pass to collect bricks to load (or just to finish the
                        // rendering
                        dispatch(false, reset_state, lod_coarseness);
                        reset_state = false;

                        output_needs_restore = false;
                        match request_result {
                            RequestTableResult::Done => break 'outer false,
                            RequestTableResult::Timeout => break 'outer true,
                            RequestTableResult::Continue => {}
                        }
                    };

                    // Only an unfinished preview needs this: it is what a timed-out frame
                    // publishes. Refinement output is presented once it has converged.
                    if timed_out && in_preview {
                        // Publishing the paused march would show every ray that waits for a
                        // brick as ending there (unloaded tissue looks absent). Complete each
                        // unfinished ray once more from its saved state, using only resident data
                        // (the finest resident level, coarser where the wanted brick is missing),
                        // into the output colour only. The persistent ray state is untouched, so
                        // the next pass continues the exact march.
                        ctx.submit(device.barrier(
                            SrcBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_WRITE | Access::SHADER_READ,
                            ),
                            DstBarrierInfo::from_semantics(
                                Stage::COMPUTE_SHADER,
                                Access::SHADER_READ | Access::SHADER_WRITE,
                            ),
                        ))
                        .await;
                        // A best-effort picture: coarser levels are likelier to be resident and
                        // need far fewer samples, which keeps this one dispatch short.
                        dispatch(true, false, lod_coarseness * SPECULATIVE_LOD_FACTOR);
                    }

                    let new_state = if config.quality == RaycastQuality::PreviewOnly {
                        // A preview that ran out of time is not complete; continue it when the
                        // same view is requested again instead of freezing the partial image.
                        if timed_out
                            && matches!(
                                progress_state.unpack(),
                                RaycastingState::Empty | RaycastingState::RenderingPreview
                            )
                        {
                            RaycastingState::RenderingPreview
                        } else {
                            RaycastingState::PreviewDone
                        }
                    } else {
                        match progress_state.unpack() {
                            RaycastingState::Empty | RaycastingState::RenderingPreview => {
                                if timed_out {
                                    RaycastingState::RenderingPreview
                                } else {
                                    RaycastingState::PreviewDone
                                }
                            }
                            RaycastingState::PreviewDone | RaycastingState::RenderingFull => {
                                if timed_out {
                                    RaycastingState::RenderingFull
                                } else {
                                    RaycastingState::Done
                                }
                            }
                            RaycastingState::Done => RaycastingState::Done,
                        }
                    };
                    //println!("{:?} -> {:?}", progress_state.unpack(), new_state);
                    *progress_state = new_state.into();

                    //println!(
                    //    "Request table size ================ {:?}",
                    //    &*request_batch_size
                    //);
                }

                if progress_state.unpack() < RaycastingState::PreviewDone {
                    global_progress_state.mark_preview_not_done();
                }

                let src_info =
                    SrcBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_WRITE);

                if matches!(progress_state.unpack(), RaycastingState::Done) {
                    unsafe { gpu_brick_out.initialized(*ctx, src_info) };
                } else {
                    unsafe {
                        gpu_brick_out.initialized_version(*ctx, src_info, DataVersionType::Preview)
                    };
                }

                Ok(())
            }
            .into()
        },
    ))
}

#[cfg(test)]
mod shader_tests {
    use super::*;

    #[test]
    fn isosurface_variant_compiles_to_spirv_without_a_device() {
        #[repr(C)]
        #[derive(Copy, Clone, Pod, Zeroable, GlslStruct)]
        struct TestPushConstants {
            request_table: BufferAddress,
            use_table: BufferAddress,
            out_mem_dim: Vector<D2, u32>,
            lod_coarseness: f32,
            oversampling_factor: f32,
            reset_state: u32,
            isosurface_value: f32,
            isosurface_opacity: f32,
            num_levels: u32,
            ray_box_extent: Vector<D3, f32>,
            speculative: u32,
            max_samples: u32,
            max_samples_padding: u32,
        }

        Shader::new(include_str!("raycaster.glsl"))
            .push_const_block::<TestPushConstants>()
            .define("NUM_CHANNELS", 1)
            .define("USE_TABLE_SIZE", 2048)
            .define("REQUEST_TABLE_SIZE", 2048)
            .define("COMPOSITING_DVR", 1)
            .define("SHADING_PHONG", 1)
            .define("RENDER_ISOSURFACE", 1)
            .define("INPUT_DTYPE", "float")
            .build(shaderc::ShaderKind::Compute)
            .expect("native isosurface shader must compile");
    }

    fn level(counts: [u32; 3]) -> RayDisplacementLevel {
        let n = counts.iter().map(|n| *n as usize).product::<usize>();
        RayDisplacementLevel {
            axes: vec![0, 1, 2],
            origin: vec![0.0; 3],
            spacing: vec![10.0; 3],
            counts,
            coefficients: std::sync::Arc::from(vec![0.5f32; 3 * n]),
        }
    }

    fn displacement(levels: Vec<RayDisplacementLevel>) -> RayDisplacement {
        RayDisplacement { physical_offset_xyz: [0.0; 3], unit_scale: 1.0, levels }
    }

    #[test]
    fn up_to_max_levels_are_valid() {
        assert!(displacement((0..MAX_DISPLACEMENT_LEVELS).map(|_| level([4, 4, 4])).collect()).valid());
        assert!(!displacement((0..=MAX_DISPLACEMENT_LEVELS).map(|_| level([4, 4, 4])).collect()).valid());
    }

    #[test]
    fn buffer_offsets_are_exact_past_float_integer_precision() {
        // Two channels; the second's table and coefficients start past 2^24 words, where float
        // values only hold even integers.
        let big = displacement(vec![level([256, 256, 86])]);
        let small = displacement(vec![level([4, 4, 4]), level([5, 5, 5])]);
        let words = RayDisplacement::encode(&[Some(big.clone()), Some(small)], 2);
        let table = words[16 + 5].to_bits() as usize;
        assert!(table > 1 << 24, "{table}");
        assert_eq!(table, 2 * 16 + 16 + big.coefficient_count());
        assert_eq!(words[16].round() as usize, 2, "level count stays a float");
        let first = words[table + 13].to_bits() as usize;
        let second = words[table + 16 + 13].to_bits() as usize;
        assert_eq!(first, table + 32);
        assert_eq!(second, first + 3 * 64);
        assert!(words[first..second].iter().all(|v| *v == 0.5));
    }

    #[test]
    fn single_source_const_table_variant_compiles_to_spirv_without_a_device() {
        #[repr(C)]
        #[derive(Copy, Clone, Pod, Zeroable, GlslStruct)]
        struct TestPushConstants {
            request_table: BufferAddress,
            use_table: BufferAddress,
            out_mem_dim: Vector<D2, u32>,
            lod_coarseness: f32,
            oversampling_factor: f32,
            reset_state: u32,
            isosurface_value: f32,
            isosurface_opacity: f32,
            num_levels: u32,
            ray_box_extent: Vector<D3, f32>,
            speculative: u32,
            max_samples: u32,
            max_samples_padding: u32,
        }

        for placed in [false, true] {
            let shader = Shader::new(include_str!("raycaster.glsl"))
                .push_const_block::<TestPushConstants>()
                .define("NUM_CHANNELS", 1)
                .define("USE_TABLE_SIZE", 2048)
                .define("REQUEST_TABLE_SIZE", 2048)
                .define("COMPOSITING_DVR", 1)
                .define("SHADING_NONE", 1)
                .define("RENDER_VOLUME", 1)
                .define("INPUT_DTYPE", "float")
                .define("CONST_TABLE_DTYPE", "float");
            let shader = if placed {
                shader.define("PLACED_SCENE", 1)
            } else {
                shader
            };
            shader
                .build(shaderc::ShaderKind::Compute)
                .expect("single-source const-table shader must compile");
        }
    }

    #[test]
    fn multi_channel_volume_variants_compile_to_spirv_without_a_device() {
        #[repr(C)]
        #[derive(Copy, Clone, Pod, Zeroable, GlslStruct)]
        struct TestPushConstants {
            request_table: BufferAddress,
            use_table: BufferAddress,
            out_mem_dim: Vector<D2, u32>,
            lod_coarseness: f32,
            oversampling_factor: f32,
            reset_state: u32,
            isosurface_value: f32,
            isosurface_opacity: f32,
            num_levels: u32,
            ray_box_extent: Vector<D3, f32>,
            speculative: u32,
            max_samples: u32,
            max_samples_padding: u32,
        }

        let u16_dtype = DType::scalar(crate::dtypes::ScalarType::U16);
        for channels in [2, 3, 4, 8, 16, 32, 64, 100, MAX_RAYCAST_CHANNELS] {
            for (placed, coalesced) in [(false, false), (true, false), (false, true), (true, true)]
            {
                for (tables, displaced) in [(false, false), (true, false), (true, true)] {
                    let shader = Shader::new(include_str!("raycaster.glsl"))
                        .push_const_block::<TestPushConstants>()
                        .define("NUM_CHANNELS", channels)
                        .define("USE_TABLE_SIZE", 2048)
                        .define("REQUEST_TABLE_SIZE", 2048)
                        .define("COMPOSITING_DVR", 1)
                        .define("SHADING_NONE", 1)
                        .define("RENDER_VOLUME", 1)
                        .define("INPUT_DTYPE", u16_dtype.glsl_type())
                        .ext(u16_dtype.glsl_ext());
                    let shader = if placed {
                        shader.define("PLACED_SCENE", 1)
                    } else {
                        shader
                    };
                    let shader = if coalesced {
                        shader.define("COALESCE_FEEDBACK", 1)
                    } else {
                        shader
                    };
                    let shader = if tables {
                        shader.define("CHANNEL_CONST_TABLES", 1)
                    } else {
                        shader
                    };
                    let shader = if displaced {
                        shader
                            .define("DISPLACEMENT_BINDING", 8)
                            .define("MAX_DISPLACEMENT_LEVELS", MAX_DISPLACEMENT_LEVELS)
                    } else {
                        shader
                    };
                    shader
                        .build(shaderc::ShaderKind::Compute)
                        .unwrap_or_else(|error| {
                            panic!(
                                "native {channels}-channel placed={placed} coalesced={coalesced} tables={tables} displaced={displaced} volume shader must compile: {error}"
                            )
                        });
                }
            }
        }
    }
}
