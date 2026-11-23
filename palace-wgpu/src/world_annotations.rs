//! Scalable camera-independent annotations over a GPU-resident paired scene output.
//! Nearest surface and vector fragments are alpha-composited in physical depth order. Tile overflow is explicit;
//! no primitives are silently omitted and no all-primitives-per-pixel fallback runs.
use super::*;
use palace_core::gpu::world_annotation::{
    WorldAnnotationCamera, WorldAnnotationPacket, WorldAnnotationStats,
};
use palace_core::gpu::world_mesh::IndexedWorldMeshPacket;
use std::sync::MutexGuard;
const TILE_EDGE: u32 = 16;
const MAX_TILE_LINKS: u32 = 16_000_000;
// Bounded compute-work admission, not a buffer allocation. Real40um tissue meshes
// need more than128M bbox/pixel tests in valid close-up views. Preserve rejection
// above512M and explicit completion counters; no geometry is silently dropped.
const MAX_TILE_PIXEL_WORK: u32 = 512_000_000;
const SOURCE_CACHE_BYTES: usize = 64 * 1024 * 1024;
const MESH_CACHE_BYTES: usize = 1024 * 1024 * 1024;
const SHADER: &str = include_str!("world_annotations.wgsl");
struct Geometry {
    id: u64,
    words: Arc<[u32]>,
    buffer: Arc<wgpu::Buffer>,
}
struct MeshGeometry {
    id: u64,
    vertices: Arc<[u32]>,
    faces: Arc<[u32]>,
    buffer: Arc<wgpu::Buffer>,
}
#[derive(Default)]
struct State {
    sources: VecDeque<Geometry>,
    meshes: VecDeque<MeshGeometry>,
    bytes: usize,
    mesh_bytes: usize,
    scratch: SceneBufferCache,
}
/// Persistent shared pipelines and revision-bound immutable geometry. The state guard
/// remains held through submission/readback, so reused scratch cannot race another frame.
pub struct WorldAnnotationRenderer {
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 5],
    dispatch_layout: wgpu::BindGroupLayout,
    dispatch_pipeline: wgpu::ComputePipeline,
    state: Mutex<State>,
}
pub struct WorldAnnotationPass<'a> {
    _state: MutexGuard<'a, State>,
    pub status_buffer: Arc<wgpu::Buffer>,
    pub geometry_uploaded: bool,
    pub expected_primitives: u32,
}
impl WorldAnnotationPass<'_> {
    pub fn check(&self, status: &[u32]) -> Result<WorldAnnotationStats, String> {
        let stats=WorldAnnotationStats::checked(status, self.expected_primitives, self.geometry_uploaded)?;
        if stats.tile_pixel_work >= 128_000_000 {
            eprintln!("world annotation high_work tile_pixel_work={} limit={} links={} visible={} processed={} uploaded={}",stats.tile_pixel_work,MAX_TILE_PIXEL_WORK,stats.tile_links,stats.visible,stats.processed,stats.geometry_uploaded);
        }
        Ok(stats)
    }
}
impl WorldAnnotationRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world annotation tile layout"),
            entries: &[
                layout_entry(0, true),
                layout_entry(1, false),
                layout_entry(2, false),
                layout_entry(3, false),
                layout_entry(4, false),
                layout_entry(5, false),
                uniform_layout_entry(6),
                layout_entry(7, false),
                layout_entry(8, true),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("world annotation projection and tile raster"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world annotation pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = [
            "clear",
            "project_bin",
            "nearest",
            "choose_nearest_id",
            "resolve",
        ]
        .map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let dispatch_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("world annotation indirect layout"),
            entries: &[layout_entry(0, true), layout_entry(1, false)],
        });
        let dispatch_module=device.create_shader_module(wgpu::ShaderModuleDescriptor{label:Some("world annotation indirect dispatch"),source:wgpu::ShaderSource::Wgsl(r#"
            @group(0) @binding(0) var<storage,read> status:array<u32>;
            @group(0) @binding(1) var<storage,read_write> args:array<u32>;
            @compute @workgroup_size(1) fn prepare(){args[0]=256u;args[1]=max(1u,(status[0]+255u)/256u);args[2]=1u;}
        "#.into())});
        let dispatch_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("world annotation indirect pipeline layout"),
                bind_group_layouts: &[Some(&dispatch_layout)],
                immediate_size: 0,
            });
        let dispatch_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("world annotation prepare indirect"),
            layout: Some(&dispatch_pipeline_layout),
            module: &dispatch_module,
            entry_point: Some("prepare"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            layout,
            pipelines,
            dispatch_layout,
            dispatch_pipeline,
            state: Mutex::new(State::default()),
        }
    }
    /// Append all annotation passes before the scene output's single final readback.
    /// `frame` uses the scene DVR layout: W*H packed RGBA, W*H first-opacity bits,
    /// then optional diagnostic words. Only colour words are modified.
    pub fn encode_scene<'a>(
        &'a self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Buffer,
        width: u32,
        height: u32,
        packet: &WorldAnnotationPacket,
        camera: WorldAnnotationCamera,
        skip_integrated_surfaces: bool,
    ) -> Result<WorldAnnotationPass<'a>, String> {
        self.encode_scene_with_mesh(
            device,
            queue,
            encoder,
            frame,
            width,
            height,
            packet,
            camera,
            skip_integrated_surfaces,
            None,
        )
    }

    pub fn encode_scene_with_mesh<'a>(
        &'a self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Buffer,
        width: u32,
        height: u32,
        packet: &WorldAnnotationPacket,
        camera: WorldAnnotationCamera,
        skip_integrated_surfaces: bool,
        mesh: Option<&IndexedWorldMeshPacket>,
    ) -> Result<WorldAnnotationPass<'a>, String> {
        self.encode_with_mesh_limits(
            device,
            queue,
            encoder,
            frame,
            width,
            height,
            packet,
            camera,
            skip_integrated_surfaces,
            mesh,
            MAX_TILE_LINKS,
            MAX_TILE_PIXEL_WORK,
        )
    }

    fn encode_with_limits<'a>(
        &'a self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Buffer,
        width: u32,
        height: u32,
        packet: &WorldAnnotationPacket,
        camera: WorldAnnotationCamera,
        skip: bool,
        max_links: u32,
        max_work: u32,
    ) -> Result<WorldAnnotationPass<'a>, String> {
        self.encode_with_mesh_limits(
            device, queue, encoder, frame, width, height, packet, camera, skip, None, max_links,
            max_work,
        )
    }

    fn encode_with_mesh_limits<'a>(
        &'a self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Buffer,
        width: u32,
        height: u32,
        packet: &WorldAnnotationPacket,
        camera: WorldAnnotationCamera,
        skip: bool,
        mesh: Option<&IndexedWorldMeshPacket>,
        max_links: u32,
        max_work: u32,
    ) -> Result<WorldAnnotationPass<'a>, String> {
        camera.validate()?;
        let max_work = max_work.min(MAX_TILE_PIXEL_WORK);
        let pixels = u64::from(width) * u64::from(height);
        if width == 0
            || height == 0
            || frame.size() < pixels * 8
            || !frame.usage().contains(wgpu::BufferUsages::STORAGE)
        {
            return Err("world annotation frame does not contain paired GPU colour/depth".into());
        }
        let annotation_count = packet.primitive_count();
        let mesh_count = mesh.map_or(0, IndexedWorldMeshPacket::face_count);
        let count = annotation_count
            .checked_add(mesh_count)
            .ok_or("world geometry primitive count overflows")?;
        let tiles_x = width.div_ceil(TILE_EDGE);
        let tiles_y = height.div_ceil(TILE_EDGE);
        let links_capacity = count
            .saturating_mul(8)
            .saturating_add(1024)
            .min(max_links)
            .max(1);
        let binding_limit = u64::from(device.limits().max_storage_buffer_binding_size);
        for bytes in [
            packet.words().len().max(1) as u64 * 4,
            u64::from(count.max(1)) * 64,
            pixels * 4,
            u64::from(links_capacity) * 8,
            frame.size(),
        ] {
            if bytes.next_power_of_two() > binding_limit {
                return Err("world annotation buffers exceed adapter storage binding limit".into());
            }
        }
        let mut state = self
            .state
            .lock()
            .map_err(|_| "world annotation cache lock poisoned")?;
        let hit = state
            .sources
            .iter()
            .position(|g| g.id == packet.cache_id() && Arc::ptr_eq(&g.words, packet.words()));
        let (records, uploaded) = if let Some(index) = hit {
            let entry = state.sources.remove(index).unwrap();
            let buffer = entry.buffer.clone();
            state.sources.push_back(entry);
            (buffer, false)
        } else {
            let buffer = Arc::new(
                WgpuOperatorRecorder::new(device, queue).word_storage_buffer(
                    "immutable world annotation geometry",
                    packet.words(),
                    false,
                )?,
            );
            let bytes = packet.words().len() * 4;
            if bytes <= SOURCE_CACHE_BYTES {
                while state.sources.len() >= 32
                    || state.bytes.saturating_add(bytes) > SOURCE_CACHE_BYTES
                {
                    let Some(old) = state.sources.pop_front() else {
                        break;
                    };
                    state.bytes = state.bytes.saturating_sub(old.words.len() * 4);
                }
                state.bytes += bytes;
                state.sources.push_back(Geometry {
                    id: packet.cache_id(),
                    words: packet.words().clone(),
                    buffer: buffer.clone(),
                });
            }
            (buffer, true)
        };
        let dummy = || {
            Arc::new(
                WgpuOperatorRecorder::new(device, queue)
                    .word_storage_buffer("empty indexed mesh", &[0], false)
                    .expect("one-word storage buffer is valid"),
            )
        };
        let (mesh_buffer, mesh_uploaded) = if let Some(mesh) = mesh {
            // Geometry revision is a content-derived immutable identity, so equivalent session
            // snapshots must share one GPU upload even when their Arc allocations differ. The
            // lengths additionally guard against malformed reuse across incompatible layouts.
            let hit = state.meshes.iter().position(|geometry| {
                geometry.id == mesh.geometry_revision()
                    && geometry.vertices.len() == mesh.vertices().len()
                    && geometry.faces.len() == mesh.faces().len()
            });
            if let Some(index) = hit {
                let entry = state.meshes.remove(index).unwrap();
                let result = (entry.buffer.clone(), false);
                state.meshes.push_back(entry);
                result
            } else {
                let mut packed = Vec::with_capacity(
                    mesh.vertices().len() + mesh.faces().len() + mesh.styles().len(),
                );
                packed.extend_from_slice(mesh.vertices());
                packed.extend_from_slice(mesh.faces());
                packed.extend_from_slice(mesh.styles());
                let buffer = Arc::new(
                    WgpuOperatorRecorder::new(device, queue).word_storage_buffer(
                        "immutable indexed mesh geometry and mutable styles",
                        &packed,
                        false,
                    )?,
                );
                let bytes = mesh.geometry_bytes();
                if bytes <= MESH_CACHE_BYTES {
                    while state.meshes.len() >= 16
                        || state.mesh_bytes.saturating_add(bytes) > MESH_CACHE_BYTES
                    {
                        let Some(old) = state.meshes.pop_front() else {
                            break;
                        };
                        state.mesh_bytes = state
                            .mesh_bytes
                            .saturating_sub((old.vertices.len() + old.faces.len()) * 4);
                    }
                    state.mesh_bytes += bytes;
                    state.meshes.push_back(MeshGeometry {
                        id: mesh.geometry_revision(),
                        vertices: mesh.vertices().clone(),
                        faces: mesh.faces().clone(),
                        buffer: buffer.clone(),
                    });
                }
                (buffer, true)
            }
        } else {
            (dummy(), false)
        };
        let storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let projected = state.scratch.buffer_for(
            device,
            "world-projected",
            "projected world annotation records",
            u64::from(count.max(1)) * 64,
            storage,
        );
        let depth_keys = state.scratch.buffer_for(
            device,
            "world-depth-keys",
            "world annotation surface/vector depths",
            pixels * 8,
            storage,
        );
        let winners = state.scratch.buffer_for(
            device,
            "world-winners",
            "world annotation surface/vector winners",
            pixels * 8,
            storage,
        );
        let indirect = state.scratch.buffer_for(
            device,
            "world-indirect",
            "world annotation raster dispatch",
            12,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        );
        let links = state.scratch.buffer_for(
            device,
            "world-links",
            "world annotation tile links",
            u64::from(links_capacity) * 8,
            storage,
        );
        let counters = state.scratch.buffer_for(
            device,
            "world-counters",
            "world annotation completion counters",
            20,
            storage,
        );
        if let Some(mesh) = mesh {
            let style_offset = (mesh.vertices().len() + mesh.faces().len()) as u64 * 4;
            queue.write_buffer(&mesh_buffer, style_offset, words_to_bytes(mesh.styles()));
        }
        let uniform = state.scratch.buffer_for(
            device,
            "world-uniform",
            "world annotation camera",
            176,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let mut params = vec![
            width,
            height,
            count,
            TILE_EDGE,
            tiles_x,
            tiles_y,
            links_capacity,
            u32::from(skip),
        ];
        for (xyz, w) in [
            (camera.origin_zyx, camera.focal_scale),
            (camera.forward_zyx, 0.),
            (camera.right_zyx, 0.),
            (camera.up_zyx, 0.),
        ] {
            params.extend(xyz.map(f32::to_bits));
            params.push(w.to_bits());
        }
        for axis in camera.radius_axes_zyx {
            params.extend(axis.map(f32::to_bits));
            params.push(0);
        }
        let projection_groups_x = count.max(1).div_ceil(64).min(256);
        params.extend([max_work, annotation_count, mesh_count, projection_groups_x * 64]);
        params.extend([
            mesh.map_or(0, |packet| packet.vertices().len() as u32),
            mesh.map_or(0, |packet| {
                (packet.vertices().len() + packet.faces().len()) as u32
            }),
            0,
            0,
        ]);
        debug_assert_eq!(params.len(), 44);
        queue.write_buffer(&uniform, 0, words_to_bytes(&params));
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world annotation tile resources"),
            layout: &self.layout,
            entries: &[
                buffer_entry(0, &records),
                buffer_entry(1, &projected),
                buffer_entry(2, &depth_keys),
                buffer_entry(3, &links),
                buffer_entry(4, &counters),
                buffer_entry(5, frame),
                buffer_entry(6, &uniform),
                buffer_entry(7, &winners),
                buffer_entry(8, &mesh_buffer),
            ],
        });
        for (index, dispatch) in [
            [width.div_ceil(8), height.div_ceil(8), 1],
            [projection_groups_x, count.max(1).div_ceil(projection_groups_x * 64), 1],
        ]
        .into_iter()
        .enumerate()
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipelines[index]);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(dispatch[0], dispatch[1], dispatch[2]);
        }
        let dispatch_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("world annotation indirect resources"),
            layout: &self.dispatch_layout,
            entries: &[buffer_entry(0, &counters), buffer_entry(1, &indirect)],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.dispatch_pipeline);
            pass.set_bind_group(0, &dispatch_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        for index in [2, 3] {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipelines[index]);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups_indirect(&indirect, 0);
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipelines[4]);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        Ok(WorldAnnotationPass {
            _state: state,
            status_buffer: counters,
            geometry_uploaded: uploaded || mesh_uploaded,
            expected_primitives: count,
        })
    }
    /// Reference/hidden-volume bridge. Production scene rendering should call encode_scene
    /// on its existing GPU attachments instead of uploading a completed CPU frame.
    pub fn composite_reference_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PortableFrameAttachments,
        packet: &WorldAnnotationPacket,
        camera: WorldAnnotationCamera,
    ) -> Result<(PortableFrameAttachments, WorldAnnotationStats), String> {
        self.composite_reference_with_surface_mode(device, queue, frame, packet, camera, false)
    }
    pub fn composite_reference_with_surface_mode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PortableFrameAttachments,
        packet: &WorldAnnotationPacket,
        camera: WorldAnnotationCamera,
        skip_integrated_surfaces: bool,
    ) -> Result<(PortableFrameAttachments, WorldAnnotationStats), String> {
        self.composite_reference_with_limits(
            device,
            queue,
            frame,
            packet,
            camera,
            skip_integrated_surfaces,
            MAX_TILE_LINKS,
            MAX_TILE_PIXEL_WORK,
        )
    }
    pub fn composite_reference_with_mesh(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PortableFrameAttachments,
        packet: &WorldAnnotationPacket,
        mesh: &IndexedWorldMeshPacket,
        camera: WorldAnnotationCamera,
    ) -> Result<(PortableFrameAttachments, WorldAnnotationStats), String> {
        self.composite_reference_with_mesh_surface_mode(
            device, queue, frame, packet, mesh, camera, false,
        )
    }
    fn composite_reference_with_mesh_surface_mode(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PortableFrameAttachments,
        packet: &WorldAnnotationPacket,
        mesh: &IndexedWorldMeshPacket,
        camera: WorldAnnotationCamera,
        skip_integrated_surfaces: bool,
    ) -> Result<(PortableFrameAttachments, WorldAnnotationStats), String> {
        let recorder = WgpuOperatorRecorder::new(device, queue);
        let mut words: Vec<_> = frame
            .rgba
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        words.extend(
            frame
                .first_opacity_distance
                .iter()
                .map(|value| value.to_bits()),
        );
        let output = recorder.word_storage_buffer("indexed mesh reference frame", &words, true)?;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("indexed mesh reference readback"),
            size: ((words.len() + 5) * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let pass = self.encode_with_mesh_limits(
            device,
            queue,
            &mut encoder,
            &output,
            frame.width,
            frame.height,
            packet,
            camera,
            skip_integrated_surfaces,
            Some(mesh),
            MAX_TILE_LINKS,
            MAX_TILE_PIXEL_WORK,
        )?;
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (words.len() * 4) as u64);
        encoder.copy_buffer_to_buffer(
            &pass.status_buffer,
            0,
            &readback,
            (words.len() * 4) as u64,
            20,
        );
        queue.submit([encoder.finish()]);
        let values = recorder.read_words(&readback, words.len() + 5)?;
        let stats = pass.check(&values[words.len()..])?;
        let rendered =
            scene_frame_from_output(frame.width, frame.height, &values[..words.len()])?.0;
        Ok((rendered, stats))
    }
    fn composite_reference_with_limits(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PortableFrameAttachments,
        packet: &WorldAnnotationPacket,
        camera: WorldAnnotationCamera,
        skip_integrated_surfaces: bool,
        max_links: u32,
        max_work: u32,
    ) -> Result<(PortableFrameAttachments, WorldAnnotationStats), String> {
        let recorder = WgpuOperatorRecorder::new(device, queue);
        let mut words: Vec<_> = frame
            .rgba
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        words.extend(frame.first_opacity_distance.iter().map(|v| v.to_bits()));
        let output =
            recorder.word_storage_buffer("world annotation reference frame", &words, true)?;
        let bytes = (words.len() + 5) * 4;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("world annotation reference readback"),
            size: bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let pass = self.encode_with_limits(
            device,
            queue,
            &mut encoder,
            &output,
            frame.width,
            frame.height,
            packet,
            camera,
            skip_integrated_surfaces,
            max_links,
            max_work,
        )?;
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (words.len() * 4) as u64);
        encoder.copy_buffer_to_buffer(
            &pass.status_buffer,
            0,
            &readback,
            (words.len() * 4) as u64,
            20,
        );
        queue.submit([encoder.finish()]);
        let values = recorder.read_words(&readback, words.len() + 5)?;
        let stats = pass.check(&values[words.len()..])?;
        let rendered =
            scene_frame_from_output(frame.width, frame.height, &values[..words.len()])?.0;
        Ok((rendered, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use palace_core::gpu::world_annotation::{SCREEN_RADIUS, SHOW_THROUGH_VOLUME};
    use palace_core::gpu::world_mesh::{
        IndexedWorldMeshPacket, MESH_STYLE_SMOOTH, MESH_STYLE_TWO_SIDED,
    };
    fn device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        println!("WORLD_GRAPH_ADAPTER {:?} limits={:?}", adapter.get_info(), adapter.limits());
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap()
    }
    fn camera() -> WorldAnnotationCamera {
        WorldAnnotationCamera {
            origin_zyx: [0.; 3],
            forward_zyx: [0., 0., 1.],
            right_zyx: [1., 0., 0.],
            up_zyx: [0., 1., 0.],
            focal_scale: 1.,
            radius_axes_zyx: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        }
    }
    fn record(kind: u32, color: u32, a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Vec<u32> {
        let mut v = vec![kind | SCREEN_RADIUS, 1, color, 2f32.to_bits()];
        v.extend(a.into_iter().chain(b).chain(c).map(f32::to_bits));
        v
    }
    fn frame(depth: f32) -> PortableFrameAttachments {
        PortableFrameAttachments::new(64, 64, vec![0; 64 * 64 * 4], vec![depth; 64 * 64]).unwrap()
    }
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn transparent_mesh_transmits_depth_aware_vectors_and_opaque_mesh_occludes() {
        let (d, q) = device();
        let renderer = WorldAnnotationRenderer::new(&d);
        let vertices = [[-5f32, -5., 10.], [5., -5., 10.], [0., 5., 10.]]
            .into_iter()
            .flat_map(|v| v.into_iter().chain([0., 0., -1.]).map(f32::to_bits))
            .collect::<Vec<_>>();
        let mesh = IndexedWorldMeshPacket::new(
            880,
            vertices.into(),
            [0, 1, 2, 0].into(),
            [0x80000001, 0x0000ff00, MESH_STYLE_TWO_SIDED, 0].into(),
        )
        .unwrap();
        let behind = WorldAnnotationPacket::new(
            881,
            record(1, 0x00ff0000, [0., 0., 12.], [0.; 3], [0.; 3]).into(),
        )
        .unwrap();
        let sample = |m: &IndexedWorldMeshPacket, p: &WorldAnnotationPacket, depth: f32| {
            let (out, _) = renderer
                .composite_reference_with_mesh(&d, &q, &frame(depth), p, m, camera())
                .unwrap();
            assert_eq!(
                out.first_opacity_distance,
                frame(depth).first_opacity_distance
            );
            out.rgba[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4].to_vec()
        };
        assert_eq!(sample(&mesh, &behind, 20.), [0, 255, 0, 255]);
        let translucent = mesh
            .with_styles([0x80000001, 0x8000ff00, MESH_STYLE_TWO_SIDED, 0].into())
            .unwrap();
        let pixel = sample(&translucent, &behind, 20.);
        assert!(
            (pixel[0] as i32 - 128).abs() <= 1
                && (pixel[1] as i32 - 127).abs() <= 1
                && pixel[2] == 0
                && pixel[3] == 255,
            "{pixel:?}"
        );
        let hidden = mesh
            .with_styles([0x80000001, 0xff00ff00, MESH_STYLE_TWO_SIDED, 0].into())
            .unwrap();
        assert_eq!(sample(&hidden, &behind, 20.), [255, 0, 0, 255]);
        let front = WorldAnnotationPacket::new(
            882,
            record(1, 0x00ff0000, [0., 0., 8.], [0.; 3], [0.; 3]).into(),
        )
        .unwrap();
        assert_eq!(sample(&mesh, &front, 20.), [255, 0, 0, 255]);
        let on_top = WorldAnnotationPacket::new(
            883,
            record(
                1 | SHOW_THROUGH_VOLUME,
                0x00ff0000,
                [0., 0., 12.],
                [0.; 3],
                [0.; 3],
            )
            .into(),
        )
        .unwrap();
        assert_eq!(sample(&mesh, &on_top, 20.), [255, 0, 0, 255]);
        assert_eq!(sample(&translucent, &behind, 9.), [0, 0, 0, 0]);
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn indexed_mesh_over_ten_thousand_faces_is_retained_shaded_and_depth_tested() {
        let (d, q) = device();
        let renderer = WorldAnnotationRenderer::new(&d);
        let side = 72_u32;
        let mut vertices = Vec::new();
        for y in 0..=side {
            for x in 0..=side {
                let px = x as f32 / side as f32 * 16. - 8.;
                let py = y as f32 / side as f32 * 16. - 8.;
                vertices.extend([px, py, 10., 0., 0., -1.].map(f32::to_bits));
            }
        }
        let mut faces = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let a = y * (side + 1) + x;
                let b = a + 1;
                let c = a + side + 1;
                let d = c + 1;
                faces.extend([a, b, c, 0, b, d, c, 0]);
            }
        }
        assert!(faces.len() / 4 > 10_000);
        let style: Arc<[u32]> = [
            0x8000_0001,
            0x00ff_8000,
            MESH_STYLE_SMOOTH | MESH_STYLE_TWO_SIDED,
            0,
        ]
        .into();
        let mesh = IndexedWorldMeshPacket::new(99, vertices.into(), faces.into(), style).unwrap();
        let empty = WorldAnnotationPacket::new(1, Arc::from([])).unwrap();
        let (visible, first) = renderer
            .composite_reference_with_mesh_surface_mode(
                &d,
                &q,
                &frame(20.),
                &empty,
                &mesh,
                camera(),
                true,
            )
            .unwrap();
        assert!(first.geometry_uploaded);
        assert_eq!(first.processed, mesh.face_count());
        assert!(visible.rgba.chunks_exact(4).any(|pixel| pixel[3] != 0));
        let (_, retained) = renderer
            .composite_reference_with_mesh(&d, &q, &frame(20.), &empty, &mesh, camera())
            .unwrap();
        assert!(!retained.geometry_uploaded);
        let restyled = mesh
            .with_styles([0x8000_0001, 0x0000_ff00, MESH_STYLE_TWO_SIDED, 0].into())
            .unwrap();
        let (_, restyled_stats) = renderer
            .composite_reference_with_mesh(&d, &q, &frame(20.), &empty, &restyled, camera())
            .unwrap();
        assert!(!restyled_stats.geometry_uploaded);
        let (occluded, _) = renderer
            .composite_reference_with_mesh(&d, &q, &frame(5.), &empty, &mesh, camera())
            .unwrap();
        assert!(occluded.rgba.iter().all(|byte| *byte == 0));
    }
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn world_annotations_depth_ties_cache_and_overflow() {
        let (d, q) = device();
        let renderer = WorldAnnotationRenderer::new(&d);
        let mut words = record(1, 0xff0000, [0., 0., 10.], [0.; 3], [0.; 3]);
        words.extend(record(1, 0x00ff00, [0., 0., 10.], [0.; 3], [0.; 3]));
        let packet = WorldAnnotationPacket::new(1, words.into()).unwrap();
        let input = frame(20.);
        let (out, stats) = renderer
            .composite_reference_frame(&d, &q, &input, &packet, camera())
            .unwrap();
        assert!(stats.geometry_uploaded);
        assert_eq!(stats.processed, 2);
        assert_eq!(
            &out.rgba[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4],
            &[255, 0, 0, 255]
        );
        assert_eq!(out.first_opacity_distance, input.first_opacity_distance);
        let (_, cached) = renderer
            .composite_reference_frame(&d, &q, &input, &packet, camera())
            .unwrap();
        assert!(!cached.geometry_uploaded);
        let (hidden, _) = renderer
            .composite_reference_frame(&d, &q, &frame(5.), &packet, camera())
            .unwrap();
        assert!(hidden.rgba.iter().all(|v| *v == 0));
        let xray = WorldAnnotationPacket::new(
            2,
            record(
                1 | SHOW_THROUGH_VOLUME,
                0x00ff00,
                [0., 0., 10.],
                [0.; 3],
                [0.; 3],
            )
            .into(),
        )
        .unwrap();
        let (visible, _) = renderer
            .composite_reference_frame(&d, &q, &frame(5.), &xray, camera())
            .unwrap();
        assert_eq!(
            &visible.rgba[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4],
            &[0, 255, 0, 255]
        );
        assert!(renderer
            .composite_reference_with_limits(
                &d,
                &q,
                &input,
                &packet,
                camera(),
                false,
                1,
                128_000_000
            )
            .unwrap_err()
            .contains("flags=1"));
    }
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn world_annotations_complete_large_graph() {
        let (d, q) = device();
        let renderer = WorldAnnotationRenderer::new(&d);
        let mut words = Vec::new();
        for i in 0..100_000 {
            let x = (i % 128) as f32 / 8. - 8.;
            let y = ((i / 128) % 128) as f32 / 8. - 8.;
            words.extend(record(
                2,
                0x00ffff,
                [x, y, 10.],
                [x + 0.1, y + 0.1, 10.],
                [0.; 3],
            ));
        }
        let packet = WorldAnnotationPacket::new(3, words.into()).unwrap();
        let (out, stats) = renderer
            .composite_reference_frame(&d, &q, &frame(f32::INFINITY), &packet, camera())
            .unwrap();
        assert_eq!(stats.processed, 100_000);
        assert_eq!(stats.visible, 100_000);
        assert!(out.rgba.iter().any(|v| *v != 0));
    }
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn world_annotations_mixed_cpu_oracle_and_fused_scene() {
        use palace_core::gpu::{
            PortableDvrSceneChannel, PortableDvrSceneLayer, PortableDvrVolumeLevel,
            PortableRayInterval, ProjectedAnnotationPrimitive as P,
        };
        let (d, q) = device();
        let runtime = WgpuRuntimeRecorder::new(d, q);
        let (d, q) = runtime.device_queue();
        let renderer = WorldAnnotationRenderer::new(d);
        let mut words = Vec::new();
        let mut projected = Vec::new();
        let project = |a: [f32; 3]| {
            [
                31.5 + 32. * a[0] / a[2],
                31.5 - 32. * a[1] / a[2],
                a.iter().map(|v| v * v).sum::<f32>().sqrt(),
            ]
        };
        for i in 0..63 {
            let x = (i % 9) as f32 * 1.7 - 7.1;
            let y = (i / 9) as f32 * 1.8 - 5.9;
            let a = [x, y, 12.3];
            let b = [x + 1.1, y + 0.7, 13.1];
            let c = [x - 0.3, y + 1.6, 12.8];
            let kind = 1 + i % 3;
            let color = 0x7f1133bb;
            words.extend(record(kind, color, a, b, c));
            let v = [a, b, c].map(project);
            let primitive = match kind {
                1 => P::point(i as u64 + 1, [17, 51, 187], 2., v[0]),
                2 => P::segment(i as u64 + 1, [17, 51, 187], 2., v[0], v[1]),
                _ => P::triangle(i as u64 + 1, [17, 51, 187], v),
            }
            .unwrap()
            .with_opacity(128. / 255.)
            .unwrap();
            projected.push(primitive);
        }
        let packet = WorldAnnotationPacket::new(20, words.into()).unwrap();
        let mut input = frame(f32::INFINITY);
        for p in input.rgba.chunks_exact_mut(4) {
            p.copy_from_slice(&[20, 70, 120, 170]);
        }
        let expected = PortableAnnotationCompositeInput::new(input.clone(), projected.clone())
            .unwrap()
            .composite_cpu()
            .unwrap();
        let (actual, _) = renderer
            .composite_reference_frame(d, q, &input, &packet, camera())
            .unwrap();
        assert_eq!(
            actual.first_opacity_distance,
            expected.first_opacity_distance
        );
        let differences: Vec<_> = actual
            .rgba
            .iter()
            .zip(&expected.rgba)
            .enumerate()
            .filter(|(_, (a, b))| a.abs_diff(**b) > 1)
            .collect();
        assert!(
            differences.is_empty(),
            "mixed coverage differs at {:?}",
            differences.first()
        );
        let volume = PortableDvrVolumeLevel::new(
            [1, 1, 1],
            [-100., -100., 5.],
            [100., 100., 15.],
            vec![PortableTensorPage::new(200, vec![1]).unwrap()],
        )
        .unwrap();
        let transfer =
            PortableTransferFunction::new(0., 1., vec![[0; 4], [20, 70, 120, 170]]).unwrap();
        let rays = (0..4096)
            .map(|i| {
                let dir = [
                    ((i % 64) as f32 - 31.5) / 32.,
                    (31.5 - (i / 64) as f32) / 32.,
                    1.,
                ];
                let len = dir.iter().map(|v| v * v).sum::<f32>().sqrt();
                PortableRayInterval::new([0.; 3], dir.map(|v| v / len), 0., 40.).unwrap()
            })
            .collect();
        let scene = PortableDvrSceneFrameInput::new(
            64,
            64,
            vec![
                PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::new(volume, transfer)])
                    .unwrap(),
            ],
            rays,
            0.25,
            0.25,
        )
        .unwrap();
        let base = runtime.record_dvr_scene_frame(&scene).unwrap();
        let expected = PortableAnnotationCompositeInput::new(base.clone(), projected)
            .unwrap()
            .composite_cpu()
            .unwrap();
        let (actual, _, requests) = runtime
            .record_dvr_scene_with_world_annotations(&scene, None, 1, 1, &packet, camera(), false)
            .unwrap();
        assert!(requests.iter().all(|v| *v == u32::MAX));
        assert_eq!(actual.first_opacity_distance, base.first_opacity_distance);
        assert_eq!(actual.annotation_revision, Some(20));
        assert!(actual
            .rgba
            .iter()
            .zip(&expected.rgba)
            .all(|(a, b)| a.abs_diff(*b) <= 1));
    }
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn subpixel_triangles_pay_for_their_pixel_bounds_not_a_full_tile() {
        let (d, q) = device();
        let renderer = WorldAnnotationRenderer::new(&d);
        // These coincident tiny triangles each cover one pixel. Tile-edge
        // padding formerly charged 256 pixels even for each two-pixel bound.
        let triangle = record(3, 0x0000ff00, [0.10625, -0.20625, 10.],
            [0.20625, -0.20625, 10.], [0.15625, -0.10625, 10.]);
        let words = (0..1000).flat_map(|_| triangle.iter().copied()).collect::<Vec<_>>();
        let packet = WorldAnnotationPacket::new(901, words.into()).unwrap();
        let (actual, stats) = renderer.composite_reference_with_limits(
            &d, &q, &frame(f32::INFINITY), &packet, camera(), false,
            10_000, 10_000,
        ).unwrap();
        assert_eq!(stats.processed, 1000);
        assert!(stats.tile_pixel_work <= 10_000);
        assert!(actual.rgba.chunks_exact(4).any(|p| p[1] > 0));
        let single = WorldAnnotationPacket::new(902, triangle.into()).unwrap();
        let (expected, _) = renderer.composite_reference_frame(
            &d, &q, &frame(f32::INFINITY), &single, camera(),
        ).unwrap();
        assert_eq!(actual.rgba, expected.rgba);
    }
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn world_annotations_reject_partial_or_nonfinite_output() {
        let (d, q) = device();
        let renderer = WorldAnnotationRenderer::new(&d);
        let input = frame(f32::INFINITY);
        let triangle = WorldAnnotationPacket::new(
            40,
            record(3, 0xff0000, [0., 0., -1.], [1., 0., 2.], [0., 1., 2.]).into(),
        )
        .unwrap();
        assert!(renderer
            .composite_reference_frame(&d, &q, &input, &triangle, camera())
            .unwrap_err()
            .contains("flags=4"));
        let extreme = WorldAnnotationPacket::new(
            41,
            record(1, 0xff0000, [1e38, 0., 10.], [0.; 3], [0.; 3]).into(),
        )
        .unwrap();
        assert!(renderer
            .composite_reference_frame(&d, &q, &input, &extreme, camera())
            .unwrap_err()
            .contains("flags=8"));
        let point = WorldAnnotationPacket::new(
            42,
            record(1, 0xff0000, [0., 0., 10.], [0.; 3], [0.; 3]).into(),
        )
        .unwrap();
        assert!(renderer
            .composite_reference_with_limits(&d, &q, &input, &point, camera(), false, 1024, 1)
            .unwrap_err()
            .contains("flags=2"));
        let mut invalid = camera();
        invalid.forward_zyx = [0.; 3];
        assert!(invalid.validate().is_err());
        let mut left_handed = camera();
        left_handed.right_zyx = [-1., 0., 0.];
        assert!(left_handed.validate().is_ok());
    }
    #[test]
    #[ignore = "requires a local WGPU adapter; prints reproducible synthetic camera timings"]
    fn world_annotations_camera_benchmark() {
        let (d, q) = device();
        let renderer = WorldAnnotationRenderer::new(&d);
        let input = PortableFrameAttachments::new(
            640,
            480,
            vec![0; 640 * 480 * 4],
            vec![f32::INFINITY; 640 * 480],
        )
        .unwrap();
        for count in [30_000, 100_000] {
            let mut words = Vec::new();
            for i in 0..count {
                let x = (i % 317) as f32 / 317. * 16. - 8.;
                let y = (i / 317) as f32 / (count as f32 / 317.) * 12. - 6.;
                let z = 10. + (i % 11) as f32 * 0.03;
                words.extend(record(
                    2,
                    0x00ffff,
                    [x, y, z],
                    [x + 0.03, y + 0.02, z + 0.01],
                    [0.; 3],
                ));
            }
            let packet = WorldAnnotationPacket::new(100 + u64::from(count), words.into()).unwrap();
            for frame_index in 0..6 {
                let mut camera = camera();
                camera.origin_zyx[0] = frame_index as f32 * 0.05;
                let start = Instant::now();
                let (output, stats) = renderer
                    .composite_reference_frame(&d, &q, &input, &packet, camera)
                    .unwrap();
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(stats.processed, count);
                assert_eq!(stats.visible, count);
                assert_eq!(stats.geometry_uploaded, frame_index == 0);
                assert!(output.rgba.iter().any(|v| *v != 0));
                println!("WORLD_GRAPH_BENCH count={} frame={} total_ms={:.3} links={} tile_pixel_work={} uploaded={}",count,frame_index,ms,stats.tile_links,stats.tile_pixel_work,stats.geometry_uploaded);
            }
        }
    }
}
