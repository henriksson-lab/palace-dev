//! GPU prefix compositor for independently sampled detection fragments.
//! CPU geometry preparation never requires a rendered image attachment.
use super::*;
use palace_core::gpu::scene_overlay::{SceneOverlayKind, SceneOverlayPacket};
use std::sync::MutexGuard;
pub struct SceneOverlayRenderer {
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 2],
    scratch: Mutex<SceneBufferCache>,
}
pub struct SceneOverlayEncoding<'a> {
    _scratch: MutexGuard<'a, SceneBufferCache>,
}
impl SceneOverlayRenderer {
    pub fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("resident image overlay layout"),
            entries: &[
                layout_entry(0, false),
                layout_entry(1, true),
                layout_entry(2, false),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("resident image overlay shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene_overlays.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("resident image overlay pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ["clear", "apply"].map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Self {
            layout,
            pipelines,
            scratch: Mutex::new(SceneBufferCache::default()),
        }
    }
    /// Encode before vector annotations and before any image colour/depth readback.
    /// Passes preserve declaration order; records within a pass have unique pixel IDs.
    pub fn encode_scene<'a>(
        &'a self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::Buffer,
        packet: &SceneOverlayPacket,
    ) -> Result<SceneOverlayEncoding<'a>, String> {
        let pixels = u64::from(packet.width()) * u64::from(packet.height());
        let paired = pixels
            .checked_mul(8)
            .ok_or("overlay frame size overflows")?;
        let binding_limit = u64::from(device.limits().max_storage_buffer_binding_size);
        if frame.size() < paired
            || frame.size() > binding_limit
            || !frame.usage().contains(wgpu::BufferUsages::STORAGE)
            || pixels
                .checked_mul(4)
                .ok_or("overlay depth size overflows")?
                .next_power_of_two()
                > binding_limit
        {
            return Err("scene overlay exceeds paired frame/storage bounds".into());
        }
        let mut scratch = self
            .scratch
            .lock()
            .map_err(|_| "scene overlay scratch lock poisoned")?;
        let depth = scratch.buffer_for(
            device,
            "scene-overlay-private-depth",
            "overlay private mask depth",
            pixels * 4,
            wgpu::BufferUsages::STORAGE,
        );
        let recorder = WgpuOperatorRecorder::new(device, queue);
        let mut cleared = false;
        for pass in packet.passes() {
            let stride = match pass.kind() {
                SceneOverlayKind::MaskSamples => 4,
                SceneOverlayKind::OrderedLayers => 5,
            };
            let records_per_buffer =
                ((binding_limit as usize / 4).saturating_sub(4) / stride).max(1);
            let chunks: Vec<&[u32]> = if pass.words().is_empty() {
                vec![&[]]
            } else {
                pass.words().chunks(records_per_buffer * stride).collect()
            };
            for records in chunks {
                let count = records.len() / stride;
                let mut words = Vec::with_capacity(records.len() + 4);
                words.extend([
                    packet.width(),
                    packet.height(),
                    pass.kind() as u32,
                    count as u32,
                ]);
                words.extend_from_slice(records);
                let input =
                    recorder.word_storage_buffer("independent overlay fragments", &words, false)?;
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("resident overlay resources"),
                    layout: &self.layout,
                    entries: &[
                        buffer_entry(0, frame),
                        buffer_entry(1, &input),
                        buffer_entry(2, &depth),
                    ],
                });
                if !cleared {
                    let mut compute = encoder.begin_compute_pass(&Default::default());
                    compute.set_pipeline(&self.pipelines[0]);
                    compute.set_bind_group(0, &group, &[]);
                    compute.dispatch_workgroups(
                        packet.width().div_ceil(8),
                        packet.height().div_ceil(8),
                        1,
                    );
                    cleared = true;
                }
                if count == 0 {
                    continue;
                }
                let mut compute = encoder.begin_compute_pass(&Default::default());
                compute.set_pipeline(&self.pipelines[1]);
                compute.set_bind_group(0, &group, &[]);
                compute.dispatch_workgroups(256, (count as u32).div_ceil(16384), 1);
            }
        }
        Ok(SceneOverlayEncoding { _scratch: scratch })
    }
    pub fn composite_reference_frame(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &PortableFrameAttachments,
        packet: &SceneOverlayPacket,
    ) -> Result<PortableFrameAttachments, String> {
        if frame.width != packet.width() || frame.height != packet.height() {
            return Err("overlay/frame dimensions disagree".into());
        }
        let recorder = WgpuOperatorRecorder::new(device, queue);
        let mut words: Vec<_> = frame
            .rgba
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        words.extend(frame.first_opacity_distance.iter().map(|v| v.to_bits()));
        let output =
            recorder.word_storage_buffer("overlay reference paired frame", &words, true)?;
        let bytes = (words.len() * 4) as u64;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay reference readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let _pass = self.encode_scene(device, queue, &mut encoder, &output, packet)?;
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, bytes);
        queue.submit([encoder.finish()]);
        let values = recorder.read_words(&readback, words.len())?;
        Ok(scene_frame_from_output(frame.width, frame.height, &values)?.0)
    }
}
