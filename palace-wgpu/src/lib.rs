//! Portable WGPU recording for the first Palace viewer operators.
//!
//! The scheduler still chooses Vulkan `DeviceContext` today. This crate owns the alternative
//! recorder boundary: bounded storage pages, queue completion, and fixed operator kernels have
//! no Vulkan descriptors, push constants, buffer addresses, or binding arrays.

use std::sync::mpsc;

use palace_core::gpu::{
    PortableAnnotationCompositeInput, PortableDvrFrameInput, PortableDvrPageFrameInput,
    PortableChunkedChannel, PortableDvrSceneFrameInput, PortableFeedbackInsert,
    PortableFeedbackKey, PortablePageTable,
    PortableFrameAttachments, PortableOperatorKind, PortableOperatorRecorder,
    PortableOperatorRequest, PortableOrthogonalSliceLayout, PortableTensorPage,
    PortableTransferFunction, WgpuPageResidency, WgpuSubmissionTracker,
};

pub const PAGE_BYTES: u64 = 4 * 1024 * 1024;

/// Recorder bound to one already-admitted WGPU device and queue.
pub struct WgpuOperatorRecorder<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
}

/// Owned recorder suitable for installing in `RunTimeBuilder`. WGPU device and queue handles are
/// reference-counted internally, so the runtime owns this portable backend independently of a
/// short-lived adapter setup function.
pub struct WgpuRuntimeRecorder {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl WgpuRuntimeRecorder {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        Self { device, queue }
    }
}

impl PortableOperatorRecorder for WgpuRuntimeRecorder {
    fn record_portable_operator(
        &self,
        request: PortableOperatorRequest,
        input: &[u32],
    ) -> Result<Vec<u32>, String> {
        WgpuOperatorRecorder::new(&self.device, &self.queue).record(request, input)
    }

    fn record_portable_dvr_page_frame(
        &self,
        transfer: &PortableTransferFunction,
        input: &PortableDvrPageFrameInput,
        opacity_reference: f32,
    ) -> Result<PortableFrameAttachments, String> {
        WgpuOperatorRecorder::new(&self.device, &self.queue).record_dvr_page_frame(
            transfer,
            input,
            opacity_reference,
        )
    }

    fn record_portable_dvr_scene_frame(
        &self,
        input: &PortableDvrSceneFrameInput,
    ) -> Result<PortableFrameAttachments, String> {
        WgpuOperatorRecorder::new(&self.device, &self.queue).record_dvr_scene_frame(input)
    }

    fn record_portable_annotation_composite(
        &self,
        input: &PortableAnnotationCompositeInput,
    ) -> Result<PortableFrameAttachments, String> {
        WgpuOperatorRecorder::new(&self.device, &self.queue).record_annotation_composite(input)
    }
}

impl<'a> WgpuOperatorRecorder<'a> {
    pub const fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> Self {
        Self { device, queue }
    }

    /// Executes ordered physical-scene DVR from the core-owned fixed-binding representation.
    pub fn record_dvr_scene_frame(
        &self,
        input: &PortableDvrSceneFrameInput,
    ) -> Result<PortableFrameAttachments, String> {
        self.record_dvr_scene_frame_traced(input)
            .map(|(attachments, _)| attachments)
    }

    /// The same dispatch, additionally returning the shader's pixel-zero trace.  Parity tests and
    /// an adapter that has never been validated use this to name a diverging decode step; the
    /// production route does not re-run the CPU oracle per frame.
    pub fn record_dvr_scene_frame_traced(
        &self,
        input: &PortableDvrSceneFrameInput,
    ) -> Result<(PortableFrameAttachments, Vec<u32>), String> {
        self.record_dvr_scene_frame_with_residency(input, None, 1, 1)
            .map(|(attachments, trace, _)| (attachments, trace))
    }

    /// The scene pass with a residency map bound, so demand-resident channels resolve their
    /// scalars through it and record a request for every chunk they miss.
    ///
    /// Passing `None` binds placeholders and leaves statically paged channels byte-identical to
    /// the fixed-page path. The third return value is the resulting request-table words.
    pub fn record_dvr_scene_frame_with_residency(
        &self,
        input: &PortableDvrSceneFrameInput,
        residency: Option<&PortablePageTable>,
        request_capacity: usize,
        request_probes: usize,
    ) -> Result<(PortableFrameAttachments, Vec<u32>, Vec<u32>), String> {
        let scene = input
            .to_gpu_input()
            .ok_or_else(|| "portable scene DVR could not serialize admitted input".to_owned())?;
        let pixels = usize::try_from(input.width)
            .ok()
            .and_then(|width| width.checked_mul(input.height as usize))
            .ok_or_else(|| "portable scene DVR pixel count overflows".to_owned())?;
        let output_words = pixels
            .checked_mul(2)
            .and_then(|words| words.checked_add(SCENE_TRACE_WORDS))
            .ok_or_else(|| "portable scene DVR output word count overflows".to_owned())?;
        let output_bytes = u64::try_from(
            output_words
                .checked_mul(4)
                .ok_or("portable scene DVR output byte count overflows")?,
        )
        .map_err(|_| "portable scene DVR output is too large".to_owned())?;
        let mut pages = scene.pages;
        pages.resize_with(4, Vec::new);
        let pages = pages
            .iter()
            .enumerate()
            .map(|(index, words)| {
                self.word_storage_buffer(&format!("scene scalar page {index}"), words, false)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let layer_words = scene
            .layers
            .iter()
            .flat_map(|record| *record)
            .collect::<Vec<_>>();
        let channel_words = scene
            .channels
            .iter()
            .flat_map(|record| *record)
            .collect::<Vec<_>>();
        let layer_word_count = u32::try_from(layer_words.len())
            .map_err(|_| "portable scene layer metadata is too large")?;
        let metadata = layer_words
            .into_iter()
            .chain(channel_words)
            .collect::<Vec<_>>();
        let lut_word_offset =
            u32::try_from(metadata.len()).map_err(|_| "portable scene metadata is too large")?;
        let residency_words = residency
            .map(PortablePageTable::words)
            .unwrap_or_else(|| vec![u32::MAX]);
        let page_capacity = residency.map_or(1, PortablePageTable::capacity);
        let page_probes = residency.map_or(1, PortablePageTable::max_probes);
        // Header: layer word count, absolute LUT base, absolute residency-map base, reserved.
        const HEADER_WORDS: u32 = 4;
        let lut_base = lut_word_offset + HEADER_WORDS;
        let residency_base = lut_base
            + u32::try_from(scene.transfer_lut.len())
                .map_err(|_| "portable scene transfer LUT is too large")?;
        let scene_data = [layer_word_count, lut_base, residency_base, 0]
            .into_iter()
            .chain(metadata)
            .chain(scene.transfer_lut.iter().copied())
            .chain(residency_words)
            .collect::<Vec<_>>();
        let scene_data =
            self.word_storage_buffer("scene metadata and transfer LUT", &scene_data, false)?;
        let rays = self.word_storage_buffer("scene rays", &scene.rays, false)?;
        let request_capacity = request_capacity.max(1);
        let request_probes = request_probes.max(1);
        let request_buffer = self.word_storage_buffer(
            "scene chunk requests",
            &vec![u32::MAX; request_capacity],
            true,
        )?;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene DVR output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        // Keep this 16-byte aligned for uniform-buffer portability.
        let params = [
            input.width,
            input.height,
            u32::try_from(scene.layers.len()).map_err(|_| "portable scene has too many layers")?,
            u32::try_from(scene.channels.len())
                .map_err(|_| "portable scene has too many channels")?,
            scene.page_lengths[0],
            scene.page_lengths[1],
            scene.page_lengths[2],
            scene.page_lengths[3],
            scene.step_size.to_bits(),
            layer_word_count,
            lut_word_offset,
            u32::try_from(page_capacity).map_err(|_| "scene residency map is too large")?,
            u32::try_from(page_probes).map_err(|_| "scene residency probe count is too large")?,
            u32::try_from(request_capacity).map_err(|_| "scene request table is too large")?,
            u32::try_from(request_probes).map_err(|_| "scene request probe count is too large")?,
            scene.opacity_reference.to_bits(),
        ];
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene DVR parameters"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, &words_to_bytes(&params));
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("scene DVR layout"),
                entries: &[
                    layout_entry(0, true),
                    layout_entry(1, true),
                    layout_entry(2, true),
                    layout_entry(3, true),
                    layout_entry(4, true),
                    layout_entry(5, true),
                    layout_entry(6, false),
                    uniform_layout_entry(7),
                    layout_entry(8, false),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene DVR group"),
            layout: &layout,
            entries: &[
                buffer_entry(0, &pages[0]),
                buffer_entry(1, &pages[1]),
                buffer_entry(2, &pages[2]),
                buffer_entry(3, &pages[3]),
                buffer_entry(4, &scene_data),
                buffer_entry(5, &rays),
                buffer_entry(6, &output),
                buffer_entry(7, &uniform),
                buffer_entry(8, &request_buffer),
            ],
        });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("scene DVR shader"),
                source: wgpu::ShaderSource::Wgsl(SCENE_DVR_SHADER.into()),
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene DVR pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("scene DVR pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene DVR readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                u32::try_from(pixels.div_ceil(64))
                    .map_err(|_| "portable scene DVR dispatch overflows u32")?,
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
        let request_bytes = u64::try_from(request_capacity * 4)
            .map_err(|_| "scene request table is too large".to_owned())?;
        let request_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene request readback"),
            size: request_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&request_buffer, 0, &request_readback, 0, request_bytes);
        self.queue.submit([encoder.finish()]);
        let values = self.read_words(&readback, output_words)?;
        let trace = values[pixels * 2..].to_vec();
        let requests = self.read_words(&request_readback, request_capacity)?;
        let rgba = values[..pixels]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let depth = values[pixels..pixels * 2]
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        let rendered = PortableFrameAttachments::new(input.width, input.height, rgba, depth)
            .ok_or_else(|| {
                "portable scene DVR dispatch produced invalid paired attachments".to_owned()
            })?;
        Ok((rendered, trace, requests))
    }

    /// Composite ordered projected annotations over an already-rendered scene frame.
    ///
    /// The first-opacity attachment is passed through unchanged: it stays the volume's surface,
    /// which annotation picking and any later pass must keep testing against.
    pub fn record_annotation_composite(
        &self,
        input: &PortableAnnotationCompositeInput,
    ) -> Result<PortableFrameAttachments, String> {
        let packet = input.to_gpu_input().ok_or_else(|| {
            "portable annotation composite could not serialize admitted input".to_owned()
        })?;
        let pixels = packet.rgba.len();
        let output_bytes = u64::try_from(
            pixels
                .max(1)
                .checked_mul(4)
                .ok_or("portable annotation composite output overflows")?,
        )
        .map_err(|_| "portable annotation composite output is too large".to_owned())?;
        let rgba = self.word_storage_buffer("annotation frame colour", &packet.rgba, false)?;
        let depth = self.word_storage_buffer(
            "annotation frame first opacity",
            &packet.first_opacity_distance,
            false,
        )?;
        let records =
            self.word_storage_buffer("annotation primitive records", &packet.primitives, false)?;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("annotation composite output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = [
            input.frame().width,
            input.frame().height,
            u32::try_from(input.primitives().len())
                .map_err(|_| "portable annotation composite has too many primitives")?,
            0,
        ];
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("annotation composite parameters"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, &words_to_bytes(&params));
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("annotation composite layout"),
                entries: &[
                    layout_entry(0, true),
                    layout_entry(1, true),
                    layout_entry(2, true),
                    layout_entry(3, false),
                    uniform_layout_entry(4),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("annotation composite group"),
            layout: &layout,
            entries: &[
                buffer_entry(0, &rgba),
                buffer_entry(1, &depth),
                buffer_entry(2, &records),
                buffer_entry(3, &output),
                buffer_entry(4, &uniform),
            ],
        });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("annotation composite shader"),
                source: wgpu::ShaderSource::Wgsl(ANNOTATION_COMPOSITE_SHADER.into()),
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("annotation composite pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("annotation composite pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("annotation composite readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                u32::try_from(pixels.div_ceil(64))
                    .map_err(|_| "portable annotation composite dispatch overflows u32")?,
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
        self.queue.submit([encoder.finish()]);
        let values = self.read_words(&readback, pixels)?;
        PortableFrameAttachments::new(
            input.frame().width,
            input.frame().height,
            values
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect(),
            input.frame().first_opacity_distance.clone(),
        )
        .ok_or_else(|| {
            "portable annotation composite produced invalid paired attachments".to_owned()
        })
    }

    /// Resolve residency lookups through the shader's copy of a portable page table.
    ///
    /// This exists so the WGSL probing rule can be held to the core oracle by test rather than by
    /// inspection: a page table the shader reads differently from the host is the failure mode
    /// that would make a feedback loop request resident chunks forever. Each query returns two
    /// words, a found flag and the packed location, so an absent key can never be confused with
    /// a chunk resident at page zero, word zero.
    pub fn record_page_table_lookups(
        &self,
        table: &PortablePageTable,
        queries: &[PortableFeedbackKey],
    ) -> Result<Vec<Option<u32>>, String> {
        let capacity = u32::try_from(table.capacity())
            .map_err(|_| "portable page table capacity overflows u32".to_owned())?;
        let max_probes = u32::try_from(table.max_probes())
            .map_err(|_| "portable page table probe count overflows u32".to_owned())?;
        let query_count = u32::try_from(queries.len())
            .map_err(|_| "portable page table query count overflows u32".to_owned())?;
        let output_words = queries
            .len()
            .checked_mul(2)
            .ok_or("portable page table output overflows")?;
        let output_bytes = u64::try_from(output_words.max(1) * 4)
            .map_err(|_| "portable page table output is too large".to_owned())?;
        let table_buffer = self.word_storage_buffer("page table", &table.words(), false)?;
        let query_words = queries
            .iter()
            .map(|key| key.packed())
            .collect::<Vec<_>>();
        let query_buffer = self.word_storage_buffer("page table queries", &query_words, false)?;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("page table lookup output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("page table lookup parameters"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(
            &uniform,
            0,
            &words_to_bytes(&[capacity, max_probes, query_count, 0]),
        );
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("page table lookup layout"),
                entries: &[
                    layout_entry(0, true),
                    layout_entry(1, true),
                    layout_entry(2, false),
                    uniform_layout_entry(3),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("page table lookup group"),
            layout: &layout,
            entries: &[
                buffer_entry(0, &table_buffer),
                buffer_entry(1, &query_buffer),
                buffer_entry(2, &output),
                buffer_entry(3, &uniform),
            ],
        });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("page table lookup shader"),
                source: wgpu::ShaderSource::Wgsl(PAGE_TABLE_LOOKUP_SHADER.into()),
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("page table lookup pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("page table lookup pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("page table lookup readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                u32::try_from(queries.len().div_ceil(64).max(1))
                    .map_err(|_| "portable page table dispatch overflows u32")?,
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
        self.queue.submit([encoder.finish()]);
        let values = self.read_words(&readback, output_words)?;
        Ok(values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[found, packed]| (*found != 0).then_some(*packed))
            .collect())
    }

    /// Record chunk requests into a bounded portable request table from the shader.
    ///
    /// This is the shader half of Palace's request table, rebuilt without 64-bit atomics: one
    /// `atomicCompareExchangeWeak` per candidate slot, following the same hash, linear probing
    /// and probe cap as [`palace_core::gpu::PortableFeedbackTable::insert`]. Returns the resulting
    /// table words and each invocation's outcome, so a test can hold both the recorded set and
    /// the explicit lossiness to the host oracle.
    pub fn record_feedback_inserts(
        &self,
        capacity: usize,
        max_probes: usize,
        keys: &[PortableFeedbackKey],
    ) -> Result<(Vec<u32>, Vec<PortableFeedbackInsert>), String> {
        let capacity_words = u32::try_from(capacity)
            .ok()
            .filter(|capacity| *capacity != 0)
            .ok_or_else(|| "portable request table capacity is invalid".to_owned())?;
        let max_probes_words = u32::try_from(max_probes)
            .ok()
            .filter(|probes| *probes != 0)
            .ok_or_else(|| "portable request table probe count is invalid".to_owned())?;
        let key_count = u32::try_from(keys.len())
            .map_err(|_| "portable request table key count overflows u32".to_owned())?;
        let table = self.word_storage_buffer(
            "request table",
            &vec![u32::MAX; capacity],
            true,
        )?;
        let key_words = keys.iter().map(|key| key.packed()).collect::<Vec<_>>();
        let key_buffer = self.word_storage_buffer("request keys", &key_words, false)?;
        let outcome_bytes = u64::try_from(keys.len().max(1) * 4)
            .map_err(|_| "portable request table outcome buffer is too large".to_owned())?;
        let outcomes = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("request table outcomes"),
            size: outcome_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("request table parameters"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(
            &uniform,
            0,
            &words_to_bytes(&[capacity_words, max_probes_words, key_count, 0]),
        );
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("request table layout"),
                entries: &[
                    layout_entry(0, false),
                    layout_entry(1, true),
                    layout_entry(2, false),
                    uniform_layout_entry(3),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("request table group"),
            layout: &layout,
            entries: &[
                buffer_entry(0, &table),
                buffer_entry(1, &key_buffer),
                buffer_entry(2, &outcomes),
                buffer_entry(3, &uniform),
            ],
        });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("request table shader"),
                source: wgpu::ShaderSource::Wgsl(REQUEST_TABLE_SHADER.into()),
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("request table pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("request table pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let table_bytes = u64::try_from(capacity * 4)
            .map_err(|_| "portable request table is too large".to_owned())?;
        let table_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("request table readback"),
            size: table_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let outcome_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("request table outcome readback"),
            size: outcome_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                u32::try_from(keys.len().div_ceil(64).max(1))
                    .map_err(|_| "portable request table dispatch overflows u32")?,
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&table, 0, &table_readback, 0, table_bytes);
        encoder.copy_buffer_to_buffer(&outcomes, 0, &outcome_readback, 0, outcome_bytes);
        self.queue.submit([encoder.finish()]);
        let table_words = self.read_words(&table_readback, capacity)?;
        let outcome_words = self.read_words(&outcome_readback, keys.len())?;
        let outcomes = outcome_words
            .into_iter()
            .map(|word| match word {
                0 => Ok(PortableFeedbackInsert::Inserted),
                1 => Ok(PortableFeedbackInsert::AlreadyPresent),
                2 => Ok(PortableFeedbackInsert::Dropped),
                other => Err(format!("portable request shader returned outcome {other}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((table_words, outcomes))
    }

    /// Resolve demand-resident voxels the way a migrated raymarcher must: chunk addressing, a
    /// residency lookup, and a recorded request on a miss, all in one dispatch.
    ///
    /// Returns each voxel's resolution and the resulting request-table words, so a test can hold
    /// both the addressing and the miss reporting to the core oracle.
    #[allow(clippy::too_many_arguments)]
    pub fn record_chunked_resolves(
        &self,
        channel: &PortableChunkedChannel,
        page_table: &PortablePageTable,
        request_capacity: usize,
        request_probes: usize,
        voxels: &[[u32; 3]],
    ) -> Result<(Vec<PortableChunkedResolution>, Vec<u32>), String> {
        let dimensions = channel.grid().dimensions_xyz();
        let shape = channel.grid().chunk_shape_xyz();
        let counts = channel.grid().counts_xyz();
        let page_capacity = u32::try_from(page_table.capacity())
            .map_err(|_| "portable page table capacity overflows u32".to_owned())?;
        let page_probes = u32::try_from(page_table.max_probes())
            .map_err(|_| "portable page table probe count overflows u32".to_owned())?;
        let request_capacity_words = u32::try_from(request_capacity)
            .ok()
            .filter(|capacity| *capacity != 0)
            .ok_or_else(|| "portable request table capacity is invalid".to_owned())?;
        let request_probes_words = u32::try_from(request_probes)
            .ok()
            .filter(|probes| *probes != 0)
            .ok_or_else(|| "portable request table probe count is invalid".to_owned())?;
        let voxel_count = u32::try_from(voxels.len())
            .map_err(|_| "portable voxel query count overflows u32".to_owned())?;
        let page_buffer = self.word_storage_buffer("resolve page table", &page_table.words(), false)?;
        let requests =
            self.word_storage_buffer("resolve requests", &vec![u32::MAX; request_capacity], true)?;
        let voxel_words = voxels.iter().flatten().copied().collect::<Vec<_>>();
        let voxel_buffer = self.word_storage_buffer("resolve voxels", &voxel_words, false)?;
        let output_words = voxels
            .len()
            .checked_mul(4)
            .ok_or("portable resolve output overflows")?;
        let output_bytes = u64::try_from(output_words.max(1) * 4)
            .map_err(|_| "portable resolve output is too large".to_owned())?;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolve output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolve parameters"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(
            &uniform,
            0,
            &words_to_bytes(&[
                dimensions[0],
                dimensions[1],
                dimensions[2],
                shape[0],
                shape[1],
                shape[2],
                counts[0],
                counts[1],
                channel.level(),
                page_capacity,
                page_probes,
                request_capacity_words,
                request_probes_words,
                voxel_count,
                0,
                0,
            ]),
        );
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("resolve layout"),
                entries: &[
                    layout_entry(0, true),
                    layout_entry(1, false),
                    layout_entry(2, true),
                    layout_entry(3, false),
                    uniform_layout_entry(4),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("resolve group"),
            layout: &layout,
            entries: &[
                buffer_entry(0, &page_buffer),
                buffer_entry(1, &requests),
                buffer_entry(2, &voxel_buffer),
                buffer_entry(3, &output),
                buffer_entry(4, &uniform),
            ],
        });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("resolve shader"),
                source: wgpu::ShaderSource::Wgsl(CHUNKED_RESOLVE_SHADER.into()),
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("resolve pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("resolve pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let request_bytes = u64::try_from(request_capacity * 4)
            .map_err(|_| "portable request table is too large".to_owned())?;
        let output_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolve output readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let request_readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resolve request readback"),
            size: request_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                u32::try_from(voxels.len().div_ceil(64).max(1))
                    .map_err(|_| "portable resolve dispatch overflows u32")?,
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&output, 0, &output_readback, 0, output_bytes);
        encoder.copy_buffer_to_buffer(&requests, 0, &request_readback, 0, request_bytes);
        self.queue.submit([encoder.finish()]);
        let values = self.read_words(&output_readback, output_words)?;
        let request_words = self.read_words(&request_readback, request_capacity)?;
        let resolutions = values
            .as_chunks::<4>()
            .0
            .iter()
            .map(|[state, page, word, key]| match state {
                0 => Ok(PortableChunkedResolution::OutsideLevel),
                1 => Ok(PortableChunkedResolution::Resident {
                    page: *page,
                    word: *word,
                }),
                2 => Ok(PortableChunkedResolution::Missing { key: *key }),
                other => Err(format!("portable resolve shader returned state {other}")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((resolutions, request_words))
    }

    /// Rechunk two X-fastest rows into the equivalent transposed two-row representation.
    pub fn rechunk_two_rows(&self, input: [u32; 4]) -> Result<[u32; 4], String> {
        let request = PortableOperatorRequest::new(PortableOperatorKind::RechunkTwoRows, 101, 102)
            .expect("fixed rechunk owners are valid");
        let output = self.record(request, &input)?;
        output
            .try_into()
            .map_err(|_| "rechunk readback width changed".into())
    }

    /// Nearest-neighbour 2× downsample of one X-fastest row.
    pub fn resample_nearest_2x(&self, input: [u32; 4]) -> Result<[u32; 2], String> {
        let request =
            PortableOperatorRequest::new(PortableOperatorKind::ResampleNearest2x, 201, 202)
                .expect("fixed resample owners are valid");
        let output = self.record(request, &input)?;
        output
            .try_into()
            .map_err(|_| "resample readback width changed".into())
    }

    /// Executes the bounded portable DVR reference contract as one WGPU compute pass.  Input
    /// rays already contain admitted scalar samples; this deliberately makes the first portable
    /// dispatch independent of Vulkan image views and descriptor arrays.
    pub fn record_dvr_frame(
        &self,
        transfer: &PortableTransferFunction,
        input: PortableDvrFrameInput,
        opacity_reference: f32,
    ) -> Result<PortableFrameAttachments, String> {
        let (width, height, headers, samples) = input.into_gpu_words();
        let pixels = usize::try_from(width)
            .ok()
            .and_then(|width| width.checked_mul(height as usize))
            .ok_or_else(|| "portable DVR pixel count overflows".to_owned())?;
        let output_words = pixels
            .checked_mul(2)
            .ok_or_else(|| "portable DVR output word count overflows".to_owned())?;
        let output_bytes = u64::try_from(
            output_words
                .checked_mul(4)
                .ok_or_else(|| "portable DVR output byte count overflows".to_owned())?,
        )
        .map_err(|_| "portable DVR output is too large".to_owned())?;
        let header_buffer = self.word_storage_buffer("dvr headers", &headers, false)?;
        let sample_buffer = self.word_storage_buffer("dvr samples", &samples, false)?;
        let lut_buffer =
            self.word_storage_buffer("dvr transfer function", &transfer.rgba_words(), false)?;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dvr output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = [
            width,
            height,
            u32::try_from(transfer.entries().len()).map_err(|_| "portable DVR LUT is too large")?,
            transfer.min().to_bits(),
            transfer.max().to_bits(),
            opacity_reference.to_bits(),
        ];
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dvr parameters"),
            size: u64::try_from(params.len() * std::mem::size_of::<u32>())
                .expect("fixed DVR parameters"),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, &words_to_bytes(&params));
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("dvr layout"),
                entries: &[
                    layout_entry(0, true),
                    layout_entry(1, true),
                    layout_entry(2, true),
                    layout_entry(3, false),
                    uniform_layout_entry(4),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dvr group"),
            layout: &layout,
            entries: &[
                buffer_entry(0, &header_buffer),
                buffer_entry(1, &sample_buffer),
                buffer_entry(2, &lut_buffer),
                buffer_entry(3, &output),
                buffer_entry(4, &uniform),
            ],
        });
        let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dvr shader"),
            source: wgpu::ShaderSource::Wgsl(
                "struct Params { width:u32,height:u32,lut_len:u32,min_bits:u32,max_bits:u32,reference_bits:u32, }; @group(0) @binding(0) var<storage,read> headers:array<u32>; @group(0) @binding(1) var<storage,read> samples:array<u32>; @group(0) @binding(2) var<storage,read> lut:array<u32>; @group(0) @binding(3) var<storage,read_write> out:array<u32>; @group(0) @binding(4) var<uniform> p:Params; fn byte(v:u32, shift:u32)->f32{return f32((v>>shift)&255u)/255.0;} fn corrected(opacity:f32,exponent:f32)->f32{let base=1.0-opacity;if(base<=0.0){return 1.0;}return 1.0-pow(base,exponent);} @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let pixel=id.x;let pixels=p.width*p.height;if(pixel>=pixels){return;}let header=pixel*10u;let offset=headers[header+8u];let count=headers[header+9u];let lo=bitcast<f32>(p.min_bits);let hi=bitcast<f32>(p.max_bits);var color=vec4<f32>(0.0);var first=bitcast<f32>(0x7f800000u);var has_first=false;for(var i=0u;i<count;i=i+1u){let s=(offset+i)*3u;let scalar=f32(samples[s]);let distance=bitcast<f32>(samples[s+1u]);let step=bitcast<f32>(samples[s+2u]);let normalized=max(0.0,(scalar-lo)/(hi-lo));let index=min(u32(normalized*f32(p.lut_len)),p.lut_len-1u);let packed=lut[index];let alpha=corrected(byte(packed,24u),step/bitcast<f32>(p.reference_bits));if(!has_first&&alpha>0.0){first=distance;has_first=true;}let remaining=1.0-color.a;color=vec4<f32>(color.rgb+alpha*remaining*vec3<f32>(byte(packed,0u),byte(packed,8u),byte(packed,16u)),color.a+alpha*remaining);if(color.a>=0.95){color=vec4<f32>(color.rgb,1.0);break;}}let r=u32(color.r*255.0);let g=u32(color.g*255.0);let b=u32(color.b*255.0);let a=u32(color.a*255.0);out[pixel]=r|(g<<8u)|(b<<16u)|(a<<24u);out[pixels+pixel]=bitcast<u32>(first);}".into(),
            ),
        });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("dvr pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dvr pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dvr readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                u32::try_from(pixels.div_ceil(64))
                    .map_err(|_| "portable DVR dispatch overflows u32")?,
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
        self.queue.submit([encoder.finish()]);
        let values = self.read_words(&readback, output_words)?;
        let mut rgba = Vec::with_capacity(pixels * 4);
        for word in &values[..pixels] {
            rgba.extend_from_slice(&word.to_le_bytes());
        }
        let depth = values[pixels..]
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        PortableFrameAttachments::new(width, height, rgba, depth)
            .ok_or_else(|| "portable DVR produced invalid paired attachments".to_owned())
    }

    /// Executes DVR directly from up to four statically bound scalar pages.  Unlike
    /// `record_dvr_frame`, scalar values never pass through a host-expanded sample buffer.
    pub fn record_dvr_page_frame(
        &self,
        transfer: &PortableTransferFunction,
        input: &PortableDvrPageFrameInput,
        opacity_reference: f32,
    ) -> Result<PortableFrameAttachments, String> {
        let (width, height, page_words, headers, samples) = input.to_gpu_words();
        let pixels = usize::try_from(width)
            .ok()
            .and_then(|width| width.checked_mul(height as usize))
            .ok_or_else(|| "portable DVR pixel count overflows".to_owned())?;
        let output_words = pixels
            .checked_mul(2)
            .ok_or_else(|| "portable DVR output word count overflows".to_owned())?;
        let output_bytes = u64::try_from(
            output_words
                .checked_mul(4)
                .ok_or_else(|| "portable DVR output byte count overflows".to_owned())?,
        )
        .map_err(|_| "portable DVR output is too large".to_owned())?;
        let headers = self.word_storage_buffer("dvr page headers", &headers, false)?;
        let samples = self.word_storage_buffer("dvr page samples", &samples, false)?;
        let lut =
            self.word_storage_buffer("dvr page transfer function", &transfer.rgba_words(), false)?;
        let pages = page_words
            .iter()
            .enumerate()
            .map(|(index, words)| {
                self.word_storage_buffer(&format!("dvr scalar page {index}"), words, false)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dvr page output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = [
            width,
            height,
            u32::try_from(transfer.entries().len()).map_err(|_| "portable DVR LUT is too large")?,
            transfer.min().to_bits(),
            transfer.max().to_bits(),
            opacity_reference.to_bits(),
        ];
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dvr page parameters"),
            size: 24,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, &words_to_bytes(&params));
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("dvr page layout"),
                entries: &[
                    layout_entry(0, true),
                    layout_entry(1, true),
                    layout_entry(2, true),
                    layout_entry(3, true),
                    layout_entry(4, true),
                    layout_entry(5, true),
                    layout_entry(6, true),
                    layout_entry(7, false),
                    uniform_layout_entry(8),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dvr page group"),
            layout: &layout,
            entries: &[
                buffer_entry(0, &headers),
                buffer_entry(1, &samples),
                buffer_entry(2, &lut),
                buffer_entry(3, &pages[0]),
                buffer_entry(4, &pages[1]),
                buffer_entry(5, &pages[2]),
                buffer_entry(6, &pages[3]),
                buffer_entry(7, &output),
                buffer_entry(8, &uniform),
            ],
        });
        let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("dvr page shader"), source: wgpu::ShaderSource::Wgsl(
            "struct Params { width:u32,height:u32,lut_len:u32,min_bits:u32,max_bits:u32,reference_bits:u32, }; @group(0) @binding(0) var<storage,read> headers:array<u32>; @group(0) @binding(1) var<storage,read> samples:array<u32>; @group(0) @binding(2) var<storage,read> lut:array<u32>; @group(0) @binding(3) var<storage,read> page0:array<u32>; @group(0) @binding(4) var<storage,read> page1:array<u32>; @group(0) @binding(5) var<storage,read> page2:array<u32>; @group(0) @binding(6) var<storage,read> page3:array<u32>; @group(0) @binding(7) var<storage,read_write> out:array<u32>; @group(0) @binding(8) var<uniform> p:Params; fn byte(v:u32,shift:u32)->f32{return f32((v>>shift)&255u)/255.0;} fn corrected(opacity:f32,exponent:f32)->f32{let base=1.0-opacity;if(base<=0.0){return 1.0;}return 1.0-pow(base,exponent);} fn scalar(page:u32,word:u32)->u32{if(page==0u){return page0[word];}if(page==1u){return page1[word];}if(page==2u){return page2[word];}return page3[word];} @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){let pixel=id.x;let pixels=p.width*p.height;if(pixel>=pixels){return;}let header=pixel*10u;let offset=headers[header+8u];let count=headers[header+9u];let lo=bitcast<f32>(p.min_bits);let hi=bitcast<f32>(p.max_bits);var color=vec4<f32>(0.0);var first=bitcast<f32>(0x7f800000u);var has_first=false;for(var i=0u;i<count;i=i+1u){let s=(offset+i)*4u;let value=f32(scalar(samples[s],samples[s+1u]));let distance=bitcast<f32>(samples[s+2u]);let step=bitcast<f32>(samples[s+3u]);let normalized=max(0.0,(value-lo)/(hi-lo));let index=min(u32(normalized*f32(p.lut_len)),p.lut_len-1u);let packed=lut[index];let alpha=corrected(byte(packed,24u),step/bitcast<f32>(p.reference_bits));if(!has_first&&alpha>0.0){first=distance;has_first=true;}let remaining=1.0-color.a;color=vec4<f32>(color.rgb+alpha*remaining*vec3<f32>(byte(packed,0u),byte(packed,8u),byte(packed,16u)),color.a+alpha*remaining);if(color.a>=0.95){color=vec4<f32>(color.rgb,1.0);break;}}let r=u32(color.r*255.0);let g=u32(color.g*255.0);let b=u32(color.b*255.0);let a=u32(color.a*255.0);out[pixel]=r|(g<<8u)|(b<<16u)|(a<<24u);out[pixels+pixel]=bitcast<u32>(first);}".into(),
        )});
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("dvr page pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("dvr page pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dvr page readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                u32::try_from(pixels.div_ceil(64))
                    .map_err(|_| "portable DVR dispatch overflows u32")?,
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
        self.queue.submit([encoder.finish()]);
        let values = self.read_words(&readback, output_words)?;
        let rgba = values[..pixels]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let depth = values[pixels..]
            .iter()
            .copied()
            .map(f32::from_bits)
            .collect();
        PortableFrameAttachments::new(width, height, rgba, depth).ok_or_else(|| {
            "portable DVR page dispatch produced invalid paired attachments".to_owned()
        })
    }

    /// Extract an orthogonal slice directly from up to four ordered scalar pages. The binding
    /// count is static; page lengths in the uniform select the physical page without a bindless
    /// descriptor or a device address.
    pub fn record_orthogonal_slice_pages(
        &self,
        layout: &PortableOrthogonalSliceLayout,
        pages: &[PortableTensorPage],
    ) -> Result<Vec<u32>, String> {
        if layout.slice_page_words(pages).is_none() {
            return Err("portable slice pages do not satisfy the bounded layout".into());
        }
        let mut page_words = pages
            .iter()
            .map(|page| page.words().to_vec())
            .collect::<Vec<_>>();
        let page_lengths = page_words
            .iter()
            .map(|page| u32::try_from(page.len()).map_err(|_| "portable slice page is too large"))
            .collect::<Result<Vec<_>, _>>()?;
        page_words.resize_with(4, Vec::new);
        let page_lengths: [u32; 4] = page_lengths
            .into_iter()
            .chain(std::iter::repeat(0))
            .take(4)
            .collect::<Vec<_>>()
            .try_into()
            .expect("four static page lengths");
        let buffers = page_words
            .iter()
            .enumerate()
            .map(|(index, words)| {
                self.word_storage_buffer(&format!("slice scalar page {index}"), words, false)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let output_words = layout.output_words();
        let output_bytes = u64::try_from(
            output_words
                .checked_mul(4)
                .ok_or("portable slice output overflows")?,
        )
        .map_err(|_| "portable slice output is too large")?;
        let output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slice page output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut params = [0_u32; 16];
        params[..9].copy_from_slice(&layout.uniform_words());
        params[9..13].copy_from_slice(&page_lengths);
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slice page parameters"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&uniform, 0, &words_to_bytes(&params));
        let bind_layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("slice page layout"),
                entries: &[
                    layout_entry(0, true),
                    layout_entry(1, true),
                    layout_entry(2, true),
                    layout_entry(3, true),
                    layout_entry(4, false),
                    uniform_layout_entry(5),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("slice page group"),
            layout: &bind_layout,
            entries: &[
                buffer_entry(0, &buffers[0]),
                buffer_entry(1, &buffers[1]),
                buffer_entry(2, &buffers[2]),
                buffer_entry(3, &buffers[3]),
                buffer_entry(4, &output),
                buffer_entry(5, &uniform),
            ],
        });
        let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("slice page shader"), source: wgpu::ShaderSource::Wgsl(
                format!("struct Params {{ d0:u32,d1:u32,d2:u32,axis:u32,slice:u32,logical_v:u32,logical_h:u32,memory_v:u32,memory_h:u32,p0:u32,p1:u32,p2:u32,p3:u32, }}; @group(0) @binding(0) var<storage,read> page0:array<u32>; @group(0) @binding(1) var<storage,read> page1:array<u32>; @group(0) @binding(2) var<storage,read> page2:array<u32>; @group(0) @binding(3) var<storage,read> page3:array<u32>; @group(0) @binding(4) var<storage,read_write> dst:array<u32>; @group(0) @binding(5) var<uniform> p:Params; fn scalar(index:u32)->u32{{if(index<p.p0){{return page0[index];}}let i1=index-p.p0;if(i1<p.p1){{return page1[i1];}}let i2=i1-p.p1;if(i2<p.p2){{return page2[i2];}}return page3[i2-p.p2];}} @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){{if(id.x<{}u){{let h=id.x%p.memory_h;let v=id.x/p.memory_h;if(v>=p.logical_v || h>=p.logical_h){{dst[id.x]=0u;return;}}var z=0u;var y=0u;var x=0u;if(p.axis==0u){{z=p.slice;y=v;x=h;}}else if(p.axis==1u){{z=v;y=p.slice;x=h;}}else{{z=v;y=h;x=p.slice;}}dst[id.x]=scalar((z*p.d1+y)*p.d2+x);}}}}", output_words).into(),
            ),
        });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("slice page pipeline layout"),
                bind_group_layouts: &[Some(&bind_layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("slice page pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("slice page readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(
                u32::try_from(output_words.div_ceil(64))
                    .map_err(|_| "portable slice dispatch overflows u32")?,
                1,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
        self.queue.submit([encoder.finish()]);
        self.read_words(&readback, output_words)
    }

    fn word_storage_buffer(
        &self,
        label: &str,
        words: &[u32],
        writable: bool,
    ) -> Result<wgpu::Buffer, String> {
        let byte_len = u64::try_from(
            words
                .len()
                .max(1)
                .checked_mul(4)
                .ok_or_else(|| "portable DVR storage buffer overflows")?,
        )
        .map_err(|_| "portable DVR storage buffer is too large")?;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | if writable {
                    wgpu::BufferUsages::COPY_SRC
                } else {
                    wgpu::BufferUsages::empty()
                },
            mapped_at_creation: false,
        });
        if !words.is_empty() {
            self.queue.write_buffer(&buffer, 0, &words_to_bytes(words));
        }
        Ok(buffer)
    }

    fn read_words(&self, readback: &wgpu::Buffer, words: usize) -> Result<Vec<u32>, String> {
        let (sender, receiver) = mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| error.to_string())?;
        receiver
            .recv()
            .map_err(|error| error.to_string())?
            .map_err(|error| error.to_string())?;
        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .map_err(|error| error.to_string())?;
        let values = mapped
            .as_chunks::<4>()
            .0
            .iter()
            .take(words)
            .map(|word| u32::from_ne_bytes(*word))
            .collect();
        drop(mapped);
        readback.unmap();
        Ok(values)
    }

    /// Record a core-owned bounded operator request. This is the API that the Palace task
    /// scheduler will call once it can select a portable device instead of `DeviceContext`.
    pub fn record(
        &self,
        request: PortableOperatorRequest,
        input: &[u32],
    ) -> Result<Vec<u32>, String> {
        if input.len() != request.input_words() {
            return Err("portable operator input word count is invalid".into());
        }
        let (label, shader_source, workgroups) = match request.kind() {
            PortableOperatorKind::RechunkTwoRows => ("rechunk", "@group(0) @binding(0) var<storage,read> src:array<u32>; @group(0) @binding(1) var<storage,read_write> dst:array<u32>; @compute @workgroup_size(4) fn main(@builtin(global_invocation_id) id:vec3u){if(id.x<4u){let x=id.x%2u;let y=id.x/2u;dst[id.x]=src[y+2u*x];}}".to_owned(), 1),
            PortableOperatorKind::RechunkNd => (
                "rechunk-nd",
                format!("struct Params {{ rank:u32, input0:u32, input1:u32, input2:u32, begin0:u32, begin1:u32, begin2:u32, output0:u32, output1:u32, output2:u32, memory0:u32, memory1:u32, memory2:u32, padding0:u32, padding1:u32, padding2:u32, }}; @group(0) @binding(0) var<storage,read> src:array<u32>; @group(0) @binding(1) var<storage,read_write> dst:array<u32>; @group(0) @binding(2) var<uniform> params:Params; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){{if(id.x<{}u){{var remaining=id.x;var input_index=0u;var stride=1u;var valid=true;if(params.rank>=3u){{let coordinate=remaining%params.memory2;remaining=remaining/params.memory2;valid=valid&&(coordinate<params.output2);input_index=input_index+(params.begin2+coordinate)*stride;stride=stride*params.input2;}}if(params.rank>=2u){{let coordinate=remaining%params.memory1;remaining=remaining/params.memory1;valid=valid&&(coordinate<params.output1);input_index=input_index+(params.begin1+coordinate)*stride;stride=stride*params.input1;}}let coordinate=remaining%params.memory0;valid=valid&&(coordinate<params.output0);input_index=input_index+(params.begin0+coordinate)*stride;if(valid){{dst[id.x]=src[input_index];}}else{{dst[id.x]=0u;}}}}}}", request.output_words()),
                u32::try_from(request.output_words().div_ceil(64)).map_err(|_| "portable rechunk dispatch overflows u32")?,
            ),
            PortableOperatorKind::SliceOrthogonal => (
                "slice-orthogonal",
                format!("struct Params {{ d0:u32,d1:u32,d2:u32,axis:u32,slice:u32,logical_v:u32,logical_h:u32,memory_v:u32,memory_h:u32, }}; @group(0) @binding(0) var<storage,read> src:array<u32>; @group(0) @binding(1) var<storage,read_write> dst:array<u32>; @group(0) @binding(2) var<uniform> p:Params; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){{if(id.x<{}u){{let h=id.x%p.memory_h;let v=id.x/p.memory_h;if(v>=p.logical_v || h>=p.logical_h){{dst[id.x]=0u;return;}}var z=0u;var y=0u;var x=0u;if(p.axis==0u){{z=p.slice;y=v;x=h;}}else if(p.axis==1u){{z=v;y=p.slice;x=h;}}else{{z=v;y=h;x=p.slice;}}dst[id.x]=src[(z*p.d1+y)*p.d2+x];}}}}", request.output_words()),
                u32::try_from(request.output_words().div_ceil(64)).map_err(|_| "portable slice dispatch overflows u32")?,
            ),
            PortableOperatorKind::ResampleNearest2x => ("resample", "@group(0) @binding(0) var<storage,read> src:array<u32>; @group(0) @binding(1) var<storage,read_write> dst:array<u32>; @compute @workgroup_size(2) fn main(@builtin(global_invocation_id) id:vec3u){if(id.x<2u){dst[id.x]=src[id.x*2u];}}".to_owned(), 1),
            PortableOperatorKind::ResampleNearest1d => (
                "resample-1d",
                format!("@group(0) @binding(0) var<storage,read> src:array<u32>; @group(0) @binding(1) var<storage,read_write> dst:array<u32>; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){{if(id.x<{}u){{dst[id.x]=src[(id.x*{}u)/{}u];}}}}", request.output_words(), request.input_words(), request.output_words()),
                u32::try_from(request.output_words().div_ceil(64)).map_err(|_| "portable resample dispatch overflows u32")?,
            ),
            // The transform-compatible resample. The uniform is the layout's 36 words read as nine
            // `vec4<u32>`; the rules — translation first then axis terms in order, `floor(p + 0.5)`,
            // clamp for Repeat and zero for Pad0 — are the CPU oracle's, in the same `f32` order.
            PortableOperatorKind::ResampleAffineNd => (
                "resample-affine-nd",
                format!(concat!(
                    "struct Params {{ w: array<vec4<u32>, 9>, }}; ",
                    "@group(0) @binding(0) var<storage,read> src:array<u32>; ",
                    "@group(0) @binding(1) var<storage,read_write> dst:array<u32>; ",
                    "@group(0) @binding(2) var<uniform> p:Params; ",
                    "fn word(i:u32)->u32 {{ return p.w[i/4u][i%4u]; }} ",
                    "fn coef(i:u32)->f32 {{ return bitcast<f32>(word(17u+i)); }} ",
                    "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {{ ",
                    "if(id.x>={}u) {{ return; }} ",
                    "let rank=word(0u); var r=id.x; var g=array<f32,3>(0.0,0.0,0.0); ",
                    "for(var k:i32=i32(rank)-1; k>=0; k=k-1) {{ let ku=u32(k); let mem=word(13u+ku); let c=r%mem; r=r/mem; ",
                    "if(c>=word(10u+ku)) {{ dst[id.x]=0u; return; }} g[ku]=f32(word(7u+ku)+c); }} ",
                    "var index=0u; var stride=1u; ",
                    "for(var k:i32=i32(rank)-1; k>=0; k=k-1) {{ let ku=u32(k); var pos=coef(ku*4u+3u); ",
                    "for(var j=0u; j<rank; j=j+1u) {{ pos=pos+coef(ku*4u+j)*g[j]; }} ",
                    "let rounded=floor(pos+0.5); let extent=f32(word(1u+ku)); var coordinate=rounded; ",
                    "if(word(16u)==0u) {{ coordinate=clamp(rounded, 0.0, extent-1.0); }} ",
                    "else if(rounded<0.0 || rounded>=extent) {{ dst[id.x]=0u; return; }} ",
                    "index=index+u32(coordinate)*stride; stride=stride*word(1u+ku); }} ",
                    "dst[id.x]=src[index]; }}",
                ), request.output_words()),
                u32::try_from(request.output_words().div_ceil(64)).map_err(|_| "portable affine resample dispatch overflows u32")?,
            ),
            PortableOperatorKind::ResampleNearestNd => (
                "resample-nd",
                format!("struct Params {{ rank:u32,input0:u32,input1:u32,input2:u32,output0:u32,output1:u32,output2:u32,begin0:u32,begin1:u32,begin2:u32,logical0:u32,logical1:u32,logical2:u32,memory0:u32,memory1:u32,memory2:u32, }}; @group(0) @binding(0) var<storage,read> src:array<u32>; @group(0) @binding(1) var<storage,read_write> dst:array<u32>; @group(0) @binding(2) var<uniform> params:Params; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){{if(id.x<{}u){{var r=id.x;var index=0u;var stride=1u;var valid=true;if(params.rank>=3u){{let c=r%params.memory2;r=r/params.memory2;valid=valid&&(c<params.logical2);index=index+((params.begin2+c)*params.input2/params.output2)*stride;stride=stride*params.input2;}}if(params.rank>=2u){{let c=r%params.memory1;r=r/params.memory1;valid=valid&&(c<params.logical1);index=index+((params.begin1+c)*params.input1/params.output1)*stride;stride=stride*params.input1;}}let c=r%params.memory0;valid=valid&&(c<params.logical0);index=index+((params.begin0+c)*params.input0/params.output0)*stride;if(valid){{dst[id.x]=src[index];}}else{{dst[id.x]=0u;}}}}}}", request.output_words()),
                u32::try_from(request.output_words().div_ceil(64)).map_err(|_| "portable resample dispatch overflows u32")?,
            ),
        };
        let mut residency =
            WgpuPageResidency::new(2).ok_or_else(|| format!("{label} residency has no pages"))?;
        let mut tracker = WgpuSubmissionTracker::default();
        residency
            .admit(request.source_owner(), 1, &tracker)
            .zip(residency.admit(request.destination_owner(), 1, &tracker))
            .ok_or_else(|| format!("{label} could not reserve source and destination pages"))?;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let source = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label} source")),
            size: PAGE_BYTES,
            usage,
            mapped_at_creation: false,
        });
        let destination = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label} destination")),
            size: PAGE_BYTES,
            usage: usage | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let byte_len = u64::try_from(
            request
                .output_words()
                .checked_mul(4)
                .ok_or_else(|| format!("{label} output overflows"))?,
        )
        .map_err(|_| format!("{label} output is too large"))?;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label} readback")),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&source, 0, &words_to_bytes(input));
        let mut uniform_words = vec![0_u32; 16];
        if let Some(words) = request.resample_uniform_words() {
            uniform_words[..words.len()].copy_from_slice(&words);
        }
        if let Some(words) = request.rechunk_uniform_words() {
            uniform_words[..words.len()].copy_from_slice(&words);
        }
        if let Some(words) = request.affine_uniform_words() {
            uniform_words = words.to_vec();
        }
        let uniform_bytes = words_to_bytes(&uniform_words);
        let uniform = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label} uniform")),
            size: u64::try_from(uniform_bytes.len()).expect("fixed portable uniform size"),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&uniform, 0, &uniform_bytes);
        let layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&format!("{label} layout")),
                entries: &[
                    layout_entry(0, true),
                    layout_entry(1, false),
                    uniform_layout_entry(2),
                ],
            });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label} group")),
            layout: &layout,
            entries: &[
                buffer_entry(0, &source),
                buffer_entry(1, &destination),
                buffer_entry(2, &uniform),
            ],
        });
        let shader = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("{label} shader")),
                source: wgpu::ShaderSource::Wgsl(shader_source.into()),
            });
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{label} pipeline layout")),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{label} pipeline")),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&destination, 0, &readback, 0, byte_len);
        self.queue.submit([encoder.finish()]);
        let epoch = tracker
            .submit()
            .ok_or_else(|| format!("{label} submission epoch exhausted"))?;
        if !residency.retire(request.source_owner(), epoch)
            || !residency.retire(request.destination_owner(), epoch)
        {
            return Err(format!("{label} residency lost a work-item lease"));
        }
        let (sender, receiver) = mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).unwrap()
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| error.to_string())?;
        if !tracker.mark_completed(epoch)
            || residency
                .admit(request.destination_owner() + 1, 2, &tracker)
                .map(|lease| lease.first_page())
                != Some(0)
        {
            return Err(format!(
                "{label} residency did not reclaim completed work pages"
            ));
        }
        receiver
            .recv()
            .map_err(|error| error.to_string())?
            .map_err(|error| error.to_string())?;
        let mapped = readback
            .slice(..)
            .get_mapped_range()
            .map_err(|error| error.to_string())?;
        let (words, remainder) = mapped.as_chunks::<4>();
        debug_assert!(remainder.is_empty());
        let values = words.iter().map(|word| u32::from_ne_bytes(*word)).collect();
        drop(mapped);
        readback.unmap();
        Ok(values)
    }

    /// Record an owner-tagged portable tensor page and return the request's destination page.
    pub fn record_page(
        &self,
        request: PortableOperatorRequest,
        input: PortableTensorPage,
    ) -> Result<PortableTensorPage, String> {
        <Self as PortableOperatorRecorder>::record_portable_page(self, request, input)
    }
}

impl PortableOperatorRecorder for WgpuOperatorRecorder<'_> {
    fn record_portable_operator(
        &self,
        request: PortableOperatorRequest,
        input: &[u32],
    ) -> Result<Vec<u32>, String> {
        self.record(request, input)
    }

    fn record_portable_dvr_page_frame(
        &self,
        transfer: &PortableTransferFunction,
        input: &PortableDvrPageFrameInput,
        opacity_reference: f32,
    ) -> Result<PortableFrameAttachments, String> {
        self.record_dvr_page_frame(transfer, input, opacity_reference)
    }

    fn record_portable_dvr_scene_frame(
        &self,
        input: &PortableDvrSceneFrameInput,
    ) -> Result<PortableFrameAttachments, String> {
        self.record_dvr_scene_frame(input)
    }

    fn record_portable_annotation_composite(
        &self,
        input: &PortableAnnotationCompositeInput,
    ) -> Result<PortableFrameAttachments, String> {
        self.record_annotation_composite(input)
    }
}

/// Names the first diverging pixel, and decodes the shader trace, so a scene-DVR mismatch on an
/// unvalidated adapter identifies the failing decode step rather than only reporting that the
/// frame is wrong.
pub fn scene_divergence_report(
    rendered: &PortableFrameAttachments,
    expected: &PortableFrameAttachments,
    trace: &[u32],
) -> String {
    let decoded = SCENE_TRACE_LABELS
        .iter()
        .zip(trace)
        .map(|(label, word)| format!("{label}={word} ({})", f32::from_bits(*word)))
        .collect::<Vec<_>>()
        .join(", ");
    let pixels = expected.first_opacity_distance.len();
    for pixel in 0..pixels {
        let actual_rgba = &rendered.rgba[pixel * 4..pixel * 4 + 4];
        let expected_rgba = &expected.rgba[pixel * 4..pixel * 4 + 4];
        let actual_depth = rendered.first_opacity_distance[pixel];
        let expected_depth = expected.first_opacity_distance[pixel];
        if actual_rgba != expected_rgba || actual_depth.to_bits() != expected_depth.to_bits() {
            return format!(
                "portable scene DVR WGPU output diverges from the CPU oracle at pixel {pixel}: \
                 WGPU rgba {actual_rgba:?} depth {actual_depth} versus CPU rgba {expected_rgba:?} \
                 depth {expected_depth}; pixel zero trace: {decoded}"
            );
        }
    }
    "portable scene DVR WGPU output diverges from the CPU oracle in attachment shape".to_owned()
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_ne_bytes()).collect()
}
fn layout_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn uniform_layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
fn buffer_entry<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// Readback form of one demand-resident voxel resolution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortableChunkedResolution {
    OutsideLevel,
    Resident { page: u32, word: u32 },
    Missing { key: u32 },
}

/// Mirrors `PortableChunkedChannel::resolve`, and records a miss through the same probing rule as
/// `REQUEST_TABLE_SHADER`.  The intra-chunk stride is the chunk's clipped logical extent, which is
/// what `PortableChunkPlan` sized it by; a nominal-shape stride would read a neighbour's scalars
/// at every level whose dimensions are not an exact multiple of the chunk shape.
const CHUNKED_RESOLVE_SHADER: &str = r#"
@group(0) @binding(0) var<storage,read> page_table:array<u32>;
@group(0) @binding(1) var<storage,read_write> requests:array<atomic<u32>>;
@group(0) @binding(2) var<storage,read> voxels:array<u32>;
@group(0) @binding(3) var<storage,read_write> output:array<u32>;
struct Params {
  dim_x:u32, dim_y:u32, dim_z:u32,
  chunk_x:u32, chunk_y:u32, chunk_z:u32,
  count_x:u32, count_y:u32,
  level:u32, page_capacity:u32, page_probes:u32,
  request_capacity:u32, request_probes:u32, voxel_count:u32, _pad0:u32, _pad1:u32,
};
@group(0) @binding(4) var<uniform> p:Params;
const EMPTY:u32 = 0xffffffffu;
const OUTSIDE:u32 = 0u;
const RESIDENT:u32 = 1u;
const MISSING:u32 = 2u;
const WORD_BITS:u32 = 24u;
const MAX_WORD:u32 = 0x00ffffffu;
fn feedback_hash(value:u32)->u32 {
  var word=value;
  word = word ^ (word >> 16u);
  word = word * 0x7feb352du;
  word = word ^ (word >> 15u);
  word = word * 0x846ca68bu;
  return word ^ (word >> 16u);
}
fn record_request(key:u32) {
  let first=feedback_hash(key) % p.request_capacity;
  let probes=min(p.request_probes, p.request_capacity);
  for(var probe=0u; probe<probes; probe=probe+1u) {
    let slot=(first+probe) % p.request_capacity;
    for(var attempt=0u; attempt<4u; attempt=attempt+1u) {
      let observed=atomicLoad(&requests[slot]);
      if(observed==key) { return; }
      if(observed!=EMPTY) { break; }
      let result=atomicCompareExchangeWeak(&requests[slot], EMPTY, key);
      if(result.exchanged) { return; }
      if(result.old_value==key) { return; }
      if(result.old_value!=EMPTY) { break; }
    }
  }
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let index=id.x; if(index>=p.voxel_count){return;}
  let base=index*3u;
  let voxel=vec3u(voxels[base], voxels[base+1u], voxels[base+2u]);
  let out=index*4u;
  let dims=vec3u(p.dim_x, p.dim_y, p.dim_z);
  if(voxel.x>=dims.x || voxel.y>=dims.y || voxel.z>=dims.z) {
    output[out]=OUTSIDE; output[out+1u]=0u; output[out+2u]=0u; output[out+3u]=0u;
    return;
  }
  let shape=vec3u(p.chunk_x, p.chunk_y, p.chunk_z);
  let coordinate=voxel/shape;
  let chunk_index=coordinate.x + p.count_x*(coordinate.y + p.count_y*coordinate.z);
  let origin=coordinate*shape;
  let logical=min(shape, dims-origin);
  let local=voxel-origin;
  let offset=local.x + logical.x*(local.y + logical.y*local.z);
  let key=(p.level << WORD_BITS) | chunk_index;
  let first=feedback_hash(key) % p.page_capacity;
  let probes=min(p.page_probes, p.page_capacity);
  var found=false; var packed=0u;
  for(var probe=0u; probe<probes; probe=probe+1u) {
    let slot=(first+probe) % p.page_capacity;
    let entry=page_table[slot];
    if(entry==key) { found=true; packed=page_table[p.page_capacity+slot]; break; }
    if(entry==EMPTY) { break; }
  }
  if(found) {
    output[out]=RESIDENT;
    output[out+1u]=packed >> WORD_BITS;
    output[out+2u]=(packed & MAX_WORD) + offset;
    output[out+3u]=key;
  } else {
    record_request(key);
    output[out]=MISSING; output[out+1u]=0u; output[out+2u]=0u; output[out+3u]=key;
  }
}
"#;

/// Mirrors `PortableFeedbackTable::insert` without 64-bit atomics.
///
/// The bounded inner retry is deliberate: WGSL's compare-exchange is the *weak* form and may fail
/// spuriously, and advancing the probe on a spurious failure would make the shader lossier than
/// the host oracle. A failure that reports a real occupant advances the probe, exactly as the
/// sequential rule would on finding that slot taken.
const REQUEST_TABLE_SHADER: &str = r#"
@group(0) @binding(0) var<storage,read_write> requests:array<atomic<u32>>;
@group(0) @binding(1) var<storage,read> keys:array<u32>;
@group(0) @binding(2) var<storage,read_write> outcomes:array<u32>;
struct Params { capacity:u32, max_probes:u32, key_count:u32, _pad0:u32, };
@group(0) @binding(3) var<uniform> p:Params;
const EMPTY:u32 = 0xffffffffu;
const INSERTED:u32 = 0u;
const ALREADY_PRESENT:u32 = 1u;
const DROPPED:u32 = 2u;
fn feedback_hash(value:u32)->u32 {
  var word=value;
  word = word ^ (word >> 16u);
  word = word * 0x7feb352du;
  word = word ^ (word >> 15u);
  word = word * 0x846ca68bu;
  return word ^ (word >> 16u);
}
fn record_request(key:u32)->u32 {
  let first=feedback_hash(key) % p.capacity;
  let probes=min(p.max_probes, p.capacity);
  for(var probe=0u; probe<probes; probe=probe+1u) {
    let slot=(first+probe) % p.capacity;
    for(var attempt=0u; attempt<4u; attempt=attempt+1u) {
      let observed=atomicLoad(&requests[slot]);
      if(observed==key) { return ALREADY_PRESENT; }
      if(observed!=EMPTY) { break; }
      let result=atomicCompareExchangeWeak(&requests[slot], EMPTY, key);
      if(result.exchanged) { return INSERTED; }
      if(result.old_value==key) { return ALREADY_PRESENT; }
      if(result.old_value!=EMPTY) { break; }
    }
  }
  return DROPPED;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let index=id.x; if(index>=p.key_count){return;}
  outcomes[index]=record_request(keys[index]);
}
"#;

/// Mirrors `PortablePageTable::lookup`, including `feedback_hash` and the probe-stop rules.  The
/// found flag is a separate word so an absent key is never confused with page zero, word zero.
const PAGE_TABLE_LOOKUP_SHADER: &str = r#"
@group(0) @binding(0) var<storage,read> page_table:array<u32>;
@group(0) @binding(1) var<storage,read> queries:array<u32>;
@group(0) @binding(2) var<storage,read_write> output:array<u32>;
struct Params { capacity:u32, max_probes:u32, query_count:u32, _pad0:u32, };
@group(0) @binding(3) var<uniform> p:Params;
const EMPTY:u32 = 0xffffffffu;
fn feedback_hash(value:u32)->u32 {
  var word=value;
  word = word ^ (word >> 16u);
  word = word * 0x7feb352du;
  word = word ^ (word >> 15u);
  word = word * 0x846ca68bu;
  return word ^ (word >> 16u);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let query=id.x; if(query>=p.query_count){return;}
  let key=queries[query];
  let first=feedback_hash(key) % p.capacity;
  let probes=min(p.max_probes, p.capacity);
  var found=0u; var packed=0u;
  for(var probe=0u; probe<probes; probe=probe+1u) {
    let slot=(first+probe) % p.capacity;
    let entry=page_table[slot];
    if(entry==key) { found=1u; packed=page_table[p.capacity+slot]; break; }
    if(entry==EMPTY) { break; }
  }
  output[query*2u]=found;
  output[query*2u+1u]=packed;
}
"#;

/// Mirrors `PortableAnnotationCompositeInput::composite_cpu`.  The coverage and distance rules
/// are the meaning of the thirteen-word record, so they are kept literally identical to the
/// oracle; only the nearest covering primitive that passes the volume depth test is written.
const ANNOTATION_COMPOSITE_SHADER: &str = r#"
@group(0) @binding(0) var<storage,read> rgba:array<u32>;
@group(0) @binding(1) var<storage,read> first_opacity:array<u32>;
@group(0) @binding(2) var<storage,read> records:array<u32>;
@group(0) @binding(3) var<storage,read_write> output:array<u32>;
struct Params { width:u32, height:u32, primitive_count:u32, _pad0:u32, };
@group(0) @binding(4) var<uniform> p:Params;
fn cross2(from_point:vec2f, to_point:vec2f, at:vec2f)->f32 {
  return (at.x-from_point.x)*(to_point.y-from_point.y)-(at.y-from_point.y)*(to_point.x-from_point.x);
}
struct Coverage { covered:bool, distance:f32, colour:u32 };
fn coverage(base:u32, pixel:vec2f)->Coverage {
  let kind=records[base];
  let colour=records[base+2u] & 0x00ffffffu;
  let radius=bitcast<f32>(records[base+3u]);
  let a=vec2f(bitcast<f32>(records[base+4u]),bitcast<f32>(records[base+5u]));
  let ad=bitcast<f32>(records[base+6u]);
  if(kind==1u){ return Coverage(distance(pixel,a)<=radius, ad, colour); }
  let b=vec2f(bitcast<f32>(records[base+7u]),bitcast<f32>(records[base+8u]));
  let bd=bitcast<f32>(records[base+9u]);
  if(kind==2u){
    let along=b-a; let length_squared=dot(along,along);
    if(length_squared==0.0){ return Coverage(distance(pixel,a)<=radius, ad, colour); }
    let t=clamp(dot(pixel-a,along)/length_squared,0.0,1.0);
    return Coverage(distance(pixel,a+t*along)<=radius, ad+t*(bd-ad), colour);
  }
  if(kind==3u){
    let c=vec2f(bitcast<f32>(records[base+10u]),bitcast<f32>(records[base+11u]));
    let cd=bitcast<f32>(records[base+12u]);
    let ab=cross2(a,b,pixel); let bc=cross2(b,c,pixel); let ca=cross2(c,a,pixel);
    let covered=(ab>=0.0&&bc>=0.0&&ca>=0.0)||(ab<=0.0&&bc<=0.0&&ca<=0.0);
    let denominator=cross2(a,b,c);
    if(!covered || abs(denominator)<=0.000001){ return Coverage(false, 0.0, colour); }
    let b_weight=cross2(a,c,pixel)/(-denominator);
    let c_weight=ab/denominator;
    return Coverage(true, ad+b_weight*(bd-ad)+c_weight*(cd-ad), colour);
  }
  return Coverage(false, 0.0, colour);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let index=id.x; let pixels=p.width*p.height; if(index>=pixels){return;}
  let limit=bitcast<f32>(first_opacity[index]);
  let pixel=vec2f(f32(index % p.width), f32(index / p.width));
  var has_best=false; var best=0.0; var best_colour=0u;
  for(var primitive=0u; primitive<p.primitive_count; primitive=primitive+1u) {
    let hit=coverage(primitive*13u, pixel);
    if(hit.covered && hit.distance<=limit) {
      if(!has_best || hit.distance<best) { has_best=true; best=hit.distance; best_colour=hit.colour; }
    }
  }
  var word=rgba[index];
  if(has_best) {
    let r=(best_colour>>16u)&255u; let g=(best_colour>>8u)&255u; let b=best_colour&255u;
    word = r | (g<<8u) | (b<<16u) | (255u<<24u);
  }
  output[index]=word;
}
"#;

/// Words written by the scene shader's single-invocation trace.  The trace is produced by the
/// production shader itself so a diagnostic can never describe a different kernel than the one
/// that rendered the frame.
pub const SCENE_TRACE_WORDS: usize = 28;

/// Names each traced word so a divergence report reads as decoded state rather than raw indices.
const SCENE_TRACE_LABELS: [&str; SCENE_TRACE_WORDS] = [
    "steps",
    "origin_x_bits",
    "direction_z_bits",
    "near_bits",
    "far_bits",
    "step_size_bits",
    "layer_count",
    "layer_word_count",
    "lut_word_base",
    "steps_executed",
    "aabb_hits",
    "first_hit_step",
    "first_hit_record_base",
    "first_hit_dim_x",
    "first_hit_linear",
    "first_hit_scalar",
    "first_hit_lut_offset",
    "first_hit_lut_count",
    "first_hit_lut_index",
    "first_hit_packed",
    "first_hit_alpha_bits",
    "colour_r_bits",
    "colour_a_bits",
    "first_opacity_bits",
    "hit1_alpha_bits",
    "hit2_alpha_bits",
    "first_hit_layer_alpha_bits",
    "first_hit_sample_alpha_bits",
];

/// Mirrors `PortableDvrSceneFrameInput::render_cpu`.  Records remain word-addressed so all four
/// scalar pages are statically bound and channel ownership never becomes a device address.
///
/// The final binding is a single-invocation trace of the decoded ray, channel record, scalar,
/// transfer lookup and composition state.  Only pixel zero writes it, so it costs one invocation
/// per frame and makes a data-handoff fault nameable instead of appearing as a transparent frame.
const SCENE_DVR_SHADER: &str = r#"
@group(0) @binding(0) var<storage,read> page0:array<u32>;
@group(0) @binding(1) var<storage,read> page1:array<u32>;
@group(0) @binding(2) var<storage,read> page2:array<u32>;
@group(0) @binding(3) var<storage,read> page3:array<u32>;
@group(0) @binding(4) var<storage,read> metadata:array<u32>;
@group(0) @binding(5) var<storage,read> rays:array<u32>;
@group(0) @binding(6) var<storage,read_write> output:array<u32>;
struct Params { width:u32, height:u32, layer_count:u32, channel_count:u32, page0_len:u32, page1_len:u32, page2_len:u32, page3_len:u32, step_bits:u32, layer_words:u32, lut_words:u32, page_capacity:u32, page_probes:u32, request_capacity:u32, request_probes:u32, opacity_reference_bits:u32, };
@group(0) @binding(7) var<uniform> p:Params;
// `wgpu::Limits::default()` allows eight storage buffers per compute stage, and this pass already
// used all eight. The residency map is therefore packed into the metadata buffer and the trace
// into the tail of the output buffer, leaving one slot for the atomic request table, which cannot
// share a read-only binding.
@group(0) @binding(8) var<storage,read_write> requests:array<atomic<u32>>;
const EMPTY:u32 = 0xffffffffu;
const LOCATION_WORD_BITS:u32 = 24u;
const LOCATION_MAX_WORD:u32 = 0x00ffffffu;
fn feedback_hash(value:u32)->u32 {
  var word=value;
  word = word ^ (word >> 16u);
  word = word * 0x7feb352du;
  word = word ^ (word >> 15u);
  word = word * 0x846ca68bu;
  return word ^ (word >> 16u);
}
fn record_request(key:u32) {
  let first=feedback_hash(key) % p.request_capacity;
  let probes=min(p.request_probes, p.request_capacity);
  for(var probe=0u; probe<probes; probe=probe+1u) {
    let slot=(first+probe) % p.request_capacity;
    for(var attempt=0u; attempt<4u; attempt=attempt+1u) {
      let observed=atomicLoad(&requests[slot]);
      if(observed==key) { return; }
      if(observed!=EMPTY) { break; }
      let result=atomicCompareExchangeWeak(&requests[slot], EMPTY, key);
      if(result.exchanged) { return; }
      if(result.old_value==key) { return; }
      if(result.old_value!=EMPTY) { break; }
    }
  }
}
fn byte(word:u32, shift:u32)->f32 { return f32((word >> shift) & 255u) / 255.0; }
// Beer-Lambert step correction.  A fully opaque classification makes the base exactly zero, where
// `pow` is undefined in SPIR-V/GLSL and returns NaN on at least one local driver while Rust's
// `powf` returns zero.  Branching on that case keeps GPU and CPU-oracle opacity identical.
fn step_corrected_alpha(opacity:f32, exponent:f32)->f32 {
  let base=1.0-opacity;
  if(base<=0.0){return 1.0;}
  return 1.0-pow(base,exponent);
}
// Metadata header: layer word count, absolute LUT base, absolute residency-map base, reserved.
fn scene_word(index:u32)->u32 { return metadata[4u+index]; }
fn page_table_word(index:u32)->u32 { return metadata[metadata[2u]+index]; }
fn page_word(page:u32, word:u32)->u32 { if(page==0u){return page0[word];} if(page==1u){return page1[word];} if(page==2u){return page2[word];} return page3[word]; }
fn page_len(page:u32)->u32 { if(page==0u){return p.page0_len;} if(page==1u){return p.page1_len;} if(page==2u){return p.page2_len;} return p.page3_len; }
fn channel_scalar(first:u32, count:u32, linear:u32)->u32 {
  var remaining=linear;
  for(var offset=0u; offset<count; offset=offset+1u) { let page=first+offset; let length=page_len(page); if(remaining<length) { return page_word(page, remaining); } remaining=remaining-length; }
  return 0u;
}
// Demand-resident fetch. Mirrors `PortableChunkedChannel::resolve`: the intra-chunk stride is the
// chunk's clipped logical extent, and the page-table ordinal is plan-relative so the channel's own
// first page is added back. A miss contributes nothing to this pass and records its key.
struct ResidentScalar { present:bool, value:u32 };
fn resident_scalar(base:u32, first:u32, voxel:vec3u, dims:vec3u)->ResidentScalar {
  let shape=vec3u(scene_word(base+16u), scene_word(base+17u), scene_word(base+18u));
  let level=scene_word(base+19u);
  let counts=vec3u(scene_word(base+20u), scene_word(base+21u), scene_word(base+22u));
  let coordinate=voxel/shape;
  let chunk_index=coordinate.x + counts.x*(coordinate.y + counts.y*coordinate.z);
  let origin=coordinate*shape;
  let logical=min(shape, dims-origin);
  let local=voxel-origin;
  let offset=local.x + logical.x*(local.y + logical.y*local.z);
  let key=(level << LOCATION_WORD_BITS) | chunk_index;
  let slot_base=feedback_hash(key) % p.page_capacity;
  let probes=min(p.page_probes, p.page_capacity);
  for(var probe=0u; probe<probes; probe=probe+1u) {
    let slot=(slot_base+probe) % p.page_capacity;
    let entry=page_table_word(slot);
    if(entry==key) {
      let packed=page_table_word(p.page_capacity+slot);
      let page=first + (packed >> LOCATION_WORD_BITS);
      return ResidentScalar(true, page_word(page, (packed & LOCATION_MAX_WORD) + offset));
    }
    if(entry==EMPTY) { break; }
  }
  record_request(key);
  return ResidentScalar(false, 0u);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u) {
  let pixel=id.x; let pixels=p.width*p.height; if(pixel>=pixels){return;}
  let traced=pixel==0u;
  let ray_base=pixel*8u;
  let origin=vec3f(bitcast<f32>(rays[ray_base]),bitcast<f32>(rays[ray_base+1u]),bitcast<f32>(rays[ray_base+2u]));
  let direction=vec3f(bitcast<f32>(rays[ray_base+3u]),bitcast<f32>(rays[ray_base+4u]),bitcast<f32>(rays[ray_base+5u]));
  let near=bitcast<f32>(rays[ray_base+6u]); let far=bitcast<f32>(rays[ray_base+7u]); let step_size=bitcast<f32>(p.step_bits);
  var colour=vec4f(0.0); var first=bitcast<f32>(0x7f800000u); var has_first=false;
  let steps=u32(ceil((far-near)/step_size));
  var executed=0u; var hits=0u;
  let trace_base=pixels*2u;
  if(traced) {
    output[trace_base]=steps; output[trace_base+1u]=rays[ray_base];
    output[trace_base+2u]=rays[ray_base+5u]; output[trace_base+3u]=rays[ray_base+6u];
    output[trace_base+4u]=rays[ray_base+7u]; output[trace_base+5u]=p.step_bits;
    output[trace_base+6u]=p.layer_count; output[trace_base+7u]=metadata[0u];
    output[trace_base+8u]=metadata[1u];
  }
  for(var step=0u; step<steps; step=step+1u) {
    let distance=near+(f32(step)+0.5)*step_size; if(distance>=far){break;}
    executed=executed+1u;
    let point=origin+direction*distance; var sample=vec4f(0.0);
    for(var layer_index=0u; layer_index<4u; layer_index=layer_index+1u) {
      if(layer_index<p.layer_count) {
      let layer_base=layer_index*2u; let channel_offset=scene_word(layer_base); let channel_count=scene_word(layer_base+1u); var layer_sample=vec4f(0.0);
      for(var local_channel=0u; local_channel<4u; local_channel=local_channel+1u) {
        if(local_channel<channel_count) {
        let base=metadata[0u]+(channel_offset+local_channel)*24u; let dims=vec3u(scene_word(base),scene_word(base+1u),scene_word(base+2u));
        let minimum=vec3f(bitcast<f32>(scene_word(base+5u)),bitcast<f32>(scene_word(base+6u)),bitcast<f32>(scene_word(base+7u)));
        let maximum=vec3f(bitcast<f32>(scene_word(base+8u)),bitcast<f32>(scene_word(base+9u)),bitcast<f32>(scene_word(base+10u)));
        if(point.x >= minimum.x && point.y >= minimum.y && point.z >= minimum.z && point.x < maximum.x && point.y < maximum.y && point.z < maximum.z) {
          let coordinate=vec3u(floor((point-minimum)/(maximum-minimum)*vec3f(dims)));
          let linear=coordinate.x+dims.x*(coordinate.y+dims.y*coordinate.z);
          var scalar=0u;
          if(scene_word(base+15u)==1u) {
            let resident=resident_scalar(base, scene_word(base+3u), coordinate, dims);
            if(!resident.present) { continue; }
            scalar=resident.value;
          } else {
            scalar=channel_scalar(scene_word(base+3u),scene_word(base+4u),linear);
          }
          let value=f32(scalar);
          let lut_offset=scene_word(base+11u); let lut_count=scene_word(base+12u);
          let lo=bitcast<f32>(scene_word(base+13u)); let hi=bitcast<f32>(scene_word(base+14u));
          let normalized=max(0.0,(value-lo)/(hi-lo));
          let index=min(u32(normalized*f32(lut_count)),lut_count-1u);
          let packed=metadata[metadata[1u]+lut_offset+index];
          let alpha=step_corrected_alpha(byte(packed,24u),step_size/bitcast<f32>(p.opacity_reference_bits)); let remaining=1.0-layer_sample.a;
          if(traced && hits==0u) {
            output[trace_base+11u]=step; output[trace_base+12u]=base; output[trace_base+13u]=dims.x; output[trace_base+14u]=linear;
            output[trace_base+15u]=u32(value); output[trace_base+16u]=lut_offset; output[trace_base+17u]=lut_count; output[trace_base+18u]=index;
            output[trace_base+19u]=packed; output[trace_base+20u]=bitcast<u32>(alpha);
          }
          if(traced && hits==1u){output[trace_base+24u]=bitcast<u32>(alpha);}
          if(traced && hits==2u){output[trace_base+25u]=bitcast<u32>(alpha);}
          hits=hits+1u;
          layer_sample=vec4f(layer_sample.rgb+remaining*alpha*vec3f(byte(packed,0u),byte(packed,8u),byte(packed,16u)),layer_sample.a+remaining*alpha);
        }
        }
      }
      if(traced && hits>0u && output[trace_base+26u]==0u){output[trace_base+26u]=bitcast<u32>(layer_sample.a);}
      let remaining=1.0-sample.a; sample=vec4f(sample.rgb+remaining*layer_sample.rgb,sample.a+remaining*layer_sample.a);
      }
    }
    if(traced && hits>0u && output[trace_base+27u]==0u){output[trace_base+27u]=bitcast<u32>(sample.a);}
    if(!has_first && sample.a>0.0){first=distance;has_first=true;}
    let remaining=1.0-colour.a; colour=vec4f(colour.rgb+remaining*sample.rgb,colour.a+remaining*sample.a);
    if(colour.a>=0.95){colour=vec4f(colour.rgb,1.0);break;}
  }
  output[pixel]=u32(colour.r*255.0)|(u32(colour.g*255.0)<<8u)|(u32(colour.b*255.0)<<16u)|(u32(colour.a*255.0)<<24u);
  output[pixels+pixel]=bitcast<u32>(first);
  if(traced) {
    output[trace_base+9u]=executed; output[trace_base+10u]=hits; output[trace_base+21u]=bitcast<u32>(colour.r);
    output[trace_base+22u]=bitcast<u32>(colour.a); output[trace_base+23u]=bitcast<u32>(first);
  }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use palace_core::gpu::{
        PortableChunkGrid, PortableChunkPlan, PortableChunkPlanOutcome, PortableDvrSceneChannel,
        PortableChunkedSample, PortableDvrSceneLayer, PortableDvrVolumeLevel,
        PortableDvrSceneGpuInput, PortableDvrSceneResidency, PortableFeedbackTable, PortablePageLocation, PortableRayInterval,
        PortableResidencyLoop, PortableResidencyStep, PortablePageTableInsert,
        PortableResidencyTag,
        ProjectedAnnotationPrimitive, portable_pixel_footprint, select_portable_level,
    };

    fn local_device() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .unwrap();
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap()
    }

    /// The host table exposes its keys, not its slots; this rebuilds a comparable word list.
    fn oracle_words(table: &PortableFeedbackTable) -> Vec<u32> {
        table.keys().map(PortableFeedbackKey::packed).collect()
    }

    fn recorded_keys(table: &[u32]) -> Vec<u32> {
        let mut keys = table
            .iter()
            .copied()
            .filter(|entry| *entry != u32::MAX)
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn ordered_scene_dvr_dispatch_matches_cpu_oracle_for_channels_and_layers() {
        let level = |owner, bounds: [f32; 2]| {
            PortableDvrVolumeLevel::new(
                [1, 1, 1],
                [bounds[0], 0.0, 0.0],
                [bounds[1], 1.0, 1.0],
                vec![PortableTensorPage::new(owner, vec![1]).unwrap()],
            )
            .unwrap()
        };
        let red_half =
            PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [255, 0, 0, 128]]).unwrap();
        let green =
            PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [0, 255, 0, 255]]).unwrap();
        let blue = PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [0, 0, 255, 255]]).unwrap();
        let scene = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![
                PortableDvrSceneLayer::new(vec![
                    PortableDvrSceneChannel::new(level(11, [0.0, 1.0]), red_half),
                    PortableDvrSceneChannel::new(level(12, [0.0, 1.0]), green),
                ])
                .unwrap(),
                PortableDvrSceneLayer::new(vec![
                    PortableDvrSceneChannel::new(level(13, [0.0, 1.0]), blue),
                    PortableDvrSceneChannel::new(
                        level(14, [2.0, 3.0]),
                        PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [255; 4]]).unwrap(),
                    ),
                ])
                .unwrap(),
            ],
            vec![PortableRayInterval::new([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], 0.0, 2.0).unwrap()],
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();
        let gpu = scene.to_gpu_input().unwrap();
        assert_eq!(gpu.layers, vec![[0, 2], [2, 2]]);
        assert_eq!(gpu.channels[0][11..15], [0, 2, 0, 2.0_f32.to_bits()]);
        assert_eq!(gpu.channels[1][11..15], [2, 2, 0, 2.0_f32.to_bits()]);
        assert_eq!(gpu.transfer_lut[1], u32::from_le_bytes([255, 0, 0, 128]));
        assert_eq!(gpu.transfer_lut[3], u32::from_le_bytes([0, 255, 0, 255]));
        let expected = scene.render_cpu().unwrap();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap();
        let (actual, trace) = WgpuOperatorRecorder::new(&device, &queue)
            .record_dvr_scene_frame_traced(&scene)
            .unwrap();
        assert!(
            actual == expected,
            "{}",
            scene_divergence_report(&actual, &expected, &trace)
        );
        assert_eq!(actual.first_opacity_distance, [1.0019531]);
    }

    /// The demand loop closed on a real GPU pass.
    ///
    /// Each iteration runs the actual resolve dispatch over every voxel of the level, feeds the
    /// keys the shader recorded back into `PortableResidencyLoop`, and re-runs. The request table
    /// is deliberately tiny (4 slots, 2 probes) so the shader *drops* most of its misses every
    /// pass — convergence must come from the loop's monotone demand, not from a pass that happens
    /// to report everything at once.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn residency_loop_converges_driving_the_real_resolve_dispatch() {
        let grid = PortableChunkGrid::new([24, 16, 1], [8, 8, 1]).unwrap();
        let channel = PortableChunkedChannel::new(grid, 2).unwrap();
        assert_eq!(grid.counts_xyz(), [3, 2, 1], "six chunks to discover");
        let mut voxels = Vec::new();
        for y in 0..16 {
            for x in 0..24 {
                voxels.push([x, y, 0]);
            }
        }
        let mut residency = PortableResidencyLoop::new(2, grid, 700, 64, 8, 32).unwrap();
        let (device, queue) = local_device();
        let recorder = WgpuOperatorRecorder::new(&device, &queue);
        let mut passes = 0;
        let mut dropped_a_request = false;
        loop {
            passes += 1;
            assert!(passes < 24, "the demand loop failed to converge");
            let (resolutions, requests) = recorder
                .record_chunked_resolves(&channel, residency.page_table(), 4, 2, &voxels)
                .unwrap();
            let missing = resolutions
                .iter()
                .filter(|resolution| matches!(resolution, PortableChunkedResolution::Missing { .. }))
                .count();
            let recorded = recorded_keys(&requests);
            if missing > 0 && recorded.len() < 6 {
                dropped_a_request = true;
            }
            let keys = recorded
                .into_iter()
                .map(|packed| {
                    PortableFeedbackKey::new(packed & 0x00ff_ffff, packed >> 24).unwrap()
                })
                .collect::<Vec<_>>();
            match residency.absorb(keys).unwrap() {
                PortableResidencyStep::Complete => {
                    assert_eq!(missing, 0, "completion must mean the pass reported no misses");
                    break;
                }
                PortableResidencyStep::Planned => {}
                other => panic!("unexpected residency step {other:?}"),
            }
        }
        assert!(
            dropped_a_request,
            "the tiny request table must actually have dropped misses, or this proves nothing \
             about convergence under loss"
        );
        assert!(passes > 2, "a single all-revealing pass would not exercise the loop");
        assert_eq!(residency.demanded(), &[0, 1, 2, 3, 4, 5]);

        // Every voxel must now resolve resident, and agree with the core oracle.
        let (resolutions, requests) = recorder
            .record_chunked_resolves(&channel, residency.page_table(), 16, 4, &voxels)
            .unwrap();
        assert!(recorded_keys(&requests).is_empty(), "a converged frame requests nothing");
        for (index, voxel) in voxels.iter().enumerate() {
            let expected = match channel.resolve(residency.page_table(), *voxel) {
                Some(PortableChunkedSample::Resident { page, word }) => {
                    PortableChunkedResolution::Resident { page, word }
                }
                other => panic!("voxel {voxel:?} must be resident, got {other:?}"),
            };
            assert_eq!(resolutions[index], expected, "voxel {voxel:?} diverged");
        }
        // The plan covers the whole level exactly once: 24 * 16 = 384 words.
        assert_eq!(
            residency
                .plan()
                .page_words()
                .iter()
                .map(|words| *words as usize)
                .sum::<usize>(),
            384
        );
    }

    /// The full demand-resident fetch a migrated raymarcher needs: chunk addressing with clipped
    /// edge strides, a residency lookup, and a recorded request on a miss. Every voxel is held to
    /// the core oracle, and the recorded request set is held to exactly the missing chunks.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn chunked_resolve_dispatch_matches_the_cpu_oracle_and_requests_only_missing_chunks() {
        // 6x5x1 in 4x4x1 chunks: a 2x2 grid whose x and y edge chunks are both clipped, so a
        // nominal-shape stride would disagree with the oracle.
        let grid = PortableChunkGrid::new([6, 5, 1], [4, 4, 1]).unwrap();
        let channel = PortableChunkedChannel::new(grid, 3).unwrap();
        // Plan chunks 0 and 1 only; 2 and 3 must miss. Chunk 1 is the x-clipped chunk that still
        // spans four rows of y, so its resident voxels actually multiply by the clipped stride —
        // planning an edge chunk whose voxels all sit on one row would leave the stride untested.
        let demand = [0, 1]
            .into_iter()
            .map(|index| PortableFeedbackKey::new(index, 3).unwrap());
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(3, grid, demand, 11).unwrap()
        else {
            panic!("two small chunks must plan within one page");
        };
        let page_table = PortablePageTable::from_plan(&plan, 32, 8).unwrap();
        // Every voxel of the level, plus deliberately out-of-level coordinates.
        let mut voxels = Vec::new();
        for z in 0..1 {
            for y in 0..5 {
                for x in 0..6 {
                    voxels.push([x, y, z]);
                }
            }
        }
        voxels.extend([[6, 0, 0], [0, 5, 0], [0, 0, 1]]);
        let expected = voxels
            .iter()
            .map(|voxel| channel.resolve(&page_table, *voxel))
            .collect::<Vec<_>>();
        assert!(
            expected.iter().any(|sample| matches!(
                sample,
                Some(PortableChunkedSample::Resident { .. })
            )) && expected.iter().any(|sample| matches!(
                sample,
                Some(PortableChunkedSample::Missing(_))
            )) && expected.iter().any(Option::is_none),
            "the fixture must cover residency, misses and out-of-level voxels"
        );
        // Pin the clipped stride directly: voxel (5, 3, 0) is local (1, 3) of the x-clipped
        // chunk 1, so its offset is 1 + 2 * 3 = 7. A nominal 4-wide stride would give 13.
        assert_eq!(
            channel.resolve(&page_table, [5, 3, 0]),
            Some(PortableChunkedSample::Resident {
                page: 0,
                word: 16 + 7
            }),
            "chunk 1 must be strided by its clipped extent"
        );
        let (device, queue) = local_device();
        let (actual, requests) = WgpuOperatorRecorder::new(&device, &queue)
            .record_chunked_resolves(&channel, &page_table, 32, 8, &voxels)
            .unwrap();
        for (index, voxel) in voxels.iter().enumerate() {
            let translated = match expected[index] {
                None => PortableChunkedResolution::OutsideLevel,
                Some(PortableChunkedSample::Resident { page, word }) => {
                    PortableChunkedResolution::Resident { page, word }
                }
                Some(PortableChunkedSample::Missing(key)) => PortableChunkedResolution::Missing {
                    key: key.packed(),
                },
            };
            assert_eq!(
                actual[index], translated,
                "voxel {voxel:?} resolved differently on the adapter"
            );
        }
        // Exactly the two unplanned chunks were requested, deduplicated across all the voxels
        // that missed them.
        let mut recorded = recorded_keys(&requests);
        let mut wanted = [2, 3]
            .into_iter()
            .map(|index| PortableFeedbackKey::new(index, 3).unwrap().packed())
            .collect::<Vec<_>>();
        wanted.sort_unstable();
        recorded.sort_unstable();
        assert_eq!(recorded, wanted);
    }

    /// With room for every key, the recorded set must equal the host oracle's set exactly.
    /// Slot assignment can differ under contention, so the *set* is the invariant, not the
    /// layout.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn request_shader_records_the_same_key_set_as_the_host_oracle() {
        let keys = (0..24)
            .map(|index| PortableFeedbackKey::new(index * 3 + 1, index % 4).unwrap())
            .collect::<Vec<_>>();
        let mut oracle = PortableFeedbackTable::new(64, 16).unwrap();
        for key in &keys {
            assert_eq!(oracle.insert(*key), PortableFeedbackInsert::Inserted);
        }
        let (device, queue) = local_device();
        let (table, outcomes) = WgpuOperatorRecorder::new(&device, &queue)
            .record_feedback_inserts(64, 16, &keys)
            .unwrap();
        assert_eq!(
            outcomes,
            vec![PortableFeedbackInsert::Inserted; keys.len()],
            "distinct keys with room to spare must all insert"
        );
        assert_eq!(recorded_keys(&table), recorded_keys(&oracle_words(&oracle)));

        // Set equality alone would survive a wrong hash, but the request table's slots must line
        // up with the page table's — that shared rule is the reason a shader can miss a lookup
        // and record the key without desynchronizing from the host. One uncontended key pins it.
        let single = PortableFeedbackKey::new(12_345, 2).unwrap();
        let (single_table, _) = WgpuOperatorRecorder::new(&device, &queue)
            .record_feedback_inserts(64, 16, &[single])
            .unwrap();
        let mut residency = PortablePageTable::new(64, 16).unwrap();
        residency.insert(single, PortablePageLocation::new(0, 0).unwrap());
        assert_eq!(
            single_table
                .iter()
                .position(|entry| *entry == single.packed()),
            residency
                .words()
                .iter()
                .take(64)
                .position(|entry| *entry == single.packed()),
            "the request shader and the page table must place a key in the same slot"
        );
    }

    /// Dedup is the whole point of compare-exchange: many invocations offering one key must leave
    /// exactly one occupied slot and report exactly one insert.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn request_shader_deduplicates_a_key_offered_by_many_invocations() {
        let key = PortableFeedbackKey::new(4_242, 3).unwrap();
        let keys = vec![key; 512];
        let (device, queue) = local_device();
        let (table, outcomes) = WgpuOperatorRecorder::new(&device, &queue)
            .record_feedback_inserts(32, 8, &keys)
            .unwrap();
        assert_eq!(recorded_keys(&table), vec![key.packed()]);
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| **outcome == PortableFeedbackInsert::Inserted)
                .count(),
            1,
            "exactly one invocation may win the slot"
        );
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| **outcome == PortableFeedbackInsert::AlreadyPresent)
                .count(),
            keys.len() - 1
        );
    }

    /// The request table is explicitly lossy, and the shader must be lossy in the same way: drop
    /// requests rather than overflow or corrupt the table. Which keys survive depends on arrival
    /// order under contention, so identity is not asserted — occupancy, subset membership and the
    /// presence of drops are.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn request_shader_drops_beyond_its_probe_bound_exactly_as_the_oracle_does() {
        let capacity = 16;
        let max_probes = 3;
        let keys = (0..64)
            .map(|index| PortableFeedbackKey::new(index, 7).unwrap())
            .collect::<Vec<_>>();
        let mut oracle = PortableFeedbackTable::new(capacity, max_probes).unwrap();
        let oracle_outcomes = keys.iter().map(|key| oracle.insert(*key)).collect::<Vec<_>>();
        assert!(
            oracle_outcomes.contains(&PortableFeedbackInsert::Dropped),
            "the fixture must overflow the host oracle too"
        );
        let (device, queue) = local_device();
        let (table, outcomes) = WgpuOperatorRecorder::new(&device, &queue)
            .record_feedback_inserts(capacity, max_probes, &keys)
            .unwrap();
        let recorded = recorded_keys(&table);
        assert!(
            recorded.len() <= capacity,
            "the shader must never write past its table"
        );
        assert_eq!(
            recorded.len(),
            outcomes
                .iter()
                .filter(|outcome| **outcome == PortableFeedbackInsert::Inserted)
                .count(),
            "every occupied slot must correspond to exactly one reported insert"
        );
        let offered = keys.iter().map(|key| key.packed()).collect::<Vec<_>>();
        assert!(
            recorded.iter().all(|entry| offered.contains(entry)),
            "the shader must never invent a key"
        );
        assert!(
            outcomes.contains(&PortableFeedbackInsert::Dropped),
            "the shader must report explicit lossiness rather than silently overflowing"
        );
        assert!(
            !outcomes.contains(&PortableFeedbackInsert::AlreadyPresent),
            "distinct keys must never report as already present"
        );
    }

    /// The shader's residency lookup must agree with the core oracle exactly, including the hash,
    /// the probe limit, and stopping at an empty slot. A deliberately small, collision-heavy
    /// table is used so probe chains, a dropped insert, and absent keys are all exercised — a
    /// shader that read this differently from the host would re-request resident chunks forever.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn page_table_lookup_dispatch_matches_the_cpu_oracle_including_probe_chains() {
        let mut table = PortablePageTable::new(8, 3).unwrap();
        let mut inserted = Vec::new();
        let mut dropped = Vec::new();
        for chunk_index in 0..12 {
            let key = PortableFeedbackKey::new(chunk_index, 5).unwrap();
            let location = PortablePageLocation::new(chunk_index % 4, chunk_index * 7).unwrap();
            match table.insert(key, location) {
                palace_core::gpu::PortablePageTableInsert::Inserted => inserted.push(key),
                palace_core::gpu::PortablePageTableInsert::Dropped => dropped.push(key),
                palace_core::gpu::PortablePageTableInsert::Replaced => {
                    panic!("distinct keys must not replace each other")
                }
            }
        }
        assert!(
            !inserted.is_empty() && !dropped.is_empty(),
            "this fixture must exercise both residency and probe exhaustion"
        );
        // Resident keys, keys whose probe chain was exhausted, keys at another level, and keys
        // never offered at all.
        let queries = inserted
            .iter()
            .copied()
            .chain(dropped.iter().copied())
            .chain((0..4).map(|index| PortableFeedbackKey::new(index, 6).unwrap()))
            .chain((100..104).map(|index| PortableFeedbackKey::new(index, 5).unwrap()))
            .collect::<Vec<_>>();
        let expected = queries
            .iter()
            .map(|key| table.lookup(*key).map(PortablePageLocation::packed))
            .collect::<Vec<_>>();
        assert!(
            expected.iter().any(Option::is_some) && expected.iter().any(Option::is_none),
            "the query set must cover both hits and misses"
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap();
        let actual = WgpuOperatorRecorder::new(&device, &queue)
            .record_page_table_lookups(&table, &queries)
            .unwrap();
        for (index, key) in queries.iter().enumerate() {
            assert_eq!(
                actual[index], expected[index],
                "residency lookup diverged for chunk {} level {}",
                key.chunk_index(),
                key.level()
            );
        }
    }

    /// A planned working set must be resolvable by the shader for every chunk it placed.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn page_table_lookup_dispatch_resolves_every_chunk_of_a_bounded_plan() {
        let grid = PortableChunkGrid::new([1024, 1024, 2], [512, 512, 1]).unwrap();
        let demand = (0..6).map(|index| PortableFeedbackKey::new(index, 0).unwrap());
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(0, grid, demand, 1).unwrap()
        else {
            panic!("six quarter-page chunks must fit two pages");
        };
        let table = PortablePageTable::from_plan(&plan, 32, 8).unwrap();
        let queries = plan
            .chunks()
            .iter()
            .map(|chunk| PortableFeedbackKey::new(chunk.chunk_index, 0).unwrap())
            .chain([PortableFeedbackKey::new(6, 0).unwrap()])
            .collect::<Vec<_>>();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap();
        let actual = WgpuOperatorRecorder::new(&device, &queue)
            .record_page_table_lookups(&table, &queries)
            .unwrap();
        for (index, chunk) in plan.chunks().iter().enumerate() {
            assert_eq!(
                actual[index].map(PortablePageLocation::from_packed),
                Some(PortablePageLocation::new(chunk.page, chunk.first_word).unwrap()),
                "chunk {} was not resolvable by the shader",
                chunk.chunk_index
            );
        }
        assert_eq!(actual.last(), Some(&None), "an unplanned chunk must miss");
    }

    /// All three record kinds in one frame, over a first-opacity surface that admits part of
    /// each primitive and rejects the rest, with two points deliberately overlapping so the
    /// nearest-wins rule is exercised rather than declaration order.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn annotation_composite_dispatch_matches_the_cpu_oracle_for_every_record_kind() {
        let width = 16;
        let height = 12;
        let pixels = (width * height) as usize;
        let rgba = (0..pixels)
            .flat_map(|pixel| [(pixel % 251) as u8, 17, 42, 255])
            .collect::<Vec<_>>();
        // A non-uniform surface so the depth test decides differently across the frame, with a
        // transparent column that admits everything.
        let first_opacity = (0..pixels)
            .map(|pixel| {
                if pixel % width as usize == 3 {
                    f32::INFINITY
                } else {
                    0.25 + (pixel % 7) as f32 * 0.25
                }
            })
            .collect::<Vec<_>>();
        let frame = PortableFrameAttachments::new(width, height, rgba, first_opacity).unwrap();
        let primitives = vec![
            ProjectedAnnotationPrimitive::point(1, [255, 0, 0], 2.5, [4.0, 4.0, 0.75]).unwrap(),
            // Overlaps the first point and is farther away, so last-wins would be visible.
            ProjectedAnnotationPrimitive::point(2, [0, 255, 0], 2.5, [5.0, 4.0, 1.75]).unwrap(),
            ProjectedAnnotationPrimitive::segment(
                3,
                [0, 0, 255],
                1.5,
                [1.0, 9.0, 0.1],
                [14.0, 9.0, 2.0],
            )
            .unwrap(),
            ProjectedAnnotationPrimitive::triangle(
                4,
                [255, 255, 0],
                [[8.0, 0.0, 0.2], [15.0, 2.0, 1.4], [9.0, 6.0, 0.9]],
            )
            .unwrap(),
            // Degenerate: must be rejected by the denominator guard on both sides.
            ProjectedAnnotationPrimitive::triangle(
                5,
                [255, 0, 255],
                [[0.0, 0.0, 0.1], [1.0, 1.0, 0.1], [2.0, 2.0, 0.1]],
            )
            .unwrap(),
        ];
        let input = PortableAnnotationCompositeInput::new(frame.clone(), primitives).unwrap();
        let expected = input.composite_cpu().unwrap();
        assert_ne!(expected.rgba, frame.rgba, "the fixture must cover some pixels");
        assert_eq!(
            expected.first_opacity_distance, frame.first_opacity_distance,
            "the composite must not disturb the volume first-opacity surface"
        );
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap();
        let actual = WgpuOperatorRecorder::new(&device, &queue)
            .record_annotation_composite(&input)
            .unwrap();
        for pixel in 0..pixels {
            assert_eq!(
                &actual.rgba[pixel * 4..pixel * 4 + 4],
                &expected.rgba[pixel * 4..pixel * 4 + 4],
                "annotation composite diverged at pixel {pixel} ({}, {})",
                pixel % width as usize,
                pixel / width as usize
            );
        }
        assert_eq!(actual, expected);
    }

    /// An empty packet must be a no-op rather than an unrepresentable dispatch.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn annotation_composite_dispatch_passes_an_empty_packet_through_unchanged() {
        let frame =
            PortableFrameAttachments::new(2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8], vec![1.0, 2.0])
                .unwrap();
        let input = PortableAnnotationCompositeInput::new(frame.clone(), Vec::new()).unwrap();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap();
        assert_eq!(
            WgpuOperatorRecorder::new(&device, &queue)
                .record_annotation_composite(&input)
                .unwrap(),
            frame
        );
        assert_eq!(input.composite_cpu().unwrap(), frame);
    }

    /// Two demand-resident channels sharing one page table. They hold the *same* chunk index at
    /// the same level, so without the residency tag namespacing their keys would collide and one
    /// channel would render the other's scalars. The render must equal the statically paged
    /// two-channel composite exactly.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn two_demand_resident_channels_share_one_page_table_without_colliding() {
        // The LUTs are shaped so a collision is *visible*, not merely present: each channel is
        // opaque only at the bin its own scalar selects and transparent at the other's. Reading a
        // neighbour's page therefore makes that channel vanish rather than render the same colour.
        let red = PortableTransferFunction::new(
            0.0,
            4.0,
            vec![[0; 4], [255, 0, 0, 128], [0; 4], [0; 4]],
        )
        .unwrap();
        let green = PortableTransferFunction::new(
            0.0,
            4.0,
            vec![[0; 4], [0; 4], [0; 4], [0, 255, 0, 255]],
        )
        .unwrap();
        // Co-registered single-voxel channels holding different scalars, so a collision would be
        // visible as the wrong colour rather than merely the wrong page.
        let level = |owner, value| {
            PortableDvrVolumeLevel::new(
                [1, 1, 1],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                vec![PortableTensorPage::new(owner, vec![value]).unwrap()],
            )
            .unwrap()
        };
        let resident_level = |owner, value| {
            PortableDvrVolumeLevel::new_demand_resident(
                [1, 1, 1],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                vec![PortableTensorPage::new(owner, vec![value]).unwrap()],
            )
            .unwrap()
        };
        let ray = || {
            vec![PortableRayInterval::new([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], 1.0, 2.0).unwrap()]
        };
        let statically_paged = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![PortableDvrSceneLayer::new(vec![
                PortableDvrSceneChannel::new(level(71, 1), red.clone()),
                PortableDvrSceneChannel::new(level(72, 3), green.clone()),
            ])
            .unwrap()],
            ray(),
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();
        let expected = statically_paged.render_cpu().unwrap();
        assert_eq!(expected.rgba[3], 255);
        assert!(
            expected.rgba[0] > 0 && expected.rgba[1] > 0,
            "both channels must contribute, or a collision could not be seen: {:?}",
            &expected.rgba[..4]
        );

        let first_tag = PortableResidencyTag::compose(0, 3).unwrap();
        let second_tag = PortableResidencyTag::compose(1, 3).unwrap();
        let demand = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![PortableDvrSceneLayer::new(vec![
                PortableDvrSceneChannel::with_residency(
                    resident_level(71, 1),
                    red,
                    PortableDvrSceneResidency::new([1, 1, 1], first_tag).unwrap(),
                ),
                PortableDvrSceneChannel::with_residency(
                    resident_level(72, 3),
                    green,
                    PortableDvrSceneResidency::new([1, 1, 1], second_tag).unwrap(),
                ),
            ])
            .unwrap()],
            ray(),
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();

        // Both channels hold chunk zero, each at its own page. The ordinals are plan-relative, so
        // each resolves against its own channel's first page.
        let mut table = PortablePageTable::new(32, 8).unwrap();
        assert_eq!(
            table.insert(
                PortableFeedbackKey::new(0, first_tag).unwrap(),
                PortablePageLocation::new(0, 0).unwrap()
            ),
            PortablePageTableInsert::Inserted
        );
        assert_eq!(
            table.insert(
                PortableFeedbackKey::new(0, second_tag).unwrap(),
                PortablePageLocation::new(0, 0).unwrap()
            ),
            PortablePageTableInsert::Inserted
        );
        let (device, queue) = local_device();
        let (actual, trace, requests) = WgpuOperatorRecorder::new(&device, &queue)
            .record_dvr_scene_frame_with_residency(&demand, Some(&table), 16, 4)
            .unwrap();
        assert!(
            recorded_keys(&requests).is_empty(),
            "both channels are resident, so nothing may be requested"
        );
        assert!(
            actual == expected,
            "{}",
            scene_divergence_report(&actual, &expected, &trace)
        );
    }

    /// A scene frame that begins with **nothing resident** and converges through the real scene
    /// shader over a multi-chunk volume, then matches the statically paged render exactly.
    ///
    /// This is the shape a migrated viewer actually runs: the first pass has an empty residency
    /// map and an under-covered page, every sample misses and is recorded, the host plans and
    /// uploads, and the frame completes. The request table is deliberately too small to hold all
    /// four chunks, so convergence must come from the loop's monotone demand.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn demand_resident_scene_bootstraps_from_nothing_and_converges_to_the_static_render() {
        let opaque =
            PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [0, 0, 255, 255]]).unwrap();
        let ray = || {
            vec![PortableRayInterval::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], 0.0, 6.0).unwrap()]
        };
        // Four voxels along x, each its own chunk, so the planned page layout is the dense one.
        let statically_paged = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::new(
                PortableDvrVolumeLevel::new(
                    [4, 1, 1],
                    [0.0, 0.0, 0.0],
                    [4.0, 1.0, 1.0],
                    vec![PortableTensorPage::new(61, vec![1, 1, 1, 1]).unwrap()],
                )
                .unwrap(),
                opaque.clone(),
            )])
            .unwrap()],
            ray(),
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();
        let expected = statically_paged.render_cpu().unwrap();
        assert_eq!(expected.rgba[3], 255, "the fixture must actually paint");

        let grid = PortableChunkGrid::new([4, 1, 1], [1, 1, 1]).unwrap();
        let mut residency = PortableResidencyLoop::new(0, grid, 61, 32, 8, 16).unwrap();
        let (device, queue) = local_device();
        let recorder = WgpuOperatorRecorder::new(&device, &queue);
        let mut passes = 0;
        let mut bootstrapped_empty = false;
        let rendered = loop {
            passes += 1;
            assert!(passes < 12, "the scene demand loop failed to converge");
            // Pages come from the plan. Before anything is planned there is nothing to bind, so
            // the frame starts with one placeholder word that no lookup can reach.
            let words: Vec<Vec<u32>> = if residency.plan().page_words().is_empty() {
                bootstrapped_empty = true;
                vec![vec![0]]
            } else {
                residency
                    .plan()
                    .page_words()
                    .iter()
                    .map(|count| vec![1_u32; *count as usize])
                    .collect()
            };
            let pages = words
                .into_iter()
                .enumerate()
                .map(|(index, words)| {
                    PortableTensorPage::new(61 + index as u64, words).unwrap()
                })
                .collect();
            let volume = PortableDvrVolumeLevel::new_demand_resident(
                [4, 1, 1],
                [0.0, 0.0, 0.0],
                [4.0, 1.0, 1.0],
                pages,
            )
            .unwrap();
            let scene = PortableDvrSceneFrameInput::new(
                1,
                1,
                vec![
                    PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::with_residency(
                        volume,
                        opaque.clone(),
                        PortableDvrSceneResidency::new([1, 1, 1], 0).unwrap(),
                    )])
                    .unwrap(),
                ],
                ray(),
                1.0 / 256.0,
                1.0 / 256.0,
            )
            .unwrap();
            let (frame, _, requests) = recorder
                .record_dvr_scene_frame_with_residency(
                    &scene,
                    Some(residency.page_table()),
                    2,
                    1,
                )
                .unwrap();
            if passes == 1 {
                assert_eq!(
                    frame.rgba,
                    vec![0, 0, 0, 0],
                    "a frame with nothing resident must render empty rather than sampling a \
                     placeholder page"
                );
                assert_eq!(frame.first_opacity_distance, vec![f32::INFINITY]);
            }
            let keys = recorded_keys(&requests)
                .into_iter()
                .map(|packed| {
                    PortableFeedbackKey::new(packed & 0x00ff_ffff, packed >> 24).unwrap()
                })
                .collect::<Vec<_>>();
            match residency.absorb(keys).unwrap() {
                PortableResidencyStep::Complete => break frame,
                PortableResidencyStep::Planned => {}
                other => panic!("unexpected residency step {other:?}"),
            }
        };
        assert!(bootstrapped_empty, "the first pass must have had nothing resident");
        assert_eq!(
            rendered, expected,
            "the converged demand render must equal the statically paged render"
        );
        // Demand-driven residency only loads what the frame can actually see. This ray meets an
        // opaque chunk first and early-terminates at the 0.95 threshold, so the chunks behind it
        // are never requested — the whole point of feedback planning, and a property a
        // region-based plan cannot express.
        assert!(
            residency.demanded().contains(&0),
            "the chunk the ray enters must be demanded"
        );
        assert!(
            residency.demanded().len() < 4,
            "occluded chunks must never be demanded, got {:?}",
            residency.demanded()
        );
    }

    /// Camera-driven level selection feeding the demand loop feeding the scene pass.
    ///
    /// Level choice is host planning and has no shader counterpart, so this covers it where it
    /// actually matters: the chosen level index becomes the residency key's level, the loop
    /// discovers that level's chunks through the real scene dispatch, and the converged frame must
    /// equal the statically paged render of the same data.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn selected_level_drives_the_demand_loop_through_the_scene_pass() {
        // A two-level pyramid, coarse along z. Neighbouring rays one unit apart give a footprint
        // of 1.0, which admits level 0 but not level 1.
        let spacings = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]];
        let first = PortableRayInterval::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], 0.0, 4.0).unwrap();
        let neighbour =
            PortableRayInterval::new([-1.0, 1.5, 0.5], [1.0, 0.0, 0.0], 0.0, 4.0).unwrap();
        let footprint = portable_pixel_footprint(first, neighbour, 1.0).unwrap();
        assert_eq!(footprint, 1.0);
        let level = select_portable_level(&spacings, &[first.direction()], footprint, 1.0).unwrap();
        assert_eq!(level, 0, "a one-unit footprint must reject the two-unit level");

        let opaque =
            PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [0, 0, 255, 255]]).unwrap();
        // Two voxels along x, each its own chunk, so the planned page layout coincides with the
        // dense static layout and the two renders are directly comparable.
        let volume = || {
            PortableDvrVolumeLevel::new(
                [2, 1, 1],
                [0.0, 0.0, 0.0],
                [2.0, 1.0, 1.0],
                vec![PortableTensorPage::new(41, vec![1, 1]).unwrap()],
            )
            .unwrap()
        };
        let rays = || vec![first];
        let statically_paged = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::new(
                volume(),
                opaque.clone(),
            )])
            .unwrap()],
            rays(),
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();
        let expected = statically_paged.render_cpu().unwrap();
        assert_eq!(expected.rgba[3], 255, "the fixture must actually paint");

        let grid = PortableChunkGrid::new([2, 1, 1], [1, 1, 1]).unwrap();
        assert_eq!(grid.chunk_count(), Some(2));
        let demand = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![
                PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::with_residency(
                    volume(),
                    opaque,
                    PortableDvrSceneResidency::new([1, 1, 1], level as u32).unwrap(),
                )])
                .unwrap(),
            ],
            rays(),
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();

        let mut residency = PortableResidencyLoop::new(level as u32, grid, 41, 32, 8, 16).unwrap();
        let (device, queue) = local_device();
        let recorder = WgpuOperatorRecorder::new(&device, &queue);
        let mut passes = 0;
        let rendered = loop {
            passes += 1;
            assert!(passes < 8, "the scene demand loop failed to converge");
            let (frame, _, requests) = recorder
                .record_dvr_scene_frame_with_residency(
                    &demand,
                    Some(residency.page_table()),
                    16,
                    4,
                )
                .unwrap();
            let keys = recorded_keys(&requests)
                .into_iter()
                .map(|packed| {
                    PortableFeedbackKey::new(packed & 0x00ff_ffff, packed >> 24).unwrap()
                })
                .collect::<Vec<_>>();
            match residency.absorb(keys).unwrap() {
                PortableResidencyStep::Complete => break frame,
                PortableResidencyStep::Planned => {}
                other => panic!("unexpected residency step {other:?}"),
            }
        };
        assert!(passes > 1, "the first pass must have discovered chunks to plan");
        assert_eq!(residency.demanded(), &[0, 1]);
        assert_eq!(
            rendered, expected,
            "the converged demand render must equal the statically paged render"
        );
    }

    /// A demand-resident channel whose chunk is resident must render byte-identically to the
    /// statically paged channel it replaces, and an absent chunk must render empty while
    /// recording exactly its key. The first half is the strongest available parity statement for
    /// the demand path: it reuses the existing CPU oracle rather than inventing a second one.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn demand_resident_scene_matches_the_static_page_render_and_requests_an_absent_chunk() {
        let opaque =
            PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [0, 0, 255, 255]]).unwrap();
        let level = || {
            PortableDvrVolumeLevel::new(
                [1, 1, 1],
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                vec![PortableTensorPage::new(31, vec![1]).unwrap()],
            )
            .unwrap()
        };
        let ray = || {
            vec![PortableRayInterval::new([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], 1.0, 2.0).unwrap()]
        };
        let statically_paged = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::new(
                level(),
                opaque.clone(),
            )])
            .unwrap()],
            ray(),
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();
        let expected = statically_paged.render_cpu().unwrap();
        assert_eq!(expected.rgba[3], 255, "the fixture must actually paint");

        let residency_descriptor = PortableDvrSceneResidency::new([1, 1, 1], 6).unwrap();
        let demand = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![
                PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::with_residency(
                    level(),
                    opaque,
                    residency_descriptor,
                )])
                .unwrap(),
            ],
            ray(),
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();
        // The record must actually carry the residency descriptor.
        let serialized = demand.to_gpu_input().unwrap();
        assert_eq!(
            serialized.channels[0][PortableDvrSceneGpuInput::RESIDENCY_MODE_WORD],
            1
        );
        assert_eq!(serialized.channels[0][16..23], [1, 1, 1, 6, 1, 1, 1]);

        let (device, queue) = local_device();
        let recorder = WgpuOperatorRecorder::new(&device, &queue);

        // Resident: the single chunk lives at page 0, word 0 of the channel's own page range.
        let mut table = PortablePageTable::new(16, 4).unwrap();
        let key = PortableFeedbackKey::new(0, 6).unwrap();
        assert_eq!(
            table.insert(key, PortablePageLocation::new(0, 0).unwrap()),
            PortablePageTableInsert::Inserted
        );
        let (resident, trace, requests) = recorder
            .record_dvr_scene_frame_with_residency(&demand, Some(&table), 8, 4)
            .unwrap();
        assert!(
            resident == expected,
            "{}",
            scene_divergence_report(&resident, &expected, &trace)
        );
        assert!(
            recorded_keys(&requests).is_empty(),
            "a fully resident frame must request nothing"
        );

        // Absent: the same scene with an empty residency map renders empty and asks for the chunk.
        let empty = PortablePageTable::new(16, 4).unwrap();
        let (missing, _, requests) = recorder
            .record_dvr_scene_frame_with_residency(&demand, Some(&empty), 8, 4)
            .unwrap();
        assert_eq!(missing.rgba, vec![0, 0, 0, 0]);
        assert_eq!(missing.first_opacity_distance, vec![f32::INFINITY]);
        assert_eq!(recorded_keys(&requests), vec![key.packed()]);
    }

    /// A realistic camera frames the volume, so many pixels miss the admitted scene entirely.
    /// Such a ray is representable as a degenerate `near == far` interval, which must render as a
    /// transparent pixel with `+infinity` depth on both the oracle and the shader.  Without this,
    /// a caller is pushed into rejecting the whole frame because one pixel missed.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn ordered_scene_dvr_dispatch_matches_cpu_oracle_for_a_mixed_hit_and_miss_frame() {
        let volume = PortableDvrVolumeLevel::new(
            [1, 1, 1],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            vec![PortableTensorPage::new(21, vec![1]).unwrap()],
        )
        .unwrap();
        let opaque = PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [0, 0, 255, 255]]).unwrap();
        let scene = PortableDvrSceneFrameInput::new(
            2,
            1,
            vec![PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::new(
                volume, opaque,
            )])
            .unwrap()],
            vec![
                // Hits the unit cube between z = 0 and z = 1.
                PortableRayInterval::new([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], 1.0, 2.0).unwrap(),
                // Missed the scene: a degenerate interval carrying no samples.
                PortableRayInterval::new([9.0, 9.0, -1.0], [0.0, 0.0, 1.0], 0.0, 0.0).unwrap(),
            ],
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap();
        let expected = scene.render_cpu().unwrap();
        assert_eq!(expected.rgba[4..8], [0, 0, 0, 0]);
        assert_eq!(expected.first_opacity_distance[1], f32::INFINITY);
        assert!(expected.first_opacity_distance[0].is_finite());
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap();
        let (actual, trace) = WgpuOperatorRecorder::new(&device, &queue)
            .record_dvr_scene_frame_traced(&scene)
            .unwrap();
        assert!(
            actual == expected,
            "{}",
            scene_divergence_report(&actual, &expected, &trace)
        );
    }

    /// A narrow readback diagnostic for the dynamic metadata/LUT expression used by the scene
    /// shader.  Keep this independent of raymarching so an adapter failure identifies the exact
    /// data handoff rather than merely producing a transparent frame.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn scene_classifier_metadata_probe_reads_dynamic_lut_offset() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .unwrap();
        let recorder = WgpuOperatorRecorder::new(&device, &queue);
        // Four layer words, followed by one 16-word channel record.
        let metadata = recorder
            .word_storage_buffer(
                "probe metadata",
                &[
                    0,
                    1,
                    0,
                    0,
                    1,
                    1,
                    1,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    2,
                    2,
                    0,
                    0x4000_0000,
                    0,
                ],
                false,
            )
            .unwrap();
        let lut = recorder
            .word_storage_buffer(
                "probe LUT",
                &[
                    0,
                    u32::from_le_bytes([255, 0, 0, 128]),
                    0,
                    u32::from_le_bytes([0, 255, 0, 255]),
                ],
                false,
            )
            .unwrap();
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe output"),
            size: 32,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe readback"),
            size: 32,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("probe layout"),
            entries: &[
                layout_entry(0, true),
                layout_entry(1, true),
                layout_entry(2, false),
            ],
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe group"),
            layout: &layout,
            entries: &[
                buffer_entry(0, &metadata),
                buffer_entry(1, &lut),
                buffer_entry(2, &output),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("probe shader"), source: wgpu::ShaderSource::Wgsl("@group(0) @binding(0) var<storage,read> m:array<u32>; @group(0) @binding(1) var<storage,read> lut:array<u32>; @group(0) @binding(2) var<storage,read_write> out:array<u32>; @compute @workgroup_size(1) fn main(){let base=4u;let offset=m[base+11u];let count=m[base+12u];out[0]=offset;out[1]=count;out[2]=lut[offset+1u];out[3]=m[base+13u];out[4]=m[base+14u];}".into()) });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("probe pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("probe pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 32);
        queue.submit([encoder.finish()]);
        let values = recorder.read_words(&readback, 8).unwrap();
        assert_eq!(
            &values[..5],
            &[2, 2, u32::from_le_bytes([0, 255, 0, 255]), 0, 0x4000_0000]
        );
    }
}
