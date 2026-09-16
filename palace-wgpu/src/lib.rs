//! Portable WGPU recording for the first Palace viewer operators.
//!
//! The scheduler still chooses Vulkan `DeviceContext` today. This crate owns the alternative
//! recorder boundary: bounded storage pages, queue completion, and fixed operator kernels have
//! no Vulkan descriptors, push constants, buffer addresses, or binding arrays.

use std::sync::mpsc;

use palace_core::gpu::{
    PortableOperatorKind, PortableOperatorRecorder, PortableOperatorRequest, PortableTensorPage,
    WgpuPageResidency, WgpuSubmissionTracker,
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
}

impl<'a> WgpuOperatorRecorder<'a> {
    pub const fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue) -> Self {
        Self { device, queue }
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
            PortableOperatorKind::ResampleNearest2x => ("resample", "@group(0) @binding(0) var<storage,read> src:array<u32>; @group(0) @binding(1) var<storage,read_write> dst:array<u32>; @compute @workgroup_size(2) fn main(@builtin(global_invocation_id) id:vec3u){if(id.x<2u){dst[id.x]=src[id.x*2u];}}".to_owned(), 1),
            PortableOperatorKind::ResampleNearest1d => (
                "resample-1d",
                format!("@group(0) @binding(0) var<storage,read> src:array<u32>; @group(0) @binding(1) var<storage,read_write> dst:array<u32>; @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){{if(id.x<{}u){{dst[id.x]=src[(id.x*{}u)/{}u];}}}}", request.output_words(), request.input_words(), request.output_words()),
                u32::try_from(request.output_words().div_ceil(64)).map_err(|_| "portable resample dispatch overflows u32")?,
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
        let mut uniform_words = [0_u32; 16];
        if let Some(words) = request.resample_uniform_words() {
            uniform_words[..words.len()].copy_from_slice(&words);
        }
        if let Some(words) = request.rechunk_uniform_words() {
            uniform_words[..words.len()].copy_from_slice(&words);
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
