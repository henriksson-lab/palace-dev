//! Stage-0 portable brick-pool spike.
//!
//! This deliberately does *not* request texture/buffer binding arrays, buffer device addresses,
//! or adapter-specific features. It proves the portable representation selected for the first
//! wgpu backend: four statically bound storage-buffer pages, addressed by a packed u32 location.

use std::{env, fs, sync::mpsc};

use newvolim_render::{
    NativeLayerDescriptor, NativePortableDrawInput, NativePortableFrameInput,
    NativePortableVolumeInput, PortableCameraControls, PortableChannelTransfer,
    PortablePageSubmission, PortablePageUpload, PortableScalarType,
};
use newvolim_scene::{LayerId, LayerTransform};
use palace_core::gpu::{
    ProjectedAnnotationPrimitive, SubmissionTracker, WgpuPageResidency, WgpuSubmissionTracker,
};
use palace_wgpu::{WgpuOperatorRecorder, WgpuRuntimeRecorder};

const PAGE_COUNT: u32 = PortablePageSubmission::PAGE_COUNT;
const PAGE_BYTES: u64 = PortablePageSubmission::PAGE_BYTES;

const OFFSET_BITS: u32 = 20;
const OFFSET_MASK: u32 = (1 << OFFSET_BITS) - 1;
const VOLUME_SIDE: usize = 16;
const FRAME_SIDE: usize = 32;
const FRAME_PIXELS: usize = FRAME_SIDE * FRAME_SIDE;
const DEPTH_OFFSET: usize = FRAME_PIXELS;
const ANNOTATION_OFFSET: usize = FRAME_PIXELS * 2;
const PROOF_OFFSET: usize = FRAME_PIXELS * 3;
const NO_HIT_DISTANCE: u32 = u32::MAX;
const ANNOTATION_COUNT: u32 = 4;

struct VolumeInput {
    values: Vec<u32>,
    dimensions: [u32; 3],
    label: String,
    synthetic: bool,
}

struct PortableVolumeInput {
    frame: NativePortableFrameInput,
    page_table: Vec<u32>,
    direct_volume: Option<NativePortableVolumeInput>,
    direct_draw: Option<NativePortableDrawInput>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PoolLocation(u32);

impl PoolLocation {
    fn pack(page: u32, offset_words: u32) -> Option<Self> {
        (page < PAGE_COUNT && offset_words <= OFFSET_MASK)
            .then_some(Self((page << OFFSET_BITS) | offset_words))
    }

    fn page(self) -> u32 {
        self.0 >> OFFSET_BITS
    }

    fn offset_words(self) -> u32 {
        self.0 & OFFSET_MASK
    }
}

fn main() -> Result<(), String> {
    let input = parse_volume_input(env::args().skip(1))?;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .map_err(|error| format!("no wgpu adapter: {error}"))?;
    let info = adapter.get_info();
    let limits = adapter.limits();
    // Output, a packed page table, and four statically-bound storage pages. This remains below
    // the Chromium capability-floor result of ten storage buffers per shader stage.
    // Four volume pages, output, page table, and one bounded primitive table. The annotation
    // table deliberately stays a single fixed binding: no bindless resource or device address is
    // required to composite points, line segments, and triangles against volume depth.
    let required_storage_buffers = PAGE_COUNT + 3;
    if limits.max_storage_buffers_per_shader_stage < required_storage_buffers {
        return Err(format!(
            "adapter exposes {} storage buffers/stage; bounded pool needs {required_storage_buffers}",
            limits.max_storage_buffers_per_shader_stage
        ));
    }
    if (limits.max_storage_buffer_binding_size as u64) < PAGE_BYTES {
        return Err(format!(
            "adapter storage binding limit {} is below {PAGE_BYTES}",
            limits.max_storage_buffer_binding_size
        ));
    }

    // Request default WebGPU limits only. Any device that can create this is compatible with the
    // selected first pool layout; larger pools are an optional later tuning decision.
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("palace bounded storage-page spike"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .map_err(|error| format!("request_device failed: {error}"))?;

    let storage_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    let mut residency = WgpuPageResidency::new(PAGE_COUNT as usize)
        .ok_or_else(|| "portable page pool has no pages".to_owned())?;
    let provisional_tracker = WgpuSubmissionTracker::default();
    let page_lease = residency
        .admit(1, PAGE_COUNT as usize, &provisional_tracker)
        .ok_or_else(|| {
            "portable page residency did not lease its fixed contiguous page range".to_owned()
        })?;
    if page_lease.first_page() != 0 || page_lease.page_count() != PAGE_COUNT {
        return Err("portable page pool did not lease its fixed contiguous page range".into());
    }
    let pages: Vec<_> = (0..PAGE_COUNT)
        .map(|page| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("bounded brick pool page {page}")),
                size: PAGE_BYTES,
                usage: storage_usage,
                mapped_at_creation: false,
            })
        })
        .collect();
    // Synthetic mode continues to exercise all four statically-bound pages. A raw uint16 volume
    // follows desktop's bounded one-selected-channel/one-page admission instead.
    let portable = portable_volume_input(&input)?;
    for (page, words) in pages.iter().zip(&portable.frame.page_submission.pages) {
        let bytes: Vec<u8> = words.iter().flat_map(|value| value.to_ne_bytes()).collect();
        queue.write_buffer(page, 0, &bytes);
    }
    let page_table_bytes: Vec<u8> = portable
        .page_table
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let page_table_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("packed portable brick page table"),
        size: page_table_bytes.len() as u64,
        usage: storage_usage,
        mapped_at_creation: false,
    });
    queue.write_buffer(&page_table_buffer, 0, &page_table_bytes);
    let dimensions = portable
        .direct_volume
        .as_ref()
        .map(|volume| volume.dimensions_xyz)
        .unwrap_or(input.dimensions);
    let transfer = portable
        .direct_volume
        .as_ref()
        .and_then(|volume| (volume.channels.len() == 1).then(|| volume.channels[0].transfer))
        .unwrap_or(PortableChannelTransfer {
            inverted: false,
            color_srgb: [255, 255, 255],
            window_start: 0.0,
            window_end: u16::MAX as f64,
            opacity: 0.12,
        });
    let annotation_words: Vec<u32> = portable
        .direct_draw
        .as_ref()
        .map(|draw| draw.annotation_words.clone())
        .unwrap_or_else(|| {
            annotation_primitives()
                .into_iter()
                .flat_map(ProjectedAnnotationPrimitive::words)
                .collect()
        });
    let annotation_count =
        u32::try_from(annotation_words.len() / ProjectedAnnotationPrimitive::WORDS)
            .expect("bounded annotation table count fits u32");
    let volume_config = [
        dimensions[0],
        dimensions[1],
        dimensions[2],
        annotation_count,
        (transfer.window_start as f32).to_bits(),
        (transfer.window_end as f32).to_bits(),
        transfer.opacity.to_bits(),
        u32::from_be_bytes([
            0,
            transfer.color_srgb[0],
            transfer.color_srgb[1],
            transfer.color_srgb[2],
        ]),
    ];
    let volume_config_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("portable brick-pool volume dimensions"),
        size: std::mem::size_of_val(&volume_config) as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let volume_config_bytes: Vec<u8> = volume_config
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    queue.write_buffer(&volume_config_buffer, 0, &volume_config_bytes);
    let annotation_bytes: Vec<u8> = annotation_words
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect();
    let annotation_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("portable bounded annotation primitive table"),
        size: annotation_bytes.len() as u64,
        usage: storage_usage,
        mapped_at_creation: false,
    });
    queue.write_buffer(&annotation_buffer, 0, &annotation_bytes);
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bounded pool raymarch colour/depth/annotation proof output"),
        size: ((PROOF_OFFSET + 6) * std::mem::size_of::<u32>()) as u64,
        usage: storage_usage | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bounded pool raymarch annotation proof readback"),
        size: ((PROOF_OFFSET + 6) * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("four statically bound storage pages"),
        entries: &[
            layout_entry(0, false),
            layout_entry(1, true),
            layout_entry(2, true),
            layout_entry(3, true),
            layout_entry(4, true),
            layout_entry(5, true),
            uniform_layout_entry(6),
            layout_entry(7, true),
        ],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bounded storage-page pool"),
        layout: &bind_group_layout,
        entries: &[
            buffer_entry(0, &output),
            buffer_entry(1, &page_table_buffer),
            buffer_entry(2, &pages[0]),
            buffer_entry(3, &pages[1]),
            buffer_entry(4, &pages[2]),
            buffer_entry(5, &pages[3]),
            buffer_entry(6, &volume_config_buffer),
            buffer_entry(7, &annotation_buffer),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bounded pool proof layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bounded pool proof shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
                @group(0) @binding(0) var<storage, read_write> out_value: array<u32>;
                @group(0) @binding(1) var<storage, read> page_table: array<u32>;
                @group(0) @binding(2) var<storage, read> page0: array<u32>;
                @group(0) @binding(3) var<storage, read> page1: array<u32>;
                @group(0) @binding(4) var<storage, read> page2: array<u32>;
                @group(0) @binding(5) var<storage, read> page3: array<u32>;
                struct VolumeConfig {
                    width: u32, height: u32, depth: u32, annotation_count: u32,
                    window_start: f32, window_end: f32, opacity: f32, colour: u32,
                }
                @group(0) @binding(6) var<uniform> volume: VolumeConfig;
                // Every primitive occupies thirteen u32 words: kind, stable ID, packed colour,
                // radius, then three screen-space (XY, ray-distance) vertices. Floating values
                // are IEEE-754 bits so depth varies correctly over slanted primitives.
                @group(0) @binding(7) var<storage, read> annotations: array<u32>;
                const FRAME_SIDE: u32 = 32u;
                const FRAME_PIXELS: u32 = FRAME_SIDE * FRAME_SIDE;
                const DEPTH_OFFSET: u32 = FRAME_PIXELS;
                const ANNOTATION_OFFSET: u32 = FRAME_PIXELS * 2u;
                const PROOF_OFFSET: u32 = FRAME_PIXELS * 3u;
                const NO_HIT_DISTANCE: u32 = 0xffffffffu;
                const OFFSET_MASK: u32 = 0x000fffffu;
                fn load_packed(location: u32) -> u32 {
                    let page = location >> 20u;
                    let offset = location & OFFSET_MASK;
                    if (page == 0u) { return page0[offset]; }
                    if (page == 1u) { return page1[offset]; }
                    if (page == 2u) { return page2[offset]; }
                    if (page == 3u) { return page3[offset]; }
                    return 0u;
                }
                fn cross2(a: vec2f, b: vec2f, point: vec2f) -> f32 {
                    return (point.x - a.x) * (b.y - a.y) - (point.y - a.y) * (b.x - a.x);
                }
                struct PrimitiveHit { covered: bool, ray_distance: f32 }
                fn primitive_hit(base: u32, pixel: vec2f) -> PrimitiveHit {
                    let kind = annotations[base];
                    let radius = bitcast<f32>(annotations[base + 3u]);
                    let a = vec2f(bitcast<f32>(annotations[base + 4u]), bitcast<f32>(annotations[base + 5u]));
                    let ad = bitcast<f32>(annotations[base + 6u]);
                    if (kind == 1u) {
                        return PrimitiveHit(distance(pixel, a) <= radius, ad);
                    }
                    let b = vec2f(bitcast<f32>(annotations[base + 7u]), bitcast<f32>(annotations[base + 8u]));
                    let bd = bitcast<f32>(annotations[base + 9u]);
                    if (kind == 2u) {
                        let ab = b - a;
                        let length_squared = dot(ab, ab);
                        if (length_squared == 0.0) {
                            return PrimitiveHit(distance(pixel, a) <= radius, ad);
                        }
                        let projection = clamp(dot(pixel - a, ab) / length_squared, 0.0, 1.0);
                        return PrimitiveHit(
                            distance(pixel, a + projection * ab) <= radius,
                            mix(ad, bd, projection),
                        );
                    }
                    if (kind == 3u) {
                        let c = vec2f(bitcast<f32>(annotations[base + 10u]), bitcast<f32>(annotations[base + 11u]));
                        let cd = bitcast<f32>(annotations[base + 12u]);
                        let ab = cross2(a, b, pixel);
                        let bc = cross2(b, c, pixel);
                        let ca = cross2(c, a, pixel);
                        let covered = (ab >= 0.0 && bc >= 0.0 && ca >= 0.0)
                            || (ab <= 0.0 && bc <= 0.0 && ca <= 0.0);
                        let denominator = cross2(a, b, c);
                        let b_weight = cross2(a, pixel, c) / denominator;
                        let c_weight = cross2(a, b, pixel) / denominator;
                        return PrimitiveHit(covered, ad + b_weight * (bd - ad) + c_weight * (cd - ad));
                    }
                    return PrimitiveHit(false, 0.0);
                }
                @compute @workgroup_size(8, 8)
                fn main(@builtin(global_invocation_id) gid: vec3u) {
                    if (gid.x >= FRAME_SIDE || gid.y >= FRAME_SIDE) { return; }
                    let x = gid.x * volume.width / FRAME_SIDE;
                    let y = gid.y * volume.height / FRAME_SIDE;
                    var opacity = 0.0;
                    var first_opacity_distance = NO_HIT_DISTANCE;
                    for (var z = 0u; z < volume.depth; z = z + 1u) {
                        let offset = x + volume.width * (y + volume.height * z);
                        let location = page_table[offset];
                        let value = f32(load_packed(location));
                        var density = 0.0;
                        if (volume.window_start == volume.window_end) {
                            density = select(0.0, 1.0, value >= volume.window_end);
                        } else {
                            density = clamp(
                                (value - volume.window_start) / (volume.window_end - volume.window_start),
                                0.0,
                                1.0,
                            );
                        }
                        let alpha = density * volume.opacity;
                        if (first_opacity_distance == NO_HIT_DISTANCE && alpha > 0.0) {
                            first_opacity_distance = z;
                        }
                        opacity = opacity + (1.0 - opacity) * alpha;
                    }
                    let pixel = gid.x + FRAME_SIDE * gid.y;
                    let base_colour =
                        (u32(round(opacity * f32((volume.colour >> 16u) & 0xffu))) << 16u)
                        | (u32(round(opacity * f32((volume.colour >> 8u) & 0xffu))) << 8u)
                        | u32(round(opacity * f32(volume.colour & 0xffu)));
                    // Projected point, line, and triangle primitives all compare their own
                    // physical ray distance to this very pass's first-opacity attachment.
                    // The later primitive is intentionally behind the volume and must not
                    // overwrite it, exercising occlusion without a second render or alpha hack.
                    var annotation_id = 0u;
                    var annotation_colour = base_colour;
                    for (var primitive = 0u; primitive < 4u; primitive = primitive + 1u) {
                        if (primitive >= volume.annotation_count) { break; }
                        let base = primitive * 13u;
                        let hit = primitive_hit(base, vec2f(f32(gid.x), f32(gid.y)));
                        let visible = first_opacity_distance != NO_HIT_DISTANCE
                            && hit.ray_distance <= f32(first_opacity_distance)
                            && hit.covered;
                        if (visible) {
                            annotation_id = annotations[base + 1u];
                            annotation_colour = annotations[base + 2u];
                        }
                    }
                    out_value[pixel] = annotation_colour;
                    out_value[DEPTH_OFFSET + pixel] = first_opacity_distance;
                    out_value[ANNOTATION_OFFSET + pixel] = annotation_id;
                    if (pixel == 0u) {
                        out_value[PROOF_OFFSET] = page_table[3u] >> 20u;
                    }
                    let marker_page = gid.x / 2u;
                    if (gid.y == 0u && marker_page < 4u) {
                        let selected_page = page_table[marker_page] >> 20u;
                        if (selected_page == marker_page) {
                            out_value[PROOF_OFFSET + 2u + selected_page] = selected_page + 1u;
                        }
                    }
                }
            "#
            .into(),
        ),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("bounded pool proof pipeline"),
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
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(4, 4, 1);
    }
    encoder.copy_buffer_to_buffer(
        &output,
        0,
        &readback,
        0,
        ((PROOF_OFFSET + 6) * std::mem::size_of::<u32>()) as u64,
    );
    let mut submissions = WgpuSubmissionTracker::default();
    let submitted = submissions
        .submit()
        .ok_or_else(|| "WGPU submission epoch exhausted".to_owned())?;
    if !residency.retire(1, submitted) {
        return Err("portable page pool lost its fixed page lease".into());
    }
    queue.submit([encoder.finish()]);

    let (sender, receiver) = mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap()
        });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| error.to_string())?;
    if !submissions.mark_completed(submitted) || !submissions.submission_completed(submitted) {
        return Err("WGPU submission completion ledger did not advance".into());
    }
    if residency
        .admit(2, PAGE_COUNT as usize, &submissions)
        .map(|lease| lease.first_page())
        != Some(0)
    {
        return Err("portable page pool did not reclaim completed static pages".into());
    }
    receiver
        .recv()
        .map_err(|error| error.to_string())?
        .map_err(|error| error.to_string())?;
    let mapped = readback
        .slice(..)
        .get_mapped_range()
        .map_err(|error| error.to_string())?;
    let pixel = |x: usize, y: usize| {
        let offset = (x + FRAME_SIDE * y) * std::mem::size_of::<u32>();
        u32::from_ne_bytes(mapped[offset..offset + 4].try_into().unwrap())
    };
    let edge_color = pixel(0, 0);
    let center_color = pixel(FRAME_SIDE / 2, FRAME_SIDE / 2);
    let volume_colour = pixel(FRAME_SIDE / 4, FRAME_SIDE / 2);
    let distance = |x: usize, y: usize| {
        let offset = (DEPTH_OFFSET + x + FRAME_SIDE * y) * std::mem::size_of::<u32>();
        u32::from_ne_bytes(mapped[offset..offset + 4].try_into().unwrap())
    };
    let edge_distance = distance(0, 0);
    let center_distance = distance(FRAME_SIDE / 2, FRAME_SIDE / 2);
    let annotation = |x: usize, y: usize| {
        let offset = (ANNOTATION_OFFSET + x + FRAME_SIDE * y) * std::mem::size_of::<u32>();
        u32::from_ne_bytes(mapped[offset..offset + 4].try_into().unwrap())
    };
    let visible_point = annotation(FRAME_SIDE / 2, FRAME_SIDE / 2);
    let visible_line = annotation(12, FRAME_SIDE / 2 + 2);
    let visible_triangle = annotation(20, FRAME_SIDE / 2 + 4);
    let occluded_point = annotation(FRAME_SIDE / 2 + 4, FRAME_SIDE / 2);
    let visible_point_colour = pixel(FRAME_SIDE / 2, FRAME_SIDE / 2);
    let occluded_point_colour = pixel(FRAME_SIDE / 2 + 4, FRAME_SIDE / 2);
    let proof_offset = PROOF_OFFSET * std::mem::size_of::<u32>();
    let page_table_proof =
        u32::from_ne_bytes(mapped[proof_offset..proof_offset + 4].try_into().unwrap());
    let selected_pages: [u32; PAGE_COUNT as usize] = std::array::from_fn(|page| {
        let offset = proof_offset + (page + 2) * std::mem::size_of::<u32>();
        u32::from_ne_bytes(mapped[offset..offset + 4].try_into().unwrap())
    });
    drop(mapped);
    readback.unmap();
    let expected_page_table_proof = if input.synthetic { 3 } else { 0 };
    let expected_selected_pages = if input.synthetic {
        [1, 2, 3, 4]
    } else {
        [1, 0, 0, 0]
    };
    if (input.synthetic
        && (edge_color != 0
            || center_color == 0
            || volume_colour != 0x00b3_b3b3
            || edge_distance != NO_HIT_DISTANCE
            || center_distance >= input.dimensions[2]
            || visible_point != 1
            || visible_line != 2
            || visible_triangle != 3
            || occluded_point != 0
            || visible_point_colour != 0x00ff_0000
            || occluded_point_colour == 0x00ff_0000))
        || page_table_proof != expected_page_table_proof
        || selected_pages != expected_selected_pages
    {
        return Err(format!(
            "storage-page raymarch result was edge={edge_color}, center={center_color}, \
             page-table proof={page_table_proof}, first-opacity edge/center=({edge_distance}, {center_distance}), \
             volume colour={volume_colour:#08x}, annotation point/line/triangle/occluded=({visible_point}, {visible_line}, {visible_triangle}, {occluded_point}), selected pages={selected_pages:?}"
        ));
    }
    let operators = WgpuOperatorRecorder::new(&device, &queue);
    let rechunk_words = operators.rechunk_two_rows([10, 11, 20, 21])?;
    let resample_words = operators.resample_nearest_2x([0, 10, 20, 30])?;

    let location = PoolLocation::pack(3, 42).expect("bounded location should pack");
    assert_eq!((location.page(), location.offset_words()), (3, 42));
    println!(
        "adapter: {} ({:?}; driver: {})\n\
         input: {} ({}×{}×{} uint16 voxels)\n\
         portable bounded storage-page pool passed: {PAGE_COUNT} pages × {PAGE_BYTES} bytes, \
         {} storage bindings/stage (adapter limit {}), storage binding bytes limit {}, \
         packed location={:#010x}; raymarch colour edge/center=({edge_color}, {center_color}), \
         first-opacity edge/center=({edge_distance}, {center_distance}), \
         volume colour={volume_colour:#08x}, annotation point/line/triangle/occluded=({visible_point}, {visible_line}, {visible_triangle}, {occluded_point}), \
         page-table proof={page_table_proof}, selected pages={selected_pages:?}, rechunk={rechunk_words:?}, resample={resample_words:?}",
        info.name,
        info.backend,
        info.driver,
        input.label,
        input.dimensions[0],
        input.dimensions[1],
        input.dimensions[2],
        required_storage_buffers,
        limits.max_storage_buffers_per_shader_stage,
        limits.max_storage_buffer_binding_size,
        location.0,
    );
    Ok(())
}

fn parse_volume_input(arguments: impl IntoIterator<Item = String>) -> Result<VolumeInput, String> {
    let arguments: Vec<_> = arguments.into_iter().collect();
    if arguments.is_empty() {
        return Ok(synthetic_volume());
    }
    if arguments.len() != 4 || arguments[0] != "--raw-u16" || arguments[2] != "--shape" {
        return Err("usage: palace-wgpu-spike [--raw-u16 PATH --shape Z,Y,X]".into());
    }
    let dimensions = parse_shape(&arguments[3])?;
    let expected_values = dimensions.iter().try_fold(1_usize, |total, dimension| {
        total
            .checked_mul(*dimension as usize)
            .ok_or_else(|| "raw volume dimensions overflow usize".to_owned())
    })?;
    if expected_values < 4 || expected_values > OFFSET_MASK as usize + 1 {
        return Err(format!(
            "raw volume has {expected_values} voxels; portable proof accepts 4..={} voxels",
            OFFSET_MASK as usize + 1
        ));
    }
    let bytes = fs::read(&arguments[1])
        .map_err(|error| format!("failed to read raw uint16 brick {}: {error}", arguments[1]))?;
    if bytes.len() != expected_values * std::mem::size_of::<u16>() {
        return Err(format!(
            "raw uint16 brick has {} bytes; expected {} for shape {}",
            bytes.len(),
            expected_values * std::mem::size_of::<u16>(),
            arguments[3]
        ));
    }
    let (words, remainder) = bytes.as_chunks::<2>();
    debug_assert!(remainder.is_empty());
    Ok(VolumeInput {
        values: words
            .iter()
            .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]) as u32)
            .collect(),
        dimensions: [dimensions[2], dimensions[1], dimensions[0]],
        label: arguments[1].clone(),
        synthetic: false,
    })
}

fn parse_shape(shape: &str) -> Result<[u32; 3], String> {
    let values: Vec<_> = shape
        .split(',')
        .map(|value| value.parse::<u32>().map_err(|_| value.to_owned()))
        .collect::<Result<_, _>>()
        .map_err(|value| format!("invalid Z,Y,X shape component {value:?}"))?;
    let dimensions: [u32; 3] = values
        .try_into()
        .map_err(|_| "--shape must contain exactly Z,Y,X".to_owned())?;
    if dimensions.contains(&0) {
        return Err("raw volume dimensions must all be non-zero".into());
    }
    Ok(dimensions)
}

fn synthetic_volume() -> VolumeInput {
    let mut values = vec![0u32; VOLUME_SIDE * VOLUME_SIDE * VOLUME_SIDE];
    for z in 0..VOLUME_SIDE {
        for y in 4..12 {
            for x in 4..12 {
                values[x + VOLUME_SIDE * (y + VOLUME_SIDE * z)] = 40_000;
            }
        }
    }
    VolumeInput {
        values,
        dimensions: [VOLUME_SIDE as u32; 3],
        label: "built-in synthetic 16³ volume".into(),
        synthetic: true,
    }
}

fn portable_volume_input(input: &VolumeInput) -> Result<PortableVolumeInput, String> {
    if input.synthetic {
        // Split the proof volume across actual page-local allocations. The location table carries
        // both the selected page and its compact local offset, proving placement rather than
        // selecting among four identical copies.
        let (page_words, page_table) = compact_page_words(&input.values, input.dimensions[0]);
        let submission =
            PortablePageSubmission::from_uploads(page_words.into_iter().enumerate().map(
                |(page, words)| PortablePageUpload {
                    page: page as u32,
                    words,
                },
            ))
            .map_err(|error| error.to_string())?;
        let frame = NativePortableFrameInput::new(
            vec![NativeLayerDescriptor {
                layer_id: LayerId(0),
                page_offset: 0,
                page_count: PAGE_COUNT,
                transform: LayerTransform::IDENTITY,
            }],
            submission,
        )
        .map_err(|error| error.to_string())?;
        Ok(PortableVolumeInput {
            frame,
            page_table,
            direct_volume: None,
            direct_draw: None,
        })
    } else {
        let page_table = (0..input.values.len())
            .map(|offset| {
                PoolLocation::pack(0, offset as u32)
                    .expect("raw input dimensions were bounded before page packing")
                    .0
            })
            .collect();
        let submission = PortablePageSubmission::from_uploads([PortablePageUpload {
            page: 0,
            words: input.values.clone(),
        }])
        .map_err(|error| error.to_string())?;
        let frame = NativePortableFrameInput::new(
            vec![NativeLayerDescriptor {
                layer_id: LayerId(0),
                page_offset: 0,
                page_count: 1,
                transform: LayerTransform::IDENTITY,
            }],
            submission,
        )
        .map_err(|error| error.to_string())?;
        let direct_volume = NativePortableVolumeInput::new(
            frame.clone(),
            input.dimensions,
            PortableScalarType::Uint16,
            PortableChannelTransfer {
                inverted: false,
                color_srgb: [255, 255, 255],
                window_start: 0.0,
                window_end: u16::MAX as f64,
                opacity: 1.0,
            },
        )
        .map_err(|error| error.to_string())?;
        let direct_draw = NativePortableDrawInput::new(
            direct_volume.clone(),
            [FRAME_SIDE as u32; 2],
            PortableCameraControls::new([0, 0], 1.0).expect("default camera is valid"),
            annotation_primitives()
                .into_iter()
                .flat_map(ProjectedAnnotationPrimitive::words)
                .collect(),
        )
        .map_err(|error| error.to_string())?;
        Ok(PortableVolumeInput {
            frame,
            page_table,
            direct_volume: Some(direct_volume),
            direct_draw: Some(direct_draw),
        })
    }
}

fn compact_page_words(values: &[u32], width: u32) -> ([Vec<u32>; PAGE_COUNT as usize], Vec<u32>) {
    assert!(width > 0, "logical volume width must be nonzero");
    let mut page_words: [Vec<u32>; PAGE_COUNT as usize] = std::array::from_fn(|_| Vec::new());
    let mut page_table = Vec::with_capacity(values.len());
    for (offset, value) in values.iter().copied().enumerate() {
        let x = offset % width as usize;
        let page = (x % PAGE_COUNT as usize) as u32;
        let page_offset = page_words[page as usize].len() as u32;
        page_words[page as usize].push(value);
        page_table.push(
            PoolLocation::pack(page, page_offset)
                .expect("small spike volume locations fit the portable encoding")
                .0,
        );
    }
    (page_words, page_table)
}

/// A compact, fixed-size primitive table used by the portable proof. Each record is
/// `{kind, stable_id, colour, radius, ax, ay, ad, bx, by, bd, cx, cy, cd}`. The final point
/// deliberately sits behind the synthetic volume, while the other primitives share its front
/// surface. The layout retains independent per-vertex depths for non-planar screen projections.
fn annotation_primitives() -> [ProjectedAnnotationPrimitive; ANNOTATION_COUNT as usize] {
    [
        ProjectedAnnotationPrimitive::point(1, [255, 0, 0], 1.0, [16.0, 16.0, 0.0]).unwrap(),
        ProjectedAnnotationPrimitive::segment(
            2,
            [0, 255, 0],
            0.75,
            [10.0, 18.0, 0.0],
            [14.0, 18.0, 0.0],
        )
        .unwrap(),
        ProjectedAnnotationPrimitive::triangle(
            3,
            [0, 0, 255],
            [[18.0, 18.0, 0.0], [22.0, 18.0, 0.0], [20.0, 22.0, 0.0]],
        )
        .unwrap(),
        ProjectedAnnotationPrimitive::point(
            4,
            [255, 255, 255],
            1.0,
            [20.0, 16.0, VOLUME_SIDE as f32],
        )
        .unwrap(),
    ]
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

#[cfg(test)]
mod tests {
    use super::*;
    use palace_core::gpu::{
        PortableDvrFrameInput, PortableDvrVolumeLevel, PortableOperatorKind,
        PortableOperatorRecorder, PortableOperatorRequest, PortableOrthogonalSliceLayout,
        PortableRayInterval, PortableRechunkLayout, PortableResampleLayout, PortableTensorPage,
        PortableTransferFunction,
    };
    use palace_core::{
        array::TensorMetaData,
        data::{ChunkCoordinate, GlobalCoordinate, LocalCoordinate, Vector},
        dim::D2,
        dtypes::{DType, StaticElementType},
        operators::{
            rechunk::portable_rechunk_cpu,
            resample::{portable_resample_dynamic, portable_resample_u16_cpu},
            tensor::TensorOperator,
        },
    };

    #[test]
    fn packed_location_never_needs_a_device_address() {
        let location = PoolLocation::pack(2, OFFSET_MASK).unwrap();
        assert_eq!(location.page(), 2);
        assert_eq!(location.offset_words(), OFFSET_MASK);
        assert!(PoolLocation::pack(PAGE_COUNT, 0).is_none());
        assert!(PoolLocation::pack(0, OFFSET_MASK + 1).is_none());
    }

    #[test]
    fn raw_input_shape_is_z_y_x_but_gpu_layout_is_x_y_z() {
        assert_eq!(parse_shape("8,32,32").unwrap(), [8, 32, 32]);
        assert!(parse_shape("8,32").is_err());
        assert!(parse_shape("8,0,32").is_err());
    }

    #[test]
    fn compact_page_words_store_each_page_only_once() {
        let values: Vec<u32> = (10..18).collect();
        let (pages, table) = compact_page_words(&values, 4);
        assert_eq!(
            pages,
            [vec![10, 14], vec![11, 15], vec![12, 16], vec![13, 17]]
        );
        let reconstructed: Vec<_> = table
            .iter()
            .map(|&packed| {
                let location = PoolLocation(packed);
                pages[location.page() as usize][location.offset_words() as usize]
            })
            .collect();
        assert_eq!(reconstructed, values);
    }

    #[test]
    fn raw_volume_uses_the_desktop_shaped_single_layer_page_input() {
        let input = VolumeInput {
            values: vec![10, 11, 12, 13],
            dimensions: [2, 1, 2],
            label: "test raw volume".into(),
            synthetic: false,
        };
        let portable = portable_volume_input(&input).unwrap();
        assert_eq!(portable.frame.descriptors.len(), 1);
        assert_eq!(portable.frame.descriptors[0].layer_id, LayerId(0));
        assert_eq!(portable.frame.descriptors[0].page_count, 1);
        assert_eq!(portable.frame.page_submission.pages[0], input.values);
        assert!(portable.frame.page_submission.pages[1].is_empty());
        assert_eq!(portable.page_table, vec![0, 1, 2, 3]);
        let frame = portable.frame.clone();
        let direct = portable.direct_volume.unwrap();
        let draw = portable.direct_draw.unwrap();
        assert_eq!(direct.dimensions_xyz, [2, 1, 2]);
        assert_eq!(direct.scalar_type, PortableScalarType::Uint16);
        assert_eq!(direct.frame, frame);
        assert_eq!(draw.volume, direct);
        assert_eq!(
            draw.annotation_words.len(),
            ANNOTATION_COUNT as usize * ProjectedAnnotationPrimitive::WORDS
        );
    }

    #[test]
    fn primitive_table_has_bounded_point_line_and_polygon_records() {
        let primitives = annotation_primitives();
        assert_eq!(primitives.len(), ANNOTATION_COUNT as usize);
        assert_eq!(primitives[0].annotation_id(), 1);
        assert_eq!(primitives[1].annotation_id(), 2);
        assert_eq!(primitives[2].annotation_id(), 3);
        assert_eq!(primitives[3].vertices()[0][2], VOLUME_SIDE as f32);
    }

    #[test]
    fn synthetic_pool_oracle_starts_the_opaque_column_at_its_front_face() {
        let input = synthetic_volume();
        let (pages, table) = compact_page_words(&input.values, input.dimensions[0]);
        let sample = |x: usize, y: usize, z: usize| {
            let index = x + VOLUME_SIDE * (y + VOLUME_SIDE * z);
            let location = PoolLocation(table[index]);
            pages[location.page() as usize][location.offset_words() as usize]
        };
        // The synthetic input is an X/Y square extruded through Z, so its front face is z=0.
        assert_eq!(sample(8, 8, 0), 40_000);
        assert_eq!(sample(8, 8, 3), 40_000);
        assert_eq!(sample(8, 8, 4), 40_000);
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_rechunk_probe_transposes_two_rows() {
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
                .rechunk_two_rows([10, 11, 20, 21])
                .unwrap(),
            [10, 20, 11, 21]
        );
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_resample_probe_downsamples_a_row() {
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
                .resample_nearest_2x([0, 10, 20, 30])
                .unwrap(),
            [0, 20]
        );
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_dvr_dispatch_matches_the_portable_cpu_oracle() {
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
        let transfer =
            PortableTransferFunction::new(0.0, 2.0, vec![[0, 0, 0, 0], [255, 64, 16, 128]])
                .unwrap();
        let ray = PortableRayInterval::new([0.0; 3], [0.0, 0.0, 1.0], 0.0, 10.0).unwrap();
        let cpu_input = PortableDvrFrameInput::new(
            2,
            1,
            vec![(ray, vec![(1, 2.0, 1.0)]), (ray, vec![(0, 1.0, 1.0)])],
        )
        .unwrap();
        let expected = transfer
            .render_dvr_input(cpu_input.clone(), 1.0 / 256.0)
            .unwrap();
        let actual = WgpuOperatorRecorder::new(&device, &queue)
            .record_dvr_frame(&transfer, cpu_input, 1.0 / 256.0)
            .unwrap();
        assert_eq!(actual, expected);
    }

    /// A fully opaque transfer entry makes the Beer-Lambert base exactly zero.  `pow` is
    /// undefined there in SPIR-V/GLSL and returned NaN on this local driver, while the CPU
    /// oracle's `powf` returns zero, so the earlier alpha-128 fixtures could not see it.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_dvr_dispatch_matches_the_cpu_oracle_for_a_fully_opaque_entry() {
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
        let transfer =
            PortableTransferFunction::new(0.0, 2.0, vec![[0, 0, 0, 0], [255, 64, 16, 255]])
                .unwrap();
        let ray = PortableRayInterval::new([0.0; 3], [0.0, 0.0, 1.0], 0.0, 10.0).unwrap();
        let cpu_input = PortableDvrFrameInput::new(
            2,
            1,
            vec![(ray, vec![(1, 2.0, 1.0)]), (ray, vec![(0, 1.0, 1.0)])],
        )
        .unwrap();
        let expected = transfer
            .render_dvr_input(cpu_input.clone(), 1.0 / 256.0)
            .unwrap();
        assert_eq!(expected.rgba[3], 255);
        let actual = WgpuOperatorRecorder::new(&device, &queue)
            .record_dvr_frame(&transfer, cpu_input, 1.0 / 256.0)
            .unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_dvr_page_dispatch_matches_the_cpu_oracle_for_a_fully_opaque_entry() {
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
        let transfer =
            PortableTransferFunction::new(0.0, 2.0, vec![[0, 0, 0, 0], [255, 64, 16, 255]])
                .unwrap();
        let volume = PortableDvrVolumeLevel::new(
            [4, 1, 1],
            [0.0, 0.0, 0.0],
            [4.0, 1.0, 1.0],
            vec![
                PortableTensorPage::new(811, vec![0]).unwrap(),
                PortableTensorPage::new(812, vec![0]).unwrap(),
                PortableTensorPage::new(813, vec![0]).unwrap(),
                PortableTensorPage::new(814, vec![1]).unwrap(),
            ],
        )
        .unwrap();
        let crossing_ray =
            PortableRayInterval::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], 0.0, 5.0).unwrap();
        let input = volume
            .raymarch_input(1, 1, vec![crossing_ray], 1.0)
            .unwrap();
        let expected = input.render_cpu(&transfer, 1.0 / 256.0).unwrap();
        assert_eq!(expected.rgba[3], 255);
        let actual = WgpuOperatorRecorder::new(&device, &queue)
            .record_dvr_page_frame(&transfer, &input, 1.0 / 256.0)
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.first_opacity_distance, [4.0]);
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_dvr_page_dispatch_matches_the_portable_cpu_oracle() {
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
        let transfer =
            PortableTransferFunction::new(0.0, 2.0, vec![[0, 0, 0, 0], [255, 64, 16, 128]])
                .unwrap();
        let volume = PortableDvrVolumeLevel::new(
            [4, 1, 1],
            [0.0, 0.0, 0.0],
            [4.0, 1.0, 1.0],
            vec![
                PortableTensorPage::new(801, vec![0]).unwrap(),
                PortableTensorPage::new(802, vec![0]).unwrap(),
                PortableTensorPage::new(803, vec![0]).unwrap(),
                PortableTensorPage::new(804, vec![1]).unwrap(),
            ],
        )
        .unwrap();
        let crossing_ray =
            PortableRayInterval::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], 0.0, 5.0).unwrap();
        let input = volume
            .raymarch_input(1, 1, vec![crossing_ray], 1.0)
            .unwrap();
        let expected = input.render_cpu(&transfer, 1.0 / 256.0).unwrap();
        let recorder: Box<dyn PortableOperatorRecorder> =
            Box::new(WgpuRuntimeRecorder::new(device, queue));
        let actual = recorder
            .record_portable_dvr_page_frame(&transfer, &input, 1.0 / 256.0)
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(actual.first_opacity_distance, [4.0]);
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_accepts_core_owned_operator_request() {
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
        let request =
            PortableOperatorRequest::new(PortableOperatorKind::RechunkTwoRows, 701, 702).unwrap();
        let recorder = WgpuOperatorRecorder::new(&device, &queue);
        assert_eq!(
            recorder.record(request, &[10, 11, 20, 21]).unwrap(),
            [10, 20, 11, 21]
        );
        let output = recorder
            .record_page(
                request,
                PortableTensorPage::new(701, vec![10, 11, 20, 21]).unwrap(),
            )
            .unwrap();
        assert_eq!(output.owner(), 702);
        assert_eq!(output.words(), [10, 20, 11, 21]);
        assert!(recorder
            .record_page(
                request,
                PortableTensorPage::new(999, vec![10, 11, 20, 21]).unwrap()
            )
            .is_err());
    }

    #[test]
    #[ignore = "requires local Vulkan and WGPU adapters"]
    fn runtime_lends_the_selected_wgpu_recorder_to_a_task() {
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
        let mut runtime = palace_core::runtime::RunTime::build()
            .portable_operator_recorder(Box::new(WgpuRuntimeRecorder::new(device, queue)))
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();
        runtime
            .resolve(None, false, |ctx, _| {
                async move {
                    let request = PortableOperatorRequest::new(
                        PortableOperatorKind::ResampleNearest2x,
                        801,
                        802,
                    )
                    .unwrap();
                    assert_eq!(
                        ctx.portable_operator_recorder()
                            .expect("runtime should lend the WGPU recorder")
                            .record_portable_operator(request, &[0, 10, 20, 30])
                            .unwrap(),
                        [0, 20]
                    );
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    /// The affine selection under an installed recorder: `select_resample_transform` takes the
    /// portable path for this admitted page and the operator records its chunks through the
    /// WGPU affine kernel, yielding the oracle's words through the ordinary scheduler.
    #[test]
    #[ignore = "requires local Vulkan and WGPU adapters"]
    fn runtime_selects_wgpu_for_the_bounded_affine_resample() {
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
        let input: TensorOperator<D2, palace_core::dtypes::DType> = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([3, 5]),
            (0..15).map(|value| value as u16).collect(),
        )
        .unwrap()
        .into();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([3, 5]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([2, 3]);
        let shift =
            palace_core::data::Matrix::from_translation(Vector::<D2, f32>::from([1.0, -2.0]));
        let output = palace_core::operators::resample::select_resample_transform(
            input,
            output_size,
            shift,
            palace_core::operators::conv::BorderHandling::Pad0,
        )
        .unwrap();
        let output: TensorOperator<D2, palace_core::dtypes::StaticElementType<u16>> =
            output.try_into().unwrap();
        let mut runtime = palace_core::runtime::RunTime::build()
            .portable_operator_recorder(Box::new(WgpuRuntimeRecorder::new(device, queue)))
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();
        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let mut values = Vec::new();
                    for index in 0..output.metadata.num_chunks() {
                        let pos =
                            output
                                .metadata
                                .chunk_index(&Vector::<D2, ChunkCoordinate>::from([
                                    (index / 2) as u32,
                                    (index % 2) as u32,
                                ]));
                        let info = output.metadata.chunk_info(pos);
                        let chunk = ctx.submit(output.chunks.request(pos)).await;
                        // Logical rows only; memory padding is checked by the kernel tests.
                        let width = info.mem_dimensions[1].raw as usize;
                        for row in 0..info.logical_dimensions[0].raw as usize {
                            values.extend_from_slice(
                                &chunk[row * width
                                    ..row * width + info.logical_dimensions[1].raw as usize],
                            );
                        }
                    }
                    // Chunks in row-major chunk order: rows 0-1 cols 0-2, rows 0-1 cols 3-4,
                    // row 2 cols 0-2, row 2 cols 3-4 of the shifted, zero-padded page.
                    assert_eq!(values, [0, 0, 5, 0, 0, 10, 6, 7, 11, 12, 0, 0, 0, 0, 0]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    #[ignore = "requires local Vulkan and WGPU adapters"]
    fn runtime_selects_wgpu_for_the_bounded_u16_tensor_resample() {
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
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap();
        let mut split_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        split_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 3]);
        let input = portable_rechunk_cpu(input, split_size).unwrap();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 2]));
        output_size.chunk_size = Vector::<D2, LocalCoordinate>::from([1, 1]);
        let output = portable_resample_u16_cpu(input, output_size).unwrap();
        let mut runtime = palace_core::runtime::RunTime::build()
            .portable_operator_recorder(Box::new(WgpuRuntimeRecorder::new(device, queue)))
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();
        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let mut values = Vec::new();
                    for index in 0..output.metadata.num_chunks() {
                        let pos =
                            output
                                .metadata
                                .chunk_index(&Vector::<D2, ChunkCoordinate>::from([
                                    (index / 2) as u32,
                                    (index % 2) as u32,
                                ]));
                        values.extend_from_slice(&ctx.submit(output.chunks.request(pos)).await);
                    }
                    assert_eq!(values, [0, 2, 4, 6]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    #[ignore = "requires local Vulkan and WGPU adapters"]
    fn runtime_selects_wgpu_for_the_dynamic_u32_tensor_resample() {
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
        let input: TensorOperator<D2, DType> = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0_u32..8).collect(),
        )
        .unwrap()
        .into();
        let output: TensorOperator<D2, StaticElementType<u32>> = portable_resample_dynamic(
            input,
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 2])),
        )
        .unwrap()
        .try_into()
        .unwrap();
        let mut runtime = palace_core::runtime::RunTime::build()
            .portable_operator_recorder(Box::new(WgpuRuntimeRecorder::new(device, queue)))
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();
        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let pos = output
                        .metadata
                        .chunk_index(&Vector::<D2, ChunkCoordinate>::from([0, 0]));
                    let values = ctx.submit(output.chunks.request(pos)).await;
                    assert_eq!(&*values, [0, 2, 4, 6]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    #[ignore = "requires local Vulkan and WGPU adapters"]
    fn runtime_selects_wgpu_for_bounded_cpu_page_rechunking() {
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
        let input = TensorOperator::from_vec(
            Vector::<D2, GlobalCoordinate>::from([2, 4]),
            (0..8).map(|value| value as u16).collect(),
        )
        .unwrap();
        let mut output_size =
            TensorMetaData::single_chunk(Vector::<D2, GlobalCoordinate>::from([2, 4]));
        output_size.chunk_size = Vector::from([1, 3]);
        let output = portable_rechunk_cpu(input, output_size).unwrap();
        let mut runtime = palace_core::runtime::RunTime::build()
            .portable_operator_recorder(Box::new(WgpuRuntimeRecorder::new(device, queue)))
            .finish(16 * 1024 * 1024, 16 * 1024 * 1024)
            .unwrap();
        runtime
            .resolve(None, false, |ctx, _| {
                let output = &output;
                async move {
                    let mut values = Vec::new();
                    for index in 0..output.metadata.num_chunks() {
                        let page =
                            ctx.submit(output.chunks.request(output.metadata.chunk_index(
                                &Vector::<D2, ChunkCoordinate>::from([
                                    (index / 2) as u32,
                                    (index % 2) as u32,
                                ]),
                            )))
                            .await;
                        values.extend_from_slice(&page);
                    }
                    assert_eq!(values, [0, 1, 2, 3, 0, 0, 4, 5, 6, 7, 0, 0]);
                    Ok(())
                }
                .into()
            })
            .unwrap();
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_resamples_a_non_probe_page() {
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
        let request = PortableOperatorRequest::resample_nearest_1d(901, 902, 8, 3).unwrap();
        assert_eq!(
            WgpuOperatorRecorder::new(&device, &queue)
                .record(request, &[0, 10, 20, 30, 40, 50, 60, 70])
                .unwrap(),
            [0, 20, 50]
        );
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_uses_the_shared_nd_resample_layout() {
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
        let layout = PortableResampleLayout::new(vec![2, 4], vec![2, 2]).unwrap();
        let request = PortableOperatorRequest::resample_nearest_nd(911, 912, &layout).unwrap();
        assert_eq!(
            WgpuOperatorRecorder::new(&device, &queue)
                .record(request, &[0, 1, 2, 3, 4, 5, 6, 7])
                .unwrap(),
            [0, 2, 4, 6]
        );
    }

    /// The affine kernel against the core oracle *and* a hand-written expectation: a 3x5 page
    /// shifted by `(+1, -2)` under `Pad0`, produced as the second output chunk (rows 2..3) in
    /// memory two rows high. Row 2 maps to input row 3, outside, so it is zero and the padding
    /// row is zero; the same layout under `Repeat` instead clamps to the last input row and
    /// its two out-of-range columns to column 0.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_resamples_under_an_explicit_affine_transform() {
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
        let input: Vec<u32> = (0..15).collect();
        let mut shift = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, -2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        for (border, expected_first_row) in [
            (
                palace_core::gpu::PortableResampleBorder::Pad0,
                [0, 0, 0, 0, 0],
            ),
            (
                palace_core::gpu::PortableResampleBorder::Repeat,
                [10, 10, 10, 11, 12],
            ),
        ] {
            let layout = palace_core::gpu::PortableAffineResampleLayout::with_output_chunk(
                vec![3, 5],
                vec![3, 5],
                shift,
                border,
                vec![2, 0],
                vec![1, 5],
                vec![2, 5],
            )
            .unwrap();
            let request = PortableOperatorRequest::resample_affine_nd(951, 952, &layout).unwrap();
            let recorded = recorder.record(request, &input).unwrap();
            assert_eq!(recorded, layout.resample_words(&input).unwrap());
            let mut expected = expected_first_row.to_vec();
            expected.extend([0; 5]);
            assert_eq!(recorded, expected, "{border:?}");
        }
        // The whole page under a centre-based half-scale on the fast axis: exact halves must
        // round up on the GPU exactly as in the oracle.
        shift = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let layout = palace_core::gpu::PortableAffineResampleLayout::new(
            vec![3, 5],
            vec![3, 8],
            shift,
            palace_core::gpu::PortableResampleBorder::Repeat,
        )
        .unwrap();
        let request = PortableOperatorRequest::resample_affine_nd(953, 954, &layout).unwrap();
        let recorded = recorder.record(request, &input).unwrap();
        assert_eq!(recorded, layout.resample_words(&input).unwrap());
        assert_eq!(&recorded[..8], &[0, 1, 1, 2, 2, 3, 3, 4]);
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_uses_resample_chunk_origin_and_padding() {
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
        let layout =
            PortableResampleLayout::with_output_chunk(vec![4], vec![4], vec![2], vec![1], vec![2])
                .unwrap();
        let request = PortableOperatorRequest::resample_nearest_nd(941, 942, &layout).unwrap();
        assert_eq!(
            WgpuOperatorRecorder::new(&device, &queue)
                .record(request, &[10, 11, 12, 13])
                .unwrap(),
            [12, 0]
        );
    }

    /// A rechunk whose whole input exceeds the portable page bound, replayed window by window
    /// through the **existing** bounded kernel — no new shader — and assembled.
    ///
    /// This is the point of the streaming split: the kernel stays fixed-binding and page-bounded
    /// while the source it can serve grows. The assembled frame is held to the stream's own CPU
    /// reference, and the fixture is checked to genuinely exceed the single-window bound so it
    /// cannot pass by accident.
    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_replays_a_streaming_rechunk_window_by_window() {
        // Each slice is 400 x 700 = 280 000 words, so three rows fit one page and four do not.
        let input = vec![6_u32, 400, 700];
        let begin = vec![1_u32, 0, 0];
        let logical = vec![4_u32, 400, 700];
        let memory = vec![5_u32, 400, 700];
        assert!(
            PortableRechunkLayout::with_memory_dimensions(
                input.clone(),
                begin.clone(),
                logical.clone(),
                memory.clone()
            )
            .is_none(),
            "this fixture must exceed the single-window bound"
        );
        let stream =
            palace_core::gpu::PortableRechunkStream::new(input.clone(), begin, logical, memory)
                .unwrap();
        assert!(
            stream.windows().len() > 1,
            "the fixture must actually split"
        );

        let source = (0..(6 * 400 * 700) as u32)
            .map(|word| word.wrapping_mul(2_654_435_761))
            .collect::<Vec<_>>();
        // Reference built from the layout's definition, *not* from the stream. Using
        // `stream.rechunk_words` here would move with any error in the stream's own offsets and
        // the comparison would prove nothing about the decomposition — a mutation dropping
        // `output_begin` from the input offset passes against that oracle and fails against this
        // one.
        let expected = (0..5 * 400 * 700)
            .map(|index| {
                let fast = index % 700;
                let middle = (index / 700) % 400;
                let slow = index / (700 * 400);
                if slow >= 4 {
                    0
                } else {
                    source[((1 + slow) * 400 + middle) * 700 + fast]
                }
            })
            .collect::<Vec<u32>>();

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

        // Split-axis padding is the caller's to zero-fill, exactly as the contract states.
        let mut assembled = vec![0_u32; stream.output_words()];
        for (index, window) in stream.windows().iter().enumerate() {
            let layout = window.layout();
            let request = PortableOperatorRequest::rechunk_nd(
                3_000 + index as u64,
                4_000 + index as u64,
                layout,
            )
            .unwrap();
            let slice =
                &source[window.input_offset()..window.input_offset() + layout.input_words()];
            let produced = recorder.record(request, slice).unwrap();
            assert_eq!(produced.len(), layout.output_words());
            assembled[window.output_offset()..window.output_offset() + produced.len()]
                .copy_from_slice(&produced);
        }
        assert_eq!(assembled.len(), expected.len());
        assert_eq!(assembled, expected);
        // The padding row really is untouched zero, not merely equal by luck.
        assert!(
            assembled[4 * 400 * 700..].iter().all(|word| *word == 0),
            "split-axis padding must stay zero"
        );
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_extracts_a_shared_nd_rechunk_layout() {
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
        let layout = PortableRechunkLayout::new(vec![2, 4], vec![1, 1], vec![1, 2]).unwrap();
        let request = PortableOperatorRequest::rechunk_nd(921, 922, &layout).unwrap();
        assert_eq!(
            WgpuOperatorRecorder::new(&device, &queue)
                .record(request, &[0, 1, 2, 3, 4, 5, 6, 7])
                .unwrap(),
            [5, 6]
        );
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_extracts_the_shared_orthogonal_slice_layout() {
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
        let source = (0..24).collect::<Vec<_>>();
        for (axis, slice, memory, expected) in [
            (
                0,
                1,
                [3, 5],
                vec![12, 13, 14, 15, 0, 16, 17, 18, 19, 0, 20, 21, 22, 23, 0],
            ),
            (1, 2, [2, 4], vec![8, 9, 10, 11, 20, 21, 22, 23]),
            (2, 3, [2, 3], vec![3, 7, 11, 15, 19, 23]),
        ] {
            let layout =
                PortableOrthogonalSliceLayout::new([2, 3, 4], axis, slice, memory).unwrap();
            let request = PortableOperatorRequest::slice_orthogonal(
                951 + axis as u64 * 2,
                952 + axis as u64 * 2,
                &layout,
            )
            .unwrap();
            assert_eq!(recorder.record(request, &source).unwrap(), expected);
        }
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_slice_matches_cpu_across_four_scalar_pages() {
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
        let layout = PortableOrthogonalSliceLayout::new([2, 2, 1], 2, 0, [2, 2]).unwrap();
        let pages = (0..4)
            .map(|word| PortableTensorPage::new(word as u64 + 1, vec![word]).unwrap())
            .collect::<Vec<_>>();
        let cpu = layout.slice_page_words(&pages).unwrap();
        let gpu = WgpuOperatorRecorder::new(&device, &queue)
            .record_orthogonal_slice_pages(&layout, &pages)
            .unwrap();

        assert_eq!(gpu, cpu);
    }

    #[test]
    #[ignore = "requires a local WGPU adapter"]
    fn bounded_wgpu_recorder_zero_fills_partial_rechunk_memory() {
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
        let layout = PortableRechunkLayout::with_memory_dimensions(
            vec![2, 4],
            vec![1, 2],
            vec![1, 2],
            vec![2, 3],
        )
        .unwrap();
        let request = PortableOperatorRequest::rechunk_nd(931, 932, &layout).unwrap();
        assert_eq!(
            WgpuOperatorRecorder::new(&device, &queue)
                .record(request, &[0, 1, 2, 3, 4, 5, 6, 7])
                .unwrap(),
            [6, 7, 0, 0, 0, 0]
        );
    }
}
