use std::{io::BufReader, path::PathBuf};
use std::{mem::MaybeUninit, rc::Rc};

use ash::vk;
use id::Id;

use std::fs::File;
use std::io::BufWriter;

use palace_core::dtypes::StaticElementType;
use palace_core::operators::tensor::{FrameOperator, ImageOperator};
use palace_core::{
    data::Vector,
    dim::*,
    gpu::{Access, Stage},
    operator::OperatorNetworkNode,
    storage::DataVersionType,
    task::OpaqueTaskContext,
    vulkan::{memory::copy_to_cpu, DstBarrierInfo, SrcBarrierInfo},
};

/// A completed CPU-resident Palace colour frame before any image-file encoding.
///
/// This keeps the regular Palace storage/readback path available to callers that need a frame
/// transport other than PNG. It deliberately carries only colour today; a renderer-owned depth
/// attachment requires a separate operator and must not be fabricated from raster pixels.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RgbaFrame {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl RgbaFrame {
    /// Creates a complete, tightly-packed eight-bit RGBA frame.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self, palace_core::Error> {
        if width == 0 || height == 0 {
            return Err("RGBA frame dimensions must be non-zero".into());
        }
        let expected = usize::try_from(width)
            .ok()
            .and_then(|width| width.checked_mul(height as usize))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| "RGBA frame dimensions overflow usize".to_owned())?;
        if pixels.len() != expected {
            return Err(format!(
                "RGBA frame has {} bytes; {width}×{height} requires {expected}",
                pixels.len()
            )
            .into());
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    pub fn into_pixels(self) -> Vec<u8> {
        self.pixels
    }
}

/// A CPU-resident `f32` first-opacity ray-distance attachment paired with a frame.
///
/// Values are in the renderer's physical camera-ray units. A finite value must be non-negative;
/// positive infinity is the only non-finite value permitted and denotes a ray with no opacity
/// contribution. Keeping this validation at the readback boundary prevents a future Vulkan
/// attachment from becoming an accidental unbounded annotation-picking input.
#[derive(Clone, Debug, PartialEq)]
pub struct RayDistanceFrame {
    width: u32,
    height: u32,
    distances: Vec<f32>,
}

impl RayDistanceFrame {
    pub fn new(width: u32, height: u32, distances: Vec<f32>) -> Result<Self, palace_core::Error> {
        if width == 0 || height == 0 {
            return Err("ray-distance frame dimensions must be non-zero".into());
        }
        let expected = usize::try_from(width)
            .ok()
            .and_then(|width| width.checked_mul(height as usize))
            .ok_or_else(|| "ray-distance frame dimensions overflow usize".to_owned())?;
        if distances.len() != expected {
            return Err(format!(
                "ray-distance frame has {} values; {width}×{height} requires {expected}",
                distances.len()
            )
            .into());
        }
        if let Some((index, value)) =
            distances.iter().copied().enumerate().find(|(_, value)| {
                !((value.is_finite() && *value >= 0.0) || *value == f32::INFINITY)
            })
        {
            return Err(format!(
                "ray-distance frame value {index} must be non-negative finite or +infinity, got {value}"
            )
            .into());
        }
        Ok(Self {
            width,
            height,
            distances,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn distances(&self) -> &[f32] {
        &self.distances
    }

    pub fn into_distances(self) -> Vec<f32> {
        self.distances
    }
}

/// Completed colour and optional depth surfaces from one render request.
///
/// Generic image operators can construct this with `None`. Palace's raycaster supplies
/// `Some(RayDistanceFrame)` from its own `f32` surface; callers never infer it from PNG pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameAttachments {
    color: RgbaFrame,
    ray_distance: Option<RayDistanceFrame>,
}

/// One Palace progressive result and the version of the color operator that produced it.
pub struct VersionedFrameAttachments {
    pub attachments: FrameAttachments,
    pub version: DataVersionType,
}

impl FrameAttachments {
    pub fn new(
        color: RgbaFrame,
        ray_distance: Option<RayDistanceFrame>,
    ) -> Result<Self, palace_core::Error> {
        if let Some(depth) = &ray_distance {
            if (depth.width, depth.height) != (color.width, color.height) {
                return Err(format!(
                    "ray-distance attachment is {}×{} but colour frame is {}×{}",
                    depth.width, depth.height, color.width, color.height
                )
                .into());
            }
        }
        Ok(Self {
            color,
            ray_distance,
        })
    }

    pub fn color(&self) -> &RgbaFrame {
        &self.color
    }

    pub fn ray_distance(&self) -> Option<&RayDistanceFrame> {
        self.ray_distance.as_ref()
    }

    pub fn into_parts(self) -> (RgbaFrame, Option<RayDistanceFrame>) {
        (self.color, self.ray_distance)
    }

    /// Convert a renderer-owned colour/depth pair into Palace core's backend-neutral portable
    /// frame value. Colour-only image operators deliberately return `None`: no depth may be
    /// inferred from PNG pixels or supplied by a transport client.
    pub fn portable_frame_attachments(&self) -> Option<palace_core::gpu::PortableFrameAttachments> {
        let depth = self.ray_distance()?;
        palace_core::gpu::PortableFrameAttachments::new(
            self.color.width,
            self.color.height,
            self.color.pixels.clone(),
            depth.distances.clone(),
        )
    }
}

/// File-format representations of one completed frame request.
///
/// `color_png` is always present because every frame has display colour. `ray_distance_pfm` is
/// present only when the renderer supplied the validated first-opacity attachment. Keeping the
/// two values together makes it impossible for a transport caller to accidentally encode depth
/// from a different frame or silently discard an available attachment.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EncodedFrameAttachments {
    color_png: Vec<u8>,
    ray_distance_pfm: Option<Vec<u8>>,
}

impl EncodedFrameAttachments {
    pub fn color_png(&self) -> &[u8] {
        &self.color_png
    }

    pub fn ray_distance_pfm(&self) -> Option<&[u8]> {
        self.ray_distance_pfm.as_deref()
    }

    pub fn into_parts(self) -> (Vec<u8>, Option<Vec<u8>>) {
        (self.color_png, self.ray_distance_pfm)
    }
}

pub async fn write<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    input: &'inv ImageOperator<StaticElementType<Vector<D4, u8>>>,
    path: PathBuf,
) -> Result<(), palace_core::Error> {
    let encoded = encode(ctx, input).await?;
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    std::io::Write::write_all(&mut writer, &encoded)?;
    Ok(())
}

/// Encodes a completed Palace frame as an in-memory RGBA PNG.
///
/// This is the frame-server and embedded-webview boundary: it requests the image through the
/// regular CPU storage path, rather than exposing a Vulkan swapchain image or a platform window.
/// Callers that want a file can use [`write`].
pub async fn encode<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    input: &'inv ImageOperator<StaticElementType<Vector<D4, u8>>>,
) -> Result<Vec<u8>, palace_core::Error> {
    let attachments = read_attachments(ctx, input).await?;
    Ok(encode_attachments(&attachments).into_parts().0)
}

/// Resolves the completed colour surface and any renderer-provided attachments for one frame.
///
/// Generic image operators do not imply a distance surface, so this path truthfully returns
/// `None`. Raycast callers use [`read_raycast_attachments`] for the renderer-owned paired
/// surface instead of inferring depth from encoded colour.
pub async fn read_attachments<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    input: &'inv ImageOperator<StaticElementType<Vector<D4, u8>>>,
) -> Result<FrameAttachments, palace_core::Error> {
    FrameAttachments::new(read_rgba(ctx, input).await?, None)
}

/// Resolve a colour frame and retain it on the Palace Vulkan device, returning only its
/// progressive version. This is the refinement primitive for remote renderers: intermediate
/// passes must advance Palace residency without copying a full image to the CPU merely to learn
/// whether the frame is final.
pub async fn resolve_gpu_version<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    input: &'inv FrameOperator,
) -> Result<DataVersionType, palace_core::Error> {
    if input.metadata.dimensions != input.metadata.chunk_size.global() {
        return Err("GPU-only frame resolution requires one complete image chunk".into());
    }
    let device = ctx.first_device();
    let chunk = input.metadata.chunk_index(&Vector::fill(0.into()));
    let image = ctx
        .submit(input.chunks.request_gpu(
            device.id,
            chunk,
            DstBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_READ),
        ))
        .await;
    Ok(image.version)
}

/// Resolve colour plus its version without requesting the raycaster's depth state cache.
pub async fn read_colour_attachments_versioned<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    input: &'inv FrameOperator,
) -> Result<VersionedFrameAttachments, palace_core::Error> {
    let (color, version) = read_rgba_versioned(ctx, input).await?;
    Ok(VersionedFrameAttachments {
        attachments: FrameAttachments::new(color, None)?,
        version,
    })
}

/// Resolves the paired surfaces produced by Palace's raycaster.
///
/// Unlike [`read_attachments`], this function is specific to the raycast operator: it reads the
/// independent `state_depth` surface owned by that exact colour operator after resolving its
/// colour frame. A different image operator has no such surface and must use the colour-only
/// helper instead.
pub async fn read_raycast_attachments<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    color_input: &'inv FrameOperator,
    raycast_producer: &'inv FrameOperator,
) -> Result<FrameAttachments, palace_core::Error> {
    Ok(
        read_raycast_attachments_versioned(ctx, color_input, raycast_producer)
            .await?
            .attachments,
    )
}

pub async fn read_raycast_attachments_versioned<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    color_input: &'inv FrameOperator,
    raycast_producer: &'inv FrameOperator,
) -> Result<VersionedFrameAttachments, palace_core::Error> {
    let metadata = raycast_producer.metadata;
    let device = ctx.first_device();
    // State-cache pages use the raycaster's fixed output chunk allocation; only the leading
    // physical frame extent is visible for a smaller edge chunk.
    let cache_values = metadata.chunk_size.hmul();
    let layout = std::alloc::Layout::array::<f32>(cache_values)?;
    // Reserve the producer-owned cache before its colour request is scheduled. The raycaster
    // will then observe this same allocation as `Existing`, rather than a later reader creating
    // a second cache generation after the producer has finished. A fresh surface starts at the
    // explicit no-hit sentinel so pixels the progressive pass has not reached remain valid.
    let mut states = Vec::with_capacity(metadata.num_chunks());
    for chunk_id in metadata.chunk_indices() {
        let state = ctx
            .submit(ctx.access_state_cache_gpu_for(
                device,
                raycast_producer.chunks.descriptor().id,
                chunk_id,
                "state_depth",
                layout,
            ))
            .await;
        let state = state.init(|state| {
            device.with_cmd_buffer(|cmd| unsafe {
                device.functions().cmd_fill_buffer(
                    cmd.raw(),
                    state.buffer,
                    0,
                    vk::WHOLE_SIZE,
                    0x7F80_0000,
                );
            });
        });
        states.push((chunk_id, state));
    }
    ctx.submit(device.barrier(
        SrcBarrierInfo::from_semantics(Stage::TRANSFER, Access::TRANSFER_WRITE),
        DstBarrierInfo::from_semantics(
            Stage::COMPUTE_SHADER,
            Access::SHADER_READ | Access::SHADER_WRITE,
        ),
    ))
    .await;
    let (color, version) = read_rgba_versioned(ctx, color_input).await?;
    let visible_values = usize::try_from(color.width())
        .ok()
        .and_then(|width| width.checked_mul(color.height() as usize))
        .ok_or_else(|| "ray-distance dimensions overflow usize".to_owned())?;
    let mut distances = vec![f32::INFINITY; visible_values];
    ctx.submit(device.barrier(
        SrcBarrierInfo::from_semantics(Stage::COMPUTE_SHADER, Access::SHADER_WRITE),
        DstBarrierInfo::from_semantics(Stage::TRANSFER, Access::TRANSFER_READ),
    ))
    .await;
    let visible_width = color.width() as usize;
    for (chunk_id, state) in states {
        let info = metadata.chunk_info(chunk_id);
        let mut raw = Vec::<MaybeUninit<f32>>::with_capacity(cache_values);
        // The GPU copy writes every byte before the values are read below.
        unsafe {
            raw.set_len(cache_values);
            copy_to_cpu(ctx, device, state.buffer, layout, raw.as_mut_ptr().cast()).await;
        }
        // Palace stores image vectors internally as `[height, width]`; the D2 accessors expose
        // those as `.y()` and `.x()` respectively. Each producer chunk has its own padded row,
        // so stitch only its logical rectangle into the complete transport frame.
        let physical_width = info.mem_dimensions.x().raw as usize;
        let logical_width = info.logical_dimensions.x().raw as usize;
        let logical_height = info.logical_dimensions.y().raw as usize;
        let row_begin = info.begin.y().raw as usize;
        let column_begin = info.begin.x().raw as usize;
        for local_row in 0..logical_height {
            let source = local_row * physical_width;
            let destination = (row_begin + local_row) * visible_width + column_begin;
            for column in 0..logical_width {
                distances[destination + column] = unsafe { raw[source + column].assume_init() };
            }
        }
    }
    debug_assert_eq!(distances.len(), visible_values);
    // A progressive render may have colour ready while its auxiliary cache is still
    // incomplete. Never turn uninitialized GPU bytes into a transport attachment:
    // retain the established colour frame and emit depth only after full validation.
    let ray_distance = RayDistanceFrame::new(color.width(), color.height(), distances)?;
    Ok(VersionedFrameAttachments {
        attachments: FrameAttachments::new(color, Some(ray_distance))?,
        version,
    })
}

/// Encodes a CPU-resident [`RgbaFrame`] as a lossless eight-bit RGBA PNG.
pub fn encode_rgba(frame: &RgbaFrame) -> Vec<u8> {
    encode_rgba_png(frame.width, frame.height, &frame.pixels)
}

/// Encode a CPU-resident frame as lossless WebP for browser transport.
///
/// Volume-rendered colour is continuous-tone data and lossless WebP is generally much smaller
/// than PNG while retaining the exact RGBA bytes. Callers can therefore reduce wire and base64
/// work without changing scientific display values.
pub fn encode_rgba_webp(frame: &RgbaFrame) -> Result<Vec<u8>, String> {
    encode_rgba_webp_parts(frame.width, frame.height, &frame.pixels)
}

/// Lossless WebP encoding for an already validated tightly packed RGBA surface.
pub fn encode_rgba_webp_parts(width: u32, height: u32, pixels: &[u8]) -> Result<Vec<u8>, String> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(height as usize))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| "WebP frame dimensions overflow usize".to_owned())?;
    if width == 0 || height == 0 || pixels.len() != expected {
        return Err(format!(
            "WebP RGBA frame has {} bytes; {width}×{height} requires {expected}",
            pixels.len()
        ));
    }
    let mut encoded = Vec::new();
    image_webp::WebPEncoder::new(&mut encoded)
        .encode(pixels, width, height, image_webp::ColorType::Rgba8)
        .map_err(|error| format!("lossless WebP encoding failed: {error}"))?;
    Ok(encoded)
}

/// Encode an RGBA frame with libwebp's lossy encoder.
///
/// This is intentionally a transport-only primitive for short-lived interactive previews. The
/// settled renderer continues to use [`encode_rgba_webp_parts`], preserving exact display bytes.
#[cfg(not(target_arch = "wasm32"))]
pub fn encode_rgba_webp_lossy_parts(
    width: u32,
    height: u32,
    pixels: &[u8],
    quality: f32,
) -> Result<Vec<u8>, String> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(height as usize))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| "WebP frame dimensions overflow usize".to_owned())?;
    if width == 0 || height == 0 || pixels.len() != expected {
        return Err(format!(
            "WebP RGBA frame has {} bytes; {width}×{height} requires {expected}",
            pixels.len()
        ));
    }
    if !quality.is_finite() || !(0.0..=100.0).contains(&quality) {
        return Err("lossy WebP quality must be finite and in 0..=100".into());
    }
    let mut config = webp::WebPConfig::new()
        .map_err(|_| "libwebp could not initialize an encoder configuration".to_owned())?;
    config.lossless = 0;
    config.quality = quality;
    // Method zero is libwebp's explicitly documented fast path. Interactive frames are
    // supersedable; spending tens of milliseconds searching for a smaller bitstream increases
    // both latency and stale work.
    config.method = 0;
    config.pass = 1;
    config.segments = 1;
    config.thread_level = 1;
    config.alpha_quality = 70;
    webp::Encoder::from_rgba(pixels, width, height)
        .encode_advanced(&config)
        .map(|memory| memory.to_vec())
        .map_err(|error| format!("lossy WebP encoding failed: {error:?}"))
}

#[cfg(target_arch = "wasm32")]
pub fn encode_rgba_webp_lossy_parts(
    _width: u32,
    _height: u32,
    _pixels: &[u8],
    _quality: f32,
) -> Result<Vec<u8>, String> {
    Err("lossy WebP encoding is unavailable on wasm32".into())
}

/// Encodes all surfaces supplied by one completed render request.
///
/// The PNG is intentionally colour-only. A genuine first-opacity attachment travels beside it
/// as PFM so its physical `f32` values and `+∞` no-hit sentinel cannot be conflated with display
/// alpha. A colour-only Palace raycaster produces `None` here rather than a fabricated sidecar.
pub fn encode_attachments(attachments: &FrameAttachments) -> EncodedFrameAttachments {
    // Retain colour-only image-operator behaviour, but make the paired path use the same
    // backend-neutral value consumed by the native portable renderer.
    attachments
        .portable_frame_attachments()
        .as_ref()
        .map(encode_portable_frame_attachments)
        .unwrap_or_else(|| EncodedFrameAttachments {
            color_png: encode_rgba(attachments.color()),
            ray_distance_pfm: None,
        })
}

/// Encodes a backend-neutral completed frame for the PNG+PFM transport boundary.
///
/// This deliberately accepts only the paired core frame contract: callers cannot encode a
/// browser- or transport-supplied depth surface beside unrelated colour. Vulkan readback and
/// native WGPU output therefore take the same encoding path once their renderer-owned surfaces
/// have been validated.
pub fn encode_portable_frame_attachments(
    attachments: &palace_core::gpu::PortableFrameAttachments,
) -> EncodedFrameAttachments {
    EncodedFrameAttachments {
        color_png: encode_rgba_png(attachments.width, attachments.height, &attachments.rgba),
        ray_distance_pfm: Some(encode_ray_distance_pfm_values(
            attachments.width,
            attachments.height,
            &attachments.first_opacity_distance,
        )),
    }
}

/// Encode only display colour from a paired portable frame.
///
/// Depth can be required transiently for occlusion while still being absent from the transport
/// contract. This avoids formatting and copying a multi-megabyte PFM that the caller will
/// immediately discard.
pub fn encode_portable_frame_color(
    attachments: &palace_core::gpu::PortableFrameAttachments,
) -> EncodedFrameAttachments {
    EncodedFrameAttachments {
        color_png: encode_rgba_png(attachments.width, attachments.height, &attachments.rgba),
        ray_distance_pfm: None,
    }
}

/// Encode the paired depth sidecar only when it belongs to the caller's transport contract.
pub fn encode_portable_for_transport(
    attachments: &palace_core::gpu::PortableFrameAttachments,
    wants_depth: bool,
) -> EncodedFrameAttachments {
    if wants_depth {
        encode_portable_frame_attachments(attachments)
    } else {
        encode_portable_frame_color(attachments)
    }
}

/// Encodes a first-opacity attachment as a little-endian grayscale PFM sidecar.
///
/// PFM preserves the attachment's `f32` physical ray distances, including the explicit `+∞`
/// no-hit value, without quantizing it into the display PNG. Rows are written bottom-to-top as
/// required by the PFM convention. The sidecar is transport data, not a display image.
pub fn encode_ray_distance_pfm(frame: &RayDistanceFrame) -> Vec<u8> {
    encode_ray_distance_pfm_values(frame.width, frame.height, &frame.distances)
}

fn encode_ray_distance_pfm_values(width: u32, height: u32, distances: &[f32]) -> Vec<u8> {
    debug_assert_eq!(distances.len(), width as usize * height as usize);
    let mut encoded = format!("Pf\n{width} {height}\n-1.0\n").into_bytes();
    for row in distances.chunks_exact(width as usize).rev() {
        for distance in row {
            encoded.extend_from_slice(&distance.to_le_bytes());
        }
    }
    encoded
}

/// Resolves one complete Palace RGBA frame through its normal CPU storage path.
///
/// `input` must be rechunked to a single image chunk. This is the same requirement as PNG
/// encoding, made explicit so frame streaming and later multi-attachment readback share the
/// exact resolution boundary.
pub async fn read_rgba<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    input: &'inv ImageOperator<StaticElementType<Vector<D4, u8>>>,
) -> Result<RgbaFrame, palace_core::Error> {
    Ok(read_rgba_versioned(ctx, input).await?.0)
}

async fn read_rgba_versioned<'cref, 'inv: 'cref, 'op: 'inv>(
    ctx: OpaqueTaskContext<'cref, 'inv>,
    input: &'inv ImageOperator<StaticElementType<Vector<D4, u8>>>,
) -> Result<(RgbaFrame, DataVersionType), palace_core::Error> {
    let m = input.metadata;

    if m.dimensions != m.chunk_size.global() {
        return Err("Image must consist of a single chunk".into());
    }

    let chunk_id = input.metadata.chunk_index(&Vector::fill(0.into()));
    let device = ctx.first_device();
    // Read the completed frame directly into its owned transport allocation. Asking Palace for a
    // CPU chunk first would allocate/cache a second full frame, copy staging into it, then copy it
    // again into `RgbaFrame`. The frame server cannot borrow runtime storage across requests, so
    // that intermediate cache has no reuse value.
    let img = ctx
        .submit(input.chunks.request_gpu(
            device.id,
            chunk_id,
            DstBarrierInfo::from_semantics(Stage::TRANSFER, Access::TRANSFER_READ),
        ))
        .await;
    let version = img.version;
    let byte_count = m.dimensions.hmul() * std::mem::size_of::<Vector<D4, u8>>();
    let layout = std::alloc::Layout::array::<u8>(byte_count)?;
    let mut data = vec![0_u8; byte_count];
    // `copy_to_cpu` writes the complete requested layout after waiting for the transfer fence.
    unsafe {
        copy_to_cpu(ctx, device, img.buffer, layout, data.as_mut_ptr().cast()).await;
    }
    Ok((
        RgbaFrame::new(m.dimensions.raw().x(), m.dimensions.raw().y(), data)?,
        version,
    ))
}

fn encode_rgba_png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    assert_eq!(pixels.len(), width as usize * height as usize * 4);
    let mut encoded = Vec::new();
    let mut encoder = png::Encoder::new(&mut encoded, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_gamma(png::ScaledFloat::new(1.0));
    let source_chromaticities = png::SourceChromaticities::new(
        // Using unscaled instantiation here
        (0.31270, 0.32900),
        (0.64000, 0.33000),
        (0.30000, 0.60000),
        (0.15000, 0.06000),
    );
    encoder.set_source_chromaticities(source_chromaticities);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(pixels).unwrap();
    drop(writer);
    encoded
}

pub fn read<'cref, 'inv: 'cref, 'op: 'inv>(
    path: PathBuf,
) -> Result<FrameOperator, palace_core::Error> {
    let id = Id::from_data(path.to_string_lossy().as_bytes());

    let file = File::open(path)?;
    let r = BufReader::new(file);

    let mut decoder = png::Decoder::new(r);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().unwrap();

    let mut buf = vec![0; reader.output_buffer_size()];

    let info = reader.next_frame(&mut buf)?;
    let dimensions = [info.height, info.width].into();

    let bytes = &buf[..info.buffer_size()];
    if info.bit_depth != png::BitDepth::Eight {
        return Err(format!(
            "PNG output must be normalized to 8 bits, got {:?}",
            info.bit_depth
        )
        .into());
    }

    match info.color_type {
        png::ColorType::Grayscale => {
            let pixels = bytes
                .iter()
                .copied()
                .map(|value| Vector::<D4, u8>::from([value, value, value, 255]))
                .collect::<Rc<[Vector<D4, u8>]>>();
            FrameOperator::from_rc_with_id(dimensions, pixels, id)
        }
        // Palette data is expanded by `normalize_to_color8`; retain an error instead of using a
        // palette index as a colour should a future decoder configuration change that contract.
        png::ColorType::Indexed => {
            return Err("PNG palette data was not expanded to RGB".into());
        }
        png::ColorType::GrayscaleAlpha => {
            if bytes.len() % 2 != 0 {
                return Err("grayscale-alpha PNG byte count is not pixel aligned".into());
            }
            let pixels = bytes
                .chunks_exact(2)
                .map(|value| Vector::<D4, u8>::from([value[0], value[0], value[0], value[1]]))
                .collect::<Rc<[Vector<D4, u8>]>>();
            FrameOperator::from_rc_with_id(dimensions, pixels, id)
        }
        png::ColorType::Rgb => {
            if bytes.len() % 3 != 0 {
                return Err("RGB PNG byte count is not pixel aligned".into());
            }
            let pixels = bytes
                .chunks(3)
                .map(|v| Vector::<D4, u8>::from([v[0], v[1], v[2], 255]))
                .collect::<Rc<[Vector<D4, u8>]>>();

            FrameOperator::from_rc_with_id(dimensions, pixels, id)
        }
        png::ColorType::Rgba => {
            let pixels = bytemuck::cast_slice::<_, Vector<D4, u8>>(bytes);
            FrameOperator::from_rc_with_id(dimensions, pixels.into(), id)
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(target_arch = "wasm32"))]
    use super::encode_rgba_webp_lossy_parts;
    use super::{
        encode_attachments, encode_portable_frame_attachments, encode_portable_frame_color,
        encode_ray_distance_pfm, encode_rgba_png, encode_rgba_webp_parts, FrameAttachments,
        RayDistanceFrame, RgbaFrame,
    };
    use std::{
        fs,
        sync::atomic::{AtomicUsize, Ordering},
    };

    static TEMP_PNG_COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temporary_png_path(kind: &str) -> std::path::PathBuf {
        let sequence = TEMP_PNG_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "palace-png-{kind}-{}-{sequence}.png",
            std::process::id()
        ))
    }

    fn write_test_png(path: &std::path::Path, color: png::ColorType, pixels: &[u8]) {
        let mut encoded = Vec::new();
        let mut encoder = png::Encoder::new(&mut encoded, 2, 1);
        encoder.set_color(color);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(pixels).unwrap();
        drop(writer);
        fs::write(path, encoded).unwrap();
    }

    #[test]
    fn encodes_a_valid_rgba_png_in_memory() {
        let pixels = [10, 20, 30, 255, 40, 50, 60, 128];
        let encoded = encode_rgba_png(2, 1, &pixels);

        let decoder = png::Decoder::new(std::io::Cursor::new(encoded));
        let mut reader = decoder.read_info().unwrap();
        let mut output = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut output).unwrap();

        assert_eq!(info.width, 2);
        assert_eq!(info.height, 1);
        assert_eq!(&output[..info.buffer_size()], &pixels);
    }

    #[test]
    fn encodes_a_lossless_rgba_webp_in_memory() {
        let pixels = [10, 20, 30, 255, 40, 50, 60, 128];
        let encoded = encode_rgba_webp_parts(2, 1, &pixels).unwrap();
        assert_eq!(&encoded[..4], b"RIFF");
        assert_eq!(&encoded[8..12], b"WEBP");

        let reader = std::io::BufReader::new(std::io::Cursor::new(encoded));
        let mut decoder = image_webp::WebPDecoder::new(reader).unwrap();
        assert_eq!(decoder.dimensions(), (2, 1));
        assert!(decoder.has_alpha());
        assert!(!decoder.is_lossy());
        let mut output = vec![0; decoder.output_buffer_size().unwrap()];
        decoder.read_image(&mut output).unwrap();
        assert_eq!(output, pixels);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn encodes_a_lossy_rgba_webp_for_interactive_transport() {
        let pixels = [10, 20, 30, 255, 220, 180, 60, 255];
        let encoded = encode_rgba_webp_lossy_parts(2, 1, &pixels, 78.0).unwrap();
        assert_eq!(&encoded[..4], b"RIFF");
        assert_eq!(&encoded[8..12], b"WEBP");

        let reader = std::io::BufReader::new(std::io::Cursor::new(encoded));
        let mut decoder = image_webp::WebPDecoder::new(reader).unwrap();
        assert_eq!(decoder.dimensions(), (2, 1));
        assert!(decoder.is_lossy());
    }

    #[test]
    fn rgba_frame_keeps_dimensions_with_unencoded_pixels() {
        let frame = RgbaFrame::new(1, 1, vec![1, 2, 3, 4]).unwrap();
        assert_eq!(
            frame.width() * frame.height() * 4,
            frame.pixels().len() as u32
        );
        assert!(RgbaFrame::new(1, 1, vec![1, 2, 3]).is_err());
        assert!(RgbaFrame::new(0, 1, vec![]).is_err());
    }

    #[test]
    fn depth_attachment_preserves_infinity_but_rejects_invalid_gpu_values() {
        let depth = RayDistanceFrame::new(2, 1, vec![0.25, f32::INFINITY]).unwrap();
        assert_eq!(depth.width(), 2);
        assert_eq!(depth.height(), 1);
        assert_eq!(depth.distances(), &[0.25, f32::INFINITY]);
        assert!(RayDistanceFrame::new(1, 1, vec![f32::NAN]).is_err());
        assert!(RayDistanceFrame::new(1, 1, vec![f32::NEG_INFINITY]).is_err());
        assert!(RayDistanceFrame::new(1, 1, vec![-0.25]).is_err());
        assert!(RayDistanceFrame::new(2, 1, vec![0.25]).is_err());
        assert!(RayDistanceFrame::new(0, 1, vec![]).is_err());
    }

    #[test]
    fn portable_frame_conversion_requires_renderer_owned_depth() {
        let color = RgbaFrame::new(1, 1, vec![1, 2, 3, 255]).unwrap();
        assert!(FrameAttachments::new(color.clone(), None)
            .unwrap()
            .portable_frame_attachments()
            .is_none());
        let depth = RayDistanceFrame::new(1, 1, vec![0.5]).unwrap();
        let portable = FrameAttachments::new(color, Some(depth))
            .unwrap()
            .portable_frame_attachments()
            .unwrap();
        assert_eq!(portable.rgba, [1, 2, 3, 255]);
        assert_eq!(portable.first_opacity_distance, [0.5]);
    }

    #[test]
    fn portable_frame_encoding_matches_the_palace_raycast_transport() {
        let color = RgbaFrame::new(2, 1, vec![1, 2, 3, 255, 4, 5, 6, 255]).unwrap();
        let depth = RayDistanceFrame::new(2, 1, vec![0.5, f32::INFINITY]).unwrap();
        let attachments = FrameAttachments::new(color, Some(depth)).unwrap();
        let portable = attachments.portable_frame_attachments().unwrap();

        assert_eq!(
            encode_portable_frame_attachments(&portable),
            encode_attachments(&attachments)
        );
        let colour_only = encode_portable_frame_color(&portable);
        assert!(colour_only.color_png().starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(colour_only.ray_distance_pfm().is_none());
    }

    #[test]
    fn depth_attachment_encodes_a_lossless_little_endian_pfm_sidecar() {
        let depth = RayDistanceFrame::new(2, 2, vec![1.0, 2.0, 3.0, f32::INFINITY]).unwrap();
        let encoded = encode_ray_distance_pfm(&depth);
        let header = b"Pf\n2 2\n-1.0\n";
        assert_eq!(&encoded[..header.len()], header);
        let values = encoded[header.len()..]
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        // PFM stores the bottom row first while `RayDistanceFrame` is top-to-bottom.
        assert_eq!(values, vec![3.0, f32::INFINITY, 1.0, 2.0]);
    }

    #[test]
    fn attachments_require_matching_physical_frame_dimensions() {
        let color = RgbaFrame::new(2, 1, vec![0; 8]).unwrap();
        let depth = RayDistanceFrame::new(2, 1, vec![1.0, f32::INFINITY]).unwrap();
        let attachments = FrameAttachments::new(color.clone(), Some(depth)).unwrap();
        assert_eq!(attachments.color(), &color);
        assert!(attachments.ray_distance().is_some());
        let wrong_size = RayDistanceFrame::new(1, 1, vec![1.0]).unwrap();
        assert!(FrameAttachments::new(color, Some(wrong_size)).is_err());
    }

    #[test]
    fn encoded_attachments_keep_one_colour_frame_paired_with_optional_depth() {
        let color = RgbaFrame::new(2, 1, vec![8; 8]).unwrap();
        let depth = RayDistanceFrame::new(2, 1, vec![0.5, f32::INFINITY]).unwrap();
        let encoded =
            encode_attachments(&FrameAttachments::new(color.clone(), Some(depth)).unwrap());
        assert_eq!(encoded.color_png(), encode_rgba_png(2, 1, color.pixels()));
        assert_eq!(
            encoded.ray_distance_pfm(),
            Some(&b"Pf\n2 1\n-1.0\n\0\0\0?\0\0\x80\x7f"[..])
        );

        let colour_only = encode_attachments(&FrameAttachments::new(color, None).unwrap());
        assert!(colour_only.ray_distance_pfm().is_none());
    }

    #[test]
    fn png_input_accepts_grayscale_and_grayscale_alpha_as_rgba_frames() {
        for (kind, color, pixels) in [
            ("gray", png::ColorType::Grayscale, vec![20, 220]),
            (
                "gray-alpha",
                png::ColorType::GrayscaleAlpha,
                vec![20, 10, 220, 200],
            ),
        ] {
            let path = temporary_png_path(kind);
            write_test_png(&path, color, &pixels);
            let frame = super::read(path.clone()).unwrap();
            fs::remove_file(path).unwrap();
            assert_eq!(frame.metadata.dimensions.raw().x(), 2);
            assert_eq!(frame.metadata.dimensions.raw().y(), 1);
        }
    }
}
