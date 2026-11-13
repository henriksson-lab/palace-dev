//! Backend-owned synchronization vocabulary.
//!
//! Operators describe *why* a resource is used, not which graphics API will execute it. Vulkan
//! conversions deliberately live in `vulkan`; a future wgpu recorder can consume these same
//! values without importing `ash::vk` or emulating explicit barriers.

use std::ops::{BitOr, BitOrAssign};

/// Monotonically increasing submission identity owned by a GPU backend.
///
/// Palace's residency and temporary-resource reclamation need only this ordering relation: an
/// allocation tagged with an epoch may be reused once the backend has completed that epoch.
/// It is deliberately not named after Vulkan command buffers, so wgpu can map it to its own
/// submission indices without leaking an API-specific lifetime model into storage.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SubmissionEpoch(u64);

impl SubmissionEpoch {
    /// The epoch before the first submitted command buffer.
    pub const INITIAL: Self = Self(0);

    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    pub const fn value(self) -> u64 {
        self.0
    }
}

/// Backend-neutral progress needed by Palace storage and task scheduling.
///
/// Resource allocation, command recording, and queue submission remain backend-specific. The
/// shared contract only covers submission order and completion, which is what epoch-aware LRU
/// reuse requires on both Vulkan fences and a future wgpu `SubmissionIndex` implementation.
pub trait SubmissionTracker {
    fn current_submission_epoch(&self) -> SubmissionEpoch;
    fn oldest_completed_submission_epoch(&self) -> SubmissionEpoch;
    fn submission_completed(&self, epoch: SubmissionEpoch) -> bool;
}

/// One trusted physical camera ray and the finite interval an admitted portable volume may use.
/// Direction is unit length, making any first-opacity parameter emitted by a raymarcher a
/// physical distance rather than an implementation-dependent step count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortableRayInterval {
    origin: [f32; 3],
    direction: [f32; 3],
    near: f32,
    far: f32,
}

/// Bounded CPU-oracle input for one portable DVR frame. Each pixel owns exactly one trusted ray
/// and its ordered scalar samples, avoiding accidental cross-frame depth pairing.
#[derive(Clone, Debug)]
pub struct PortableDvrFrameInput {
    pub width: u32,
    pub height: u32,
    rays: Vec<(PortableRayInterval, Vec<(u32, f32, f32)>)>,
}

impl PortableDvrFrameInput {
    pub const MAX_PIXELS: usize = 16 * 1024 * 1024;
    pub const RAY_HEADER_WORDS: usize = 10;
    pub const SAMPLE_WORDS: usize = 3;
    pub fn new(
        width: u32,
        height: u32,
        rays: Vec<(PortableRayInterval, Vec<(u32, f32, f32)>)>,
    ) -> Option<Self> {
        let pixels = usize::try_from(width).ok()?.checked_mul(height as usize)?;
        (width != 0
            && height != 0
            && pixels <= Self::MAX_PIXELS
            && rays.len() == pixels
            && rays.iter().all(|(ray, samples)| {
                samples.len() <= PortableTransferFunction::MAX_DVR_SAMPLES_PER_RAY
                    && samples
                        .iter()
                        .try_fold(
                            ray.near(),
                            |previous_distance, &(_, distance, step_size)| {
                                (distance.is_finite()
                                    && step_size.is_finite()
                                    && step_size >= 0.0
                                    && distance >= previous_distance
                                    && distance <= ray.far())
                                .then_some(distance)
                            },
                        )
                        .is_some()
            }))
        .then_some(Self {
            width,
            height,
            rays,
        })
    }

    pub fn into_parts(self) -> (u32, u32, Vec<(PortableRayInterval, Vec<(u32, f32, f32)>)>) {
        (self.width, self.height, self.rays)
    }

    /// Serializes the admitted packet for static WGPU storage buffers. Every ray header has ten
    /// words (the eight-word ray record plus sample offset/count); each sample has scalar,
    /// physical distance bits, and step-size bits.
    pub fn into_gpu_words(self) -> (u32, u32, Vec<u32>, Vec<u32>) {
        let mut headers = Vec::with_capacity(self.rays.len() * Self::RAY_HEADER_WORDS);
        let mut samples = Vec::new();
        for (ray, ray_samples) in self.rays {
            let offset = u32::try_from(samples.len() / Self::SAMPLE_WORDS)
                .expect("validated portable sample stream");
            let count = u32::try_from(ray_samples.len()).expect("validated portable sample count");
            headers.extend(ray.words());
            headers.extend([offset, count]);
            for (scalar, distance, step) in ray_samples {
                samples.extend([scalar, distance.to_bits(), step.to_bits()]);
            }
        }
        (self.width, self.height, headers, samples)
    }
}

/// A scalar lookup in one of the at-most-four statically bound portable DVR pages.  The location
/// is deliberately a page/word pair rather than a device address, so the CPU oracle and WGPU
/// shader share the same portable indirection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortableDvrPageSample {
    pub page: u32,
    pub word: u32,
    pub distance: f32,
    pub step_size: f32,
}

/// Bounded DVR packet whose scalar values remain in owner-tagged portable pages until the render
/// pass. This is the portable successor to `PortableDvrFrameInput`'s host-expanded scalars.
#[derive(Clone, Debug)]
pub struct PortableDvrPageFrameInput {
    pub width: u32,
    pub height: u32,
    pages: Vec<PortableTensorPage>,
    rays: Vec<(PortableRayInterval, Vec<PortableDvrPageSample>)>,
}

impl PortableDvrPageFrameInput {
    pub const MAX_PAGES: usize = 4;
    pub const SAMPLE_WORDS: usize = 4;

    pub fn new(
        width: u32,
        height: u32,
        pages: Vec<PortableTensorPage>,
        rays: Vec<(PortableRayInterval, Vec<PortableDvrPageSample>)>,
    ) -> Option<Self> {
        let pixels = usize::try_from(width).ok()?.checked_mul(height as usize)?;
        (width != 0
            && height != 0
            && pixels <= PortableDvrFrameInput::MAX_PIXELS
            && !pages.is_empty()
            && pages.len() <= Self::MAX_PAGES
            && pages.iter().enumerate().all(|(index, page)| {
                pages[..index]
                    .iter()
                    .all(|previous| previous.owner() != page.owner())
            })
            && rays.len() == pixels
            && rays.iter().all(|(ray, samples)| {
                samples.len() <= PortableTransferFunction::MAX_DVR_SAMPLES_PER_RAY
                    && samples
                        .iter()
                        .try_fold(ray.near(), |previous, sample| {
                            let page = usize::try_from(sample.page).ok()?;
                            let word = usize::try_from(sample.word).ok()?;
                            (page < pages.len()
                                && word < pages[page].words().len()
                                && sample.distance.is_finite()
                                && sample.step_size.is_finite()
                                && sample.step_size >= 0.0
                                && sample.distance >= previous
                                && sample.distance <= ray.far())
                            .then_some(sample.distance)
                        })
                        .is_some()
            }))
        .then_some(Self {
            width,
            height,
            pages,
            rays,
        })
    }

    pub fn render_cpu(
        &self,
        transfer: &PortableTransferFunction,
        opacity_reference: f32,
    ) -> Option<PortableFrameAttachments> {
        let rays = self
            .rays
            .iter()
            .map(|(ray, samples)| {
                let samples = samples
                    .iter()
                    .map(|sample| {
                        (
                            self.pages[sample.page as usize].words()[sample.word as usize],
                            sample.distance,
                            sample.step_size,
                        )
                    })
                    .collect();
                (*ray, samples)
            })
            .collect();
        transfer.render_dvr_frame(self.width, self.height, rays, opacity_reference)
    }

    /// Encodes static page buffers, ten-word ray headers, and four-word page sample records for
    /// the WGPU DVR dispatch. Missing static bindings are represented by empty page vectors.
    pub fn to_gpu_words(&self) -> (u32, u32, Vec<Vec<u32>>, Vec<u32>, Vec<u32>) {
        let mut pages = self
            .pages
            .iter()
            .map(|page| page.words().to_vec())
            .collect::<Vec<_>>();
        pages.resize_with(Self::MAX_PAGES, Vec::new);
        let mut headers =
            Vec::with_capacity(self.rays.len() * PortableDvrFrameInput::RAY_HEADER_WORDS);
        let mut samples = Vec::new();
        for (ray, ray_samples) in &self.rays {
            let offset = u32::try_from(samples.len() / Self::SAMPLE_WORDS)
                .expect("validated portable page samples");
            headers.extend(ray.words());
            headers.extend([
                offset,
                u32::try_from(ray_samples.len()).expect("validated portable page sample count"),
            ]);
            for sample in ray_samples {
                samples.extend([
                    sample.page,
                    sample.word,
                    sample.distance.to_bits(),
                    sample.step_size.to_bits(),
                ]);
            }
        }
        (self.width, self.height, pages, headers, samples)
    }
}

/// One admitted scalar volume level distributed sequentially over at most four portable pages.
/// Coordinates are physical XYZ, while scalar words use X-fastest row-major storage. It is a
/// deliberately small first raymarch layout: page residency stays explicit and no GPU address or
/// bindless descriptor leaks into the contract.
#[derive(Clone, Debug)]
pub struct PortableDvrVolumeLevel {
    dimensions_xyz: [u32; 3],
    minimum: [f32; 3],
    maximum: [f32; 3],
    pages: Vec<PortableTensorPage>,
}

impl PortableDvrVolumeLevel {
    /// A level whose statically bound pages must cover every voxel.
    pub fn new(
        dimensions_xyz: [u32; 3],
        minimum: [f32; 3],
        maximum: [f32; 3],
        pages: Vec<PortableTensorPage>,
    ) -> Option<Self> {
        Self::admit(dimensions_xyz, minimum, maximum, pages, true)
    }

    /// A level whose scalars are found through a residency map rather than by covering the whole
    /// volume with statically bound pages.
    ///
    /// The coverage requirement is dropped deliberately, and only here. For a demand-resident
    /// channel, which voxels are readable is decided by the [`PortablePageTable`], not by page
    /// length: a frame legitimately begins with no resident chunks at all and grows as the
    /// renderer reports misses. Using this for a statically paged channel would let a ray read
    /// past the admitted scalars, so pair it only with
    /// [`PortableDvrSceneChannel::with_residency`].
    pub fn new_demand_resident(
        dimensions_xyz: [u32; 3],
        minimum: [f32; 3],
        maximum: [f32; 3],
        pages: Vec<PortableTensorPage>,
    ) -> Option<Self> {
        Self::admit(dimensions_xyz, minimum, maximum, pages, false)
    }

    fn admit(
        dimensions_xyz: [u32; 3],
        minimum: [f32; 3],
        maximum: [f32; 3],
        pages: Vec<PortableTensorPage>,
        require_coverage: bool,
    ) -> Option<Self> {
        let voxels = dimensions_xyz
            .iter()
            .try_fold(1_usize, |total, &dimension| {
                usize::try_from(dimension).ok()?.checked_mul(total)
            })?;
        (dimensions_xyz.iter().all(|&dimension| dimension != 0)
            && minimum
                .iter()
                .chain(&maximum)
                .all(|value| value.is_finite())
            && minimum
                .iter()
                .zip(maximum)
                .all(|(minimum, maximum)| *minimum < maximum)
            && !pages.is_empty()
            && pages.len() <= PortableDvrPageFrameInput::MAX_PAGES
            && pages.iter().enumerate().all(|(index, page)| {
                pages[..index]
                    .iter()
                    .all(|previous| previous.owner() != page.owner())
            })
            && (!require_coverage
                || pages
                    .iter()
                    .try_fold(0_usize, |total, page| total.checked_add(page.words().len()))?
                    >= voxels))
            .then_some(Self {
                dimensions_xyz,
                minimum,
                maximum,
                pages,
            })
    }

    pub const fn dimensions_xyz(&self) -> [u32; 3] {
        self.dimensions_xyz
    }

    pub const fn minimum(&self) -> [f32; 3] {
        self.minimum
    }

    pub const fn maximum(&self) -> [f32; 3] {
        self.maximum
    }

    /// Ordered physical page residency for a backend encoder. The returned pages remain
    /// owner-tagged; callers must preserve this order when converting a voxel index to a page.
    pub fn pages(&self) -> &[PortableTensorPage] {
        &self.pages
    }

    fn location_for_voxel(&self, voxel: usize) -> Option<(u32, u32)> {
        let mut remaining = voxel;
        for (page, words) in self.pages.iter().map(PortableTensorPage::words).enumerate() {
            if remaining < words.len() {
                return Some((u32::try_from(page).ok()?, u32::try_from(remaining).ok()?));
            }
            remaining = remaining.checked_sub(words.len())?;
        }
        None
    }

    fn location_at(&self, point: [f32; 3]) -> Option<(u32, u32)> {
        let coordinate: [usize; 3] = std::array::from_fn(|axis| {
            let normalized =
                (point[axis] - self.minimum[axis]) / (self.maximum[axis] - self.minimum[axis]);
            (normalized * self.dimensions_xyz[axis] as f32)
                .floor()
                .clamp(0.0, self.dimensions_xyz[axis] as f32 - 1.0) as usize
        });
        let [width, height, _] = self.dimensions_xyz.map(|dimension| dimension as usize);
        self.location_for_voxel((coordinate[2] * height + coordinate[1]) * width + coordinate[0])
    }

    /// Read one scalar at a physical point in this admitted level. Unlike the private raymarch
    /// helper, this public scene-composition boundary never clamps across a layer edge: a point
    /// outside the half-open physical AABB is transparent to that layer.
    pub fn sample_at_physical(&self, point: [f32; 3]) -> Option<u32> {
        point
            .iter()
            .zip(self.minimum.iter().zip(self.maximum))
            .all(|(point, (minimum, maximum))| {
                point.is_finite() && *point >= *minimum && *point < maximum
            })
            .then(|| {
                let (page, word) = self.location_at(point)?;
                self.pages
                    .get(page as usize)
                    .and_then(|page| page.words().get(word as usize))
                    .copied()
            })?
    }

    /// Builds one bounded page-DVR input by nearest sampling each trusted ray at fixed physical
    /// intervals. Rays missing this level remain transparent; intersecting rays are clipped to
    /// the level's AABB before samples are generated.
    pub fn raymarch_input(
        &self,
        width: u32,
        height: u32,
        rays: Vec<PortableRayInterval>,
        step_size: f32,
    ) -> Option<PortableDvrPageFrameInput> {
        if !step_size.is_finite() || step_size <= 0.0 {
            return None;
        }
        let pixels = usize::try_from(width).ok()?.checked_mul(height as usize)?;
        if rays.len() != pixels {
            return None;
        }
        let rays = rays
            .into_iter()
            .map(|ray| {
                let samples = ray
                    .clipped_to_aabb(self.minimum, self.maximum)
                    .map(|clipped| {
                        let count =
                            ((clipped.far() - clipped.near()) / step_size).floor() as usize + 1;
                        (count <= PortableTransferFunction::MAX_DVR_SAMPLES_PER_RAY).then(|| {
                            (0..count)
                                .filter_map(|index| {
                                    let distance = clipped.near() + index as f32 * step_size;
                                    (distance <= clipped.far()).then(|| {
                                        self.location_at(clipped.point_at(distance)?).map(
                                            |(page, word)| PortableDvrPageSample {
                                                page,
                                                word,
                                                distance,
                                                step_size,
                                            },
                                        )
                                    })?
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .flatten()?;
                Some((ray, samples))
            })
            .collect::<Option<Vec<_>>>()?;
        PortableDvrPageFrameInput::new(width, height, self.pages.clone(), rays)
    }
}

/// One scalar channel in an ordered physical DVR scene.  A channel owns both its admitted
/// physical level and its explicit transfer table; there is no implicit palette shared between
/// channels or layers.
#[derive(Clone, Debug)]
pub struct PortableDvrSceneChannel {
    volume: PortableDvrVolumeLevel,
    transfer: PortableTransferFunction,
    residency: Option<PortableDvrSceneResidency>,
    scalar_encoding: PortableScalarEncoding,
    render_mode: PortableDvrChannelMode,
    isosurface_value: f32,
    chunk_range_skipping: bool,
    /// Inverse proper instance placement, mapping scene physical points into
    /// the volume's authored physical box. Source pages remain unchanged.
    scene_to_source: [[f32; 4]; 3],
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u32)]
pub enum PortableDvrChannelMode {
    #[default]
    Volume = 0,
    Isosurface = 1,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(u32)]
pub enum PortableScalarEncoding {
    #[default]
    Unsigned = 0,
    Float32 = 1,
}

impl PortableScalarEncoding {
    pub fn decode(self, word: u32) -> f32 {
        match self {
            Self::Unsigned => word as f32,
            Self::Float32 => f32::from_bits(word),
        }
    }
}

/// Marks one scene channel as demand-resident rather than statically paged.
///
/// The channel still carries the pages bound to the static slots; what changes is how a voxel
/// finds its scalar. A demand-resident channel resolves through a [`PortablePageTable`] built
/// from the same [`PortableChunkPlan`] that produced those pages, so the table's page ordinal is
/// plan-relative and the renderer adds the channel's own first page to it. A chunk the table does
/// not hold is empty for this pass and its key is recorded as a request.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortableDvrSceneResidency {
    chunk_shape_xyz: [u32; 3],
    level: u32,
}

impl PortableDvrSceneResidency {
    pub fn new(chunk_shape_xyz: [u32; 3], level: u32) -> Option<Self> {
        (chunk_shape_xyz.iter().all(|extent| *extent != 0)
            && level <= PortableFeedbackKey::MAX_LEVEL)
            .then_some(Self {
                chunk_shape_xyz,
                level,
            })
    }

    pub const fn chunk_shape_xyz(self) -> [u32; 3] {
        self.chunk_shape_xyz
    }

    pub const fn level(self) -> u32 {
        self.level
    }
}

impl PortableDvrSceneChannel {
    pub fn new(volume: PortableDvrVolumeLevel, transfer: PortableTransferFunction) -> Self {
        Self {
            volume,
            transfer,
            residency: None,
            scalar_encoding: PortableScalarEncoding::Unsigned,
            render_mode: PortableDvrChannelMode::Volume,
            isosurface_value: 0.0,
            chunk_range_skipping: false,
            scene_to_source: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
        }
    }

    /// A channel whose scalars are found through a residency map instead of its static page range.
    pub fn with_residency(
        volume: PortableDvrVolumeLevel,
        transfer: PortableTransferFunction,
        residency: PortableDvrSceneResidency,
    ) -> Self {
        Self {
            volume,
            transfer,
            residency: Some(residency),
            scalar_encoding: PortableScalarEncoding::Unsigned,
            render_mode: PortableDvrChannelMode::Volume,
            isosurface_value: 0.0,
            chunk_range_skipping: false,
            scene_to_source: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
        }
    }

    /// Attach inverse rigid physical placement without copying or resampling voxels.
    /// This is deliberately proper/rigid; it is not an unchecked affine shader matrix.
    pub fn with_scene_to_source(mut self, rows: [[f32; 4]; 3]) -> Option<Self> {
        if rows.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        for i in 0..3 {
            for j in 0..3 {
                let dot = (0..3).map(|d| rows[i][d] * rows[j][d]).sum::<f32>();
                if (dot - if i == j { 1. } else { 0. }).abs() > 2e-4 {
                    return None;
                }
            }
        }
        let determinant = rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
            - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
            + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]);
        if (determinant - 1.).abs() > 2e-4 {
            return None;
        }
        self.scene_to_source = rows;
        Some(self)
    }

    pub fn source_point(&self, point: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|i| {
            self.scene_to_source[i][3]
                + (0..3)
                    .map(|d| self.scene_to_source[i][d] * point[d])
                    .sum::<f32>()
        })
    }

    pub fn source_gradient_to_scene(&self, gradient: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|i| {
            (0..3)
                .map(|d| self.scene_to_source[d][i] * gradient[d])
                .sum()
        })
    }

    pub fn sample_at_scene(&self, point: [f32; 3]) -> Option<u32> {
        self.volume.sample_at_physical(self.source_point(point))
    }

    pub fn with_scalar_encoding(mut self, scalar_encoding: PortableScalarEncoding) -> Self {
        self.scalar_encoding = scalar_encoding;
        self
    }

    pub fn with_render_mode(
        mut self,
        render_mode: PortableDvrChannelMode,
        isosurface_value: f32,
    ) -> Self {
        self.render_mode = render_mode;
        self.isosurface_value = isosurface_value;
        self
    }

    pub fn with_chunk_range_skipping(mut self, enabled: bool) -> Self {
        self.chunk_range_skipping = enabled;
        self
    }

    pub const fn residency(&self) -> Option<PortableDvrSceneResidency> {
        self.residency
    }

    pub const fn volume(&self) -> &PortableDvrVolumeLevel {
        &self.volume
    }

    pub const fn transfer(&self) -> &PortableTransferFunction {
        &self.transfer
    }
}

/// One front-to-back ordered layer in a portable DVR scene. Channels are composed in their
/// declaration order at every physical ray sample, then the resulting layer sample is composed
/// with later layers in their declaration order.
#[derive(Clone, Debug)]
pub struct PortableDvrSceneLayer {
    channels: Vec<PortableDvrSceneChannel>,
}

impl PortableDvrSceneLayer {
    pub const MAX_CHANNELS: usize = 4;

    pub fn new(channels: Vec<PortableDvrSceneChannel>) -> Option<Self> {
        (!channels.is_empty() && channels.len() <= Self::MAX_CHANNELS).then_some(Self { channels })
    }

    pub fn channels(&self) -> &[PortableDvrSceneChannel] {
        &self.channels
    }
}

/// Bounded multi-layer physical DVR input.  All rays are world/physical unit rays and a sample
/// is evaluated at the centre of each fixed physical step.  The four-page ceiling applies to the
/// *whole scene*, not once per layer, which keeps the eventual static WGPU bindings honest.
#[derive(Clone, Debug)]
pub struct PortableDvrSceneFrameInput {
    pub width: u32,
    pub height: u32,
    layers: Vec<PortableDvrSceneLayer>,
    rays: PortableDvrRayTable,
    step_size: f32,
    opacity_reference: f32,
    surface_events: Vec<Option<PortableSurfaceEvent>>,
}

/// A fitted perspective camera whose pixel rays can be reconstructed by the shared
/// scene shader. Directions are in Palace ZYX order; the world origin and clipping
/// box are XYZ. Only this conversion boundary swaps axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortableDvrCamera {
    width: u32,
    height: u32,
    origin_xyz: [f32; 3],
    forward_zyx: [f32; 3],
    right_zyx: [f32; 3],
    up_zyx: [f32; 3],
    focal_scale: f32,
    minimum: [f32; 3],
    maximum: [f32; 3],
    maximum_span: f32,
}

impl PortableDvrCamera {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        width: u32,
        height: u32,
        origin_xyz: [f32; 3],
        forward_zyx: [f32; 3],
        right_zyx: [f32; 3],
        up_zyx: [f32; 3],
        focal_scale: f32,
        minimum: [f32; 3],
        maximum: [f32; 3],
    ) -> Option<Self> {
        let basis = [forward_zyx, right_zyx, up_zyx];
        let dot = |a: [f32; 3], b: [f32; 3]| a.into_iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        let maximum_span = maximum
            .into_iter()
            .zip(minimum)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt()
            * 1.01;
        let valid = width > 0 && height > 0 && u64::from(width)*u64::from(height) <= PortableDvrFrameInput::MAX_PIXELS as u64
            && origin_xyz.iter().chain(&minimum).chain(&maximum).chain(basis.iter().flatten()).all(|v| v.is_finite())
            && minimum.into_iter().zip(maximum).all(|(a,b)| a < b)
            && maximum_span.is_finite() && maximum_span > 0.
            // Keep clipping arithmetic away from overflow and catastrophic offsets.
            // Extreme translated scenes retain the explicit-ray admission path.
            && origin_xyz.iter().chain(&minimum).chain(&maximum).all(|v| v.abs() <= 8. * maximum_span)
            && focal_scale.is_finite() && focal_scale > 0.
            && focal_scale * (1. + width as f32 / height as f32) < f32::MAX.sqrt() * 0.25
            && basis.iter().all(|v| (dot(*v,*v)-1.).abs() < 1e-4)
            && dot(forward_zyx,right_zyx).abs() < 1e-4 && dot(forward_zyx,up_zyx).abs() < 1e-4
            && dot(right_zyx,up_zyx).abs() < 1e-4;
        valid.then_some(Self {
            width,
            height,
            origin_xyz,
            forward_zyx,
            right_zyx,
            up_zyx,
            focal_scale,
            minimum,
            maximum,
            maximum_span,
        })
    }

    pub fn maximum_span(self) -> f32 {
        self.maximum_span
    }

    pub fn ray(self, x: u32, y: u32) -> Option<PortableRayInterval> {
        use crate::{data::Vector, dim::D3};
        if x >= self.width || y >= self.height {
            return None;
        }
        let horizontal = (2.0 * (x as f32 + 0.5) / self.width as f32) - 1.0;
        let vertical = 1.0 - (2.0 * (y as f32 + 0.5) / self.height as f32);
        let forward: Vector<D3, f32> = self.forward_zyx.into();
        let right: Vector<D3, f32> = self.right_zyx.into();
        let up: Vector<D3, f32> = self.up_zyx.into();
        let direction = (forward
            + right
                .scale(horizontal * (self.width as f32 / self.height as f32) * self.focal_scale)
            + up.scale(vertical * self.focal_scale))
        .normalized();
        let ray = PortableRayInterval::new(
            self.origin_xyz,
            [direction[2], direction[1], direction[0]],
            0.,
            f32::MAX,
        )?;
        Some(
            ray.clipped_to_aabb(self.minimum, self.maximum)
                .unwrap_or(PortableRayInterval {
                    near: 0.,
                    far: 0.,
                    ..ray
                }),
        )
    }

    fn words(self) -> Vec<u32> {
        let mut words = vec![0; 32];
        for (offset, vector) in [
            (0, self.origin_xyz),
            (4, self.forward_zyx),
            (8, self.right_zyx),
            (12, self.up_zyx),
            (20, self.minimum),
            (24, self.maximum),
        ] {
            for axis in 0..3 {
                words[offset + axis] = vector[axis].to_bits();
            }
        }
        words[16] = self.focal_scale.to_bits();
        words[17] = self.width;
        words[18] = self.height;
        words
    }
}

/// Immutable rays shared by residency and presentation. Camera rays remain compact
/// unless a CPU oracle or picking consumer explicitly requests the dense table.
#[derive(Clone, Debug)]
pub struct PortableDvrRayTable {
    storage: std::sync::Arc<PortableDvrRayStorage>,
    maximum_span: f32,
}

#[derive(Debug)]
enum PortableDvrRayStorage {
    Explicit(Vec<PortableRayInterval>),
    Camera(
        PortableDvrCamera,
        std::sync::OnceLock<Vec<PortableRayInterval>>,
    ),
}

impl PortableDvrRayTable {
    pub fn from_camera(camera: PortableDvrCamera) -> Self {
        Self {
            maximum_span: camera.maximum_span,
            storage: std::sync::Arc::new(PortableDvrRayStorage::Camera(
                camera,
                std::sync::OnceLock::new(),
            )),
        }
    }
    pub fn len(&self) -> usize {
        match &*self.storage {
            PortableDvrRayStorage::Explicit(rays) => rays.len(),
            PortableDvrRayStorage::Camera(camera, _) => {
                camera.width as usize * camera.height as usize
            }
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn camera(&self) -> Option<PortableDvrCamera> {
        match &*self.storage {
            PortableDvrRayStorage::Camera(camera, _) => Some(*camera),
            _ => None,
        }
    }
}

impl From<Vec<PortableRayInterval>> for PortableDvrRayTable {
    fn from(rays: Vec<PortableRayInterval>) -> Self {
        let maximum_span = rays
            .iter()
            .map(|ray| ray.far() - ray.near())
            .fold(0.0, f32::max);
        Self {
            storage: std::sync::Arc::new(PortableDvrRayStorage::Explicit(rays)),
            maximum_span,
        }
    }
}

impl std::ops::Deref for PortableDvrRayTable {
    type Target = [PortableRayInterval];
    fn deref(&self) -> &Self::Target {
        match &*self.storage {
            PortableDvrRayStorage::Explicit(rays) => rays,
            PortableDvrRayStorage::Camera(camera, rays) => rays.get_or_init(|| {
                (0..camera.height)
                    .flat_map(|y| {
                        (0..camera.width)
                            .map(move |x| camera.ray(x, y).expect("admitted camera ray"))
                    })
                    .collect()
            }),
        }
    }
}

impl PartialEq for PortableDvrRayTable {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

/// One screen-projected surface crossing inserted into a volume ray.  Keeping this as a ray
/// event lets the volume accumulated before the surface attenuate it, while samples behind the
/// surface remain behind it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortableSurfaceEvent {
    pub distance: f32,
    pub color_srgb: [u8; 3],
    pub opacity: f32,
}

/// Static-buffer representation of an admitted scene DVR frame. Channel records are
/// [`PortableDvrSceneGpuInput::CHANNEL_WORDS`] words: dimensions XYZ, first global page/count,
/// physical min/max XYZ, transfer LUT offset/count/min/max, then a residency descriptor — a mode
/// flag, chunk shape XYZ, level and chunk counts. Layer records are channel offset/count. This is
/// intentionally plain words so the WGPU recorder can bind four scalar pages without device
/// addresses.
#[derive(Clone, Debug, PartialEq)]
pub struct PortableDvrSceneGpuInput {
    pub pages: Vec<Vec<u32>>,
    pub page_lengths: [u32; PortableDvrPageFrameInput::MAX_PAGES],
    pub layers: Vec<[u32; 2]>,
    pub channels: Vec<[u32; PortableDvrSceneGpuInput::CHANNEL_WORDS]>,
    pub transfer_lut: Vec<u32>,
    pub rays: Vec<u32>,
    /// Bit 0: fitted camera instead of explicit rays. Bit 1: no surface events.
    pub ray_encoding: u32,
    pub step_size: f32,
    /// Physical distance over which a transfer alpha is defined; the shader's opacity exponent is
    /// `step_size / opacity_reference`.
    pub opacity_reference: f32,
}

impl PortableDvrSceneGpuInput {
    /// Words per channel record. The residency descriptor lives inside this record rather than in
    /// a buffer of its own: the scene pass already uses eight storage bindings and the measured
    /// Chromium floor is ten per stage, which the page table and request buffer consume exactly.
    pub const CHANNEL_WORDS: usize = 39;

    /// Record word holding the residency mode: zero for a statically paged channel, one for a
    /// demand-resident channel.
    pub const RESIDENCY_MODE_WORD: usize = 15;
}

impl PortableDvrSceneFrameInput {
    pub const MAX_LAYERS: usize = 4;

    pub fn new(
        width: u32,
        height: u32,
        layers: Vec<PortableDvrSceneLayer>,
        rays: Vec<PortableRayInterval>,
        step_size: f32,
        opacity_reference: f32,
    ) -> Option<Self> {
        Self::with_ray_table(
            width,
            height,
            layers,
            rays.into(),
            step_size,
            opacity_reference,
        )
    }

    pub fn with_ray_table(
        width: u32,
        height: u32,
        layers: Vec<PortableDvrSceneLayer>,
        rays: PortableDvrRayTable,
        step_size: f32,
        opacity_reference: f32,
    ) -> Option<Self> {
        let pixels = usize::try_from(width).ok()?.checked_mul(height as usize)?;
        let pages = layers
            .iter()
            .flat_map(|layer| layer.channels.iter())
            .flat_map(|channel| channel.volume.pages.iter());
        let mut owners = Vec::new();
        for page in pages {
            if owners.contains(&page.owner()) {
                return None;
            }
            owners.push(page.owner());
        }
        (width != 0
            && height != 0
            && pixels <= PortableDvrFrameInput::MAX_PIXELS
            && !layers.is_empty()
            && layers.len() <= Self::MAX_LAYERS
            && owners.len() <= PortableDvrPageFrameInput::MAX_PAGES
            && rays.len() == pixels
            && rays
                .camera()
                .is_none_or(|camera| camera.width == width && camera.height == height)
            && step_size.is_finite()
            && step_size > 0.0
            && opacity_reference.is_finite()
            && opacity_reference > 0.0
            && (rays.maximum_span / step_size).ceil().is_finite()
            && (rays.maximum_span / step_size).ceil()
                <= PortableTransferFunction::MAX_DVR_SAMPLES_PER_RAY as f32)
            .then_some(Self {
                width,
                height,
                layers,
                rays,
                step_size,
                opacity_reference,
                // Empty is the compact representation of "no projected surfaces". Materializing
                // one `None` per pixel made an ordinary camera frame allocate and clone a second
                // full-size ray sidecar despite containing no surface events.
                surface_events: Vec::new(),
            })
    }

    pub fn with_surface_events(
        mut self,
        surface_events: Vec<Option<PortableSurfaceEvent>>,
    ) -> Option<Self> {
        (surface_events.len() == self.rays.len()
            && surface_events.iter().flatten().all(|event| {
                event.distance.is_finite()
                    && event.distance >= 0.0
                    && event.opacity.is_finite()
                    && (0.0..=1.0).contains(&event.opacity)
            }))
        .then(|| {
            self.surface_events = surface_events;
            self
        })
    }

    /// Physical distance over which a transfer alpha is defined.
    ///
    /// Palace's own raycaster normalizes its step by the volume's physical diagonal before the
    /// 256x reference correction (`norm_step = step / diag` in `raycaster.glsl`), so a transfer
    /// alpha means "this opacity per 1/256 of the diagonal". Carrying that as an explicit length
    /// rather than re-deriving it keeps the unit visible: pass `diagonal / 256.0`.
    ///
    /// It cannot be folded into `step_size`, which must stay physical because it also sets the
    /// marching distance.
    pub const fn opacity_reference(&self) -> f32 {
        self.opacity_reference
    }

    /// CPU oracle for ordered multi-channel/layer DVR.  Each classified sample uses the same
    /// Beer-Lambert step correction as the scalar DVR path.  First-opacity distance belongs to
    /// this exact composition invocation and remains a physical distance on the unit input ray.
    pub fn render_cpu(&self) -> Option<PortableFrameAttachments> {
        let pixels = self
            .rays
            .iter()
            .enumerate()
            .map(|(pixel, ray)| {
                let mut colour = [0.0_f32; 4];
                let mut first = f32::INFINITY;
                let surface = self.surface_events.get(pixel).copied().flatten();
                let mut surface_done = false;
                let composite_surface = |colour: &mut [f32; 4], event: PortableSurfaceEvent| {
                    let remaining = 1.0 - colour[3];
                    for (component, value) in event.color_srgb.into_iter().enumerate() {
                        colour[component] += remaining * event.opacity * f32::from(value) / 255.0;
                    }
                    colour[3] += remaining * event.opacity;
                };
                let steps = ((ray.far() - ray.near()) / self.step_size).ceil() as usize;
                let mut previous_values =
                    vec![None; self.layers.iter().map(|layer| layer.channels.len()).sum()];
                for step in 0..steps {
                    let distance = ray.near() + (step as f32 + 0.5) * self.step_size;
                    if distance >= ray.far() {
                        break;
                    }
                    if !surface_done
                        && surface.is_some_and(|event| {
                            event.distance >= ray.near() && event.distance <= distance
                        })
                    {
                        let event = surface.unwrap();
                        composite_surface(&mut colour, event);
                        if first == f32::INFINITY && event.opacity > 0.0 {
                            first = event.distance;
                        }
                        surface_done = true;
                    }
                    let point = ray.point_at(distance)?;
                    let mut sample = [0.0_f32; 4];
                    let mut channel_ordinal = 0_usize;
                    for layer in &self.layers {
                        let mut layer_sample = [0.0_f32; 4];
                        for channel in &layer.channels {
                            let ordinal = channel_ordinal;
                            channel_ordinal += 1;
                            let Some(word) = channel.sample_at_scene(point) else {
                                previous_values[ordinal] = None;
                                continue;
                            };
                            let value = channel.scalar_encoding.decode(word);
                            let classified = channel.transfer.classify(value);
                            let (alpha, shade) = match channel.render_mode {
                                PortableDvrChannelMode::Volume => (
                                    1.0 - (1.0 - f32::from(classified[3]) / 255.0)
                                        .powf(self.step_size / self.opacity_reference),
                                    1.0,
                                ),
                                PortableDvrChannelMode::Isosurface => {
                                    let previous = previous_values[ordinal].unwrap_or(0.0);
                                    previous_values[ordinal] = Some(value);
                                    let iso = channel.isosurface_value;
                                    if !((previous < iso && value >= iso)
                                        || (previous >= iso && value < iso))
                                    {
                                        continue;
                                    }
                                    let dimensions = channel.volume.dimensions_xyz();
                                    let minimum = channel.volume.minimum();
                                    let maximum = channel.volume.maximum();
                                    let spacing: [f32; 3] = std::array::from_fn(|axis| {
                                        (maximum[axis] - minimum[axis]) / dimensions[axis] as f32
                                    });
                                    let source_point = channel.source_point(point);
                                    let gradient: [f32; 3] = std::array::from_fn(|axis| {
                                        let mut before = source_point;
                                        let mut after = source_point;
                                        before[axis] -= spacing[axis];
                                        after[axis] += spacing[axis];
                                        let before = channel
                                            .volume
                                            .sample_at_physical(before)
                                            .map(|word| channel.scalar_encoding.decode(word))
                                            .unwrap_or(value);
                                        let after = channel
                                            .volume
                                            .sample_at_physical(after)
                                            .map(|word| channel.scalar_encoding.decode(word))
                                            .unwrap_or(value);
                                        (after - before) / (2.0 * spacing[axis])
                                    });
                                    let gradient = channel.source_gradient_to_scene(gradient);
                                    let length = gradient
                                        .iter()
                                        .map(|value| value * value)
                                        .sum::<f32>()
                                        .sqrt();
                                    let facing = if length > 0.0 {
                                        gradient
                                            .iter()
                                            .zip(ray.direction())
                                            .map(|(normal, direction)| normal / length * -direction)
                                            .sum::<f32>()
                                            .abs()
                                            .min(1.0)
                                    } else {
                                        1.0
                                    };
                                    let opacity = channel
                                        .transfer()
                                        .entries()
                                        .iter()
                                        .map(|entry| entry[3])
                                        .max()
                                        .unwrap_or(0);
                                    (f32::from(opacity) / 255.0, 0.22 + 0.78 * facing)
                                }
                            };
                            let remaining = 1.0 - layer_sample[3];
                            for component in 0..3 {
                                layer_sample[component] +=
                                    remaining * alpha * shade * f32::from(classified[component])
                                        / 255.0;
                            }
                            layer_sample[3] += remaining * alpha;
                        }
                        let remaining = 1.0 - sample[3];
                        for component in 0..3 {
                            sample[component] += remaining * layer_sample[component];
                        }
                        sample[3] += remaining * layer_sample[3];
                    }
                    if first == f32::INFINITY && sample[3] > 0.0 {
                        first = distance;
                    }
                    let remaining = 1.0 - colour[3];
                    for component in 0..3 {
                        colour[component] += remaining * sample[component];
                    }
                    colour[3] += remaining * sample[3];
                    if colour[3] >= 0.95 {
                        colour[3] = 1.0;
                        break;
                    }
                }
                if !surface_done {
                    if let Some(event) = surface
                        .filter(|event| event.distance >= ray.near() && event.distance < ray.far())
                    {
                        composite_surface(&mut colour, event);
                        if first == f32::INFINITY && event.opacity > 0.0 {
                            first = event.distance;
                        }
                    }
                }
                Some((colour.map(|component| (component * 255.0) as u8), first))
            })
            .collect::<Option<Vec<_>>>()?;
        PortableFrameAttachments::from_ray_pixels(self.width, self.height, pixels)
    }

    pub fn layers(&self) -> &[PortableDvrSceneLayer] {
        &self.layers
    }

    pub fn rays(&self) -> &[PortableRayInterval] {
        &self.rays
    }

    pub const fn step_size(&self) -> f32 {
        self.step_size
    }

    /// Serialize the exact admitted scene for a fixed-binding backend. Page order is globally
    /// unique and each channel's contiguous page range is retained in its record.
    pub fn to_gpu_input(&self) -> Option<PortableDvrSceneGpuInput> {
        self.to_gpu_input_impl(true)
    }

    /// Pack metadata, rays and page lengths without cloning scalar page words. Native persistent
    /// recorders already hold the admitted pages and upload/cache them by storage identity; a
    /// second full working-set copy here used to dominate warm server frames. Self-contained
    /// browser packets continue to use [`Self::to_gpu_input`].
    pub fn to_gpu_input_without_page_words(&self) -> Option<PortableDvrSceneGpuInput> {
        self.to_gpu_input_impl(false)
    }

    fn to_gpu_input_impl(&self, include_page_words: bool) -> Option<PortableDvrSceneGpuInput> {
        let mut pages = Vec::new();
        let mut page_lengths = [0; PortableDvrPageFrameInput::MAX_PAGES];
        let mut layers = Vec::new();
        let mut channels = Vec::new();
        let mut transfer_lut = Vec::new();
        for layer in &self.layers {
            let offset = u32::try_from(channels.len()).ok()?;
            for channel in &layer.channels {
                let first = u32::try_from(pages.len()).ok()?;
                for page in channel.volume.pages() {
                    let index = pages.len();
                    *page_lengths.get_mut(index)? = u32::try_from(page.words().len()).ok()?;
                    pages.push(if include_page_words {
                        page.words().to_vec()
                    } else {
                        Vec::new()
                    });
                }
                let lut_offset = u32::try_from(transfer_lut.len()).ok()?;
                transfer_lut.extend(channel.transfer().rgba_words());
                let volume = channel.volume();
                let residency = channel.residency();
                let counts = residency
                    .and_then(|residency| {
                        PortableChunkGrid::new(volume.dimensions_xyz(), residency.chunk_shape_xyz())
                    })
                    .map(|grid| grid.counts_xyz())
                    .unwrap_or_default();
                let shape = residency
                    .map(PortableDvrSceneResidency::chunk_shape_xyz)
                    .unwrap_or_default();
                channels.push([
                    volume.dimensions_xyz()[0],
                    volume.dimensions_xyz()[1],
                    volume.dimensions_xyz()[2],
                    first,
                    u32::try_from(volume.pages().len()).ok()?,
                    volume.minimum()[0].to_bits(),
                    volume.minimum()[1].to_bits(),
                    volume.minimum()[2].to_bits(),
                    volume.maximum()[0].to_bits(),
                    volume.maximum()[1].to_bits(),
                    volume.maximum()[2].to_bits(),
                    lut_offset,
                    u32::try_from(channel.transfer().entries().len()).ok()?,
                    channel.transfer().min().to_bits(),
                    channel.transfer().max().to_bits(),
                    u32::from(residency.is_some()),
                    shape[0],
                    shape[1],
                    shape[2],
                    residency.map(PortableDvrSceneResidency::level).unwrap_or(0),
                    counts[0],
                    counts[1],
                    counts[2],
                    channel.scalar_encoding as u32,
                    channel.render_mode as u32
                        | if channel.chunk_range_skipping {
                            0x100
                        } else {
                            0
                        },
                    channel.isosurface_value.to_bits(),
                    channel
                        .transfer()
                        .entries()
                        .iter()
                        .map(|entry| entry[3])
                        .max()
                        .unwrap_or(0)
                        .into(),
                    channel.scene_to_source[0][0].to_bits(),
                    channel.scene_to_source[0][1].to_bits(),
                    channel.scene_to_source[0][2].to_bits(),
                    channel.scene_to_source[0][3].to_bits(),
                    channel.scene_to_source[1][0].to_bits(),
                    channel.scene_to_source[1][1].to_bits(),
                    channel.scene_to_source[1][2].to_bits(),
                    channel.scene_to_source[1][3].to_bits(),
                    channel.scene_to_source[2][0].to_bits(),
                    channel.scene_to_source[2][1].to_bits(),
                    channel.scene_to_source[2][2].to_bits(),
                    channel.scene_to_source[2][3].to_bits(),
                ]);
            }
            layers.push([offset, u32::try_from(layer.channels().len()).ok()?]);
        }
        // Self-contained/browser packets retain explicit rays. Persistent native
        // recorders can bind the compact camera without materializing CPU rays.
        let camera = if include_page_words {
            None
        } else {
            self.rays.camera()
        };
        let omit_empty_events = !include_page_words && self.surface_events.is_empty();
        let ray_encoding = u32::from(camera.is_some()) | if omit_empty_events { 2 } else { 0 };
        let mut rays: Vec<u32> = if let Some(camera) = camera {
            camera.words()
        } else {
            self.rays.iter().flat_map(|ray| ray.words()).collect()
        };
        if self.surface_events.is_empty() && !omit_empty_events {
            rays.extend((0..self.rays.len()).flat_map(|_| [f32::INFINITY.to_bits(), 0xff00_0000]));
        } else if !self.surface_events.is_empty() {
            rays.extend(self.surface_events.iter().flat_map(|event| match event {
                Some(event) => [
                    event.distance.to_bits(),
                    u32::from_be_bytes([
                        ((1.0 - event.opacity) * 255.0).round() as u8,
                        event.color_srgb[0],
                        event.color_srgb[1],
                        event.color_srgb[2],
                    ]),
                ],
                None => [f32::INFINITY.to_bits(), 0xff00_0000],
            }));
        }
        (pages.len() <= PortableDvrPageFrameInput::MAX_PAGES).then_some(PortableDvrSceneGpuInput {
            pages,
            page_lengths,
            layers,
            channels,
            transfer_lut,
            rays,
            ray_encoding,
            step_size: self.step_size,
            opacity_reference: self.opacity_reference,
        })
    }
}

impl PortableRayInterval {
    pub fn new(origin: [f32; 3], direction: [f32; 3], near: f32, far: f32) -> Option<Self> {
        let length_squared = direction.iter().map(|value| value * value).sum::<f32>();
        (origin
            .iter()
            .chain(&direction)
            .all(|value| value.is_finite())
            && near.is_finite()
            && far.is_finite()
            && near >= 0.0
            && far >= near
            && (length_squared.sqrt() - 1.0).abs() <= 1e-4)
            .then_some(Self {
                origin,
                direction,
                near,
                far,
            })
    }

    pub fn point_at(self, distance: f32) -> Option<[f32; 3]> {
        (distance.is_finite() && distance >= self.near && distance <= self.far).then(|| {
            std::array::from_fn(|axis| self.origin[axis] + self.direction[axis] * distance)
        })
    }

    /// Restrict this trusted ray to an admitted axis-aligned physical volume. Returned distances
    /// remain on the original unit ray, so they can be written directly as first-opacity depth.
    pub fn clipped_to_aabb(self, minimum: [f32; 3], maximum: [f32; 3]) -> Option<Self> {
        if minimum
            .iter()
            .chain(&maximum)
            .any(|value| !value.is_finite())
            || minimum.iter().zip(maximum).any(|(min, max)| *min >= max)
        {
            return None;
        }
        let mut near = self.near;
        let mut far = self.far;
        for axis in 0..3 {
            let direction = self.direction[axis];
            if direction == 0.0 {
                if self.origin[axis] < minimum[axis] || self.origin[axis] > maximum[axis] {
                    return None;
                }
                continue;
            }
            let first = (minimum[axis] - self.origin[axis]) / direction;
            let second = (maximum[axis] - self.origin[axis]) / direction;
            near = near.max(first.min(second));
            far = far.min(first.max(second));
        }
        (far >= near).then_some(Self { near, far, ..self })
    }

    /// Fixed little-endian-independent words for a portable storage-buffer record: origin XYZ,
    /// unit direction XYZ, then the clipped physical near/far distances.
    pub fn words(self) -> [u32; 8] {
        [
            self.origin[0].to_bits(),
            self.origin[1].to_bits(),
            self.origin[2].to_bits(),
            self.direction[0].to_bits(),
            self.direction[1].to_bits(),
            self.direction[2].to_bits(),
            self.near.to_bits(),
            self.far.to_bits(),
        ]
    }

    pub const fn near(self) -> f32 {
        self.near
    }
    pub const fn far(self) -> f32 {
        self.far
    }

    /// Trusted physical origin for backend encoders.  It is exposed together with the unit
    /// direction only from the admitted interval, so a recorder cannot pair scene pages with a
    /// caller-supplied camera ray.
    pub const fn origin(self) -> [f32; 3] {
        self.origin
    }

    pub const fn direction(self) -> [f32; 3] {
        self.direction
    }
}

/// Backend-neutral paired renderer output. Colour and first-opacity distance are produced by
/// the same render invocation and have identical physical pixel extents; callers must not splice
/// a client-supplied depth surface into this value.
#[derive(Clone, Debug, PartialEq)]
pub struct PortableFrameAttachments {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub first_opacity_distance: Vec<f32>,
    /// Immutable annotation revision already composited before final GPU readback.
    pub annotation_revision: Option<u64>,
    /// Detection fragments resolved before the same GPU presentation readback.
    pub scene_overlay_revision: Option<u64>,
}

impl PortableFrameAttachments {
    pub fn new(
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        first_opacity_distance: Vec<f32>,
    ) -> Option<Self> {
        if width == 0
            || height == 0
            || first_opacity_distance
                .iter()
                .any(|value| !((value.is_finite() && *value >= 0.0) || *value == f32::INFINITY))
        {
            return None;
        }
        let pixels = usize::try_from(width)
            .ok()?
            .checked_mul(usize::try_from(height).ok()?)?;
        (rgba.len() == pixels.checked_mul(4)? && first_opacity_distance.len() == pixels).then_some(
            Self {
                width,
                height,
                rgba,
                first_opacity_distance,
                annotation_revision: None,
                scene_overlay_revision: None,
            },
        )
    }

    /// Assemble one completed portable render pass from per-pixel RGBA and first-opacity output.
    /// Keeping both vectors in this constructor prevents a recorder from pairing colour from one
    /// dispatch with ray distances from another.
    pub fn from_ray_pixels(width: u32, height: u32, pixels: Vec<([u8; 4], f32)>) -> Option<Self> {
        let expected = usize::try_from(width).ok()?.checked_mul(height as usize)?;
        (pixels.len() == expected).then(|| {
            let (rgba, first_opacity_distance) = pixels.into_iter().fold(
                (
                    Vec::with_capacity(expected * 4),
                    Vec::with_capacity(expected),
                ),
                |(mut rgba, mut distance), (colour, depth)| {
                    rgba.extend_from_slice(&colour);
                    distance.push(depth);
                    (rgba, distance)
                },
            );
            Self::new(width, height, rgba, first_opacity_distance)
        })?
    }
}

/// Backend-neutral RGBA transfer lookup with the same normalized/truncating index rule as
/// Palace's Vulkan `apply_tf` shader. The LUT remains explicit input data; a portable renderer
/// never derives colour or opacity from scalar values implicitly.
#[derive(Clone, Debug, PartialEq)]
pub struct PortableTransferFunction {
    min: f32,
    max: f32,
    entries: Vec<[u8; 4]>,
}

impl PortableTransferFunction {
    /// Matches the first native portable raymarch's fixed work bound per physical ray.
    pub const MAX_DVR_SAMPLES_PER_RAY: usize = 4_096;
    pub fn new(min: f32, max: f32, entries: Vec<[u8; 4]>) -> Option<Self> {
        (min.is_finite()
            && max.is_finite()
            && max > min
            && !entries.is_empty()
            && entries.len() <= PortableTensorPage::MAX_WORDS)
            .then_some(Self { min, max, entries })
    }

    pub fn classify(&self, value: f32) -> [u8; 4] {
        let normalized = ((value - self.min) / (self.max - self.min)).max(0.0);
        let index = (normalized * self.entries.len() as f32) as usize;
        self.entries[index.min(self.entries.len() - 1)]
    }

    pub fn entries(&self) -> &[[u8; 4]] {
        &self.entries
    }

    pub const fn min(&self) -> f32 {
        self.min
    }

    pub const fn max(&self) -> f32 {
        self.max
    }

    /// One little-endian `u32` per RGBA entry for portable storage-buffer upload. Decoding a
    /// word with `to_le_bytes()` always recovers the public `[r, g, b, a]` order.
    pub fn rgba_words(&self) -> Vec<u32> {
        self.entries
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect()
    }

    /// CPU reference for the first portable slice frame: extract scalar words with the shared
    /// orthogonal layout, then apply the explicit Palace-compatible transfer table.
    pub fn render_orthogonal_slice(
        &self,
        layout: &PortableOrthogonalSliceLayout,
        input: &[u32],
    ) -> Option<Vec<[u8; 4]>> {
        if input.len() != layout.input_words() {
            return None;
        }
        Some(
            (0..layout.output_words())
                .map(|output| {
                    layout
                        .input_index_for_output(output)
                        .map(|source| self.classify(input[source] as f32))
                        .unwrap_or([0; 4])
                })
                .collect(),
        )
    }

    /// Reference for Palace DVR compositing. Each sample is `(scalar, physical_distance,
    /// step_size)` on one trusted unit ray. The paired distance is the first sample whose
    /// step-size-corrected opacity contributes, or `+∞` when the ray stays transparent.
    pub fn composite_dvr_samples(
        &self,
        samples: &[(u32, f32, f32)],
        opacity_reference: f32,
    ) -> Option<([u8; 4], f32)> {
        if !opacity_reference.is_finite() || opacity_reference <= 0.0 {
            return None;
        }
        let mut colour = [0.0_f32; 4];
        let mut first = f32::INFINITY;
        let mut previous_distance = 0.0;
        for &(scalar, distance, step_size) in samples {
            if !distance.is_finite()
                || !step_size.is_finite()
                || step_size < 0.0
                || distance < previous_distance
            {
                return None;
            }
            previous_distance = distance;
            let sample = self
                .classify(scalar as f32)
                .map(|channel| channel as f32 / 255.0);
            let alpha = 1.0 - (1.0 - sample[3]).powf(step_size / opacity_reference);
            if first == f32::INFINITY && alpha > 0.0 {
                first = distance;
            }
            let remaining = 1.0 - colour[3];
            for channel in 0..3 {
                colour[channel] += alpha * remaining * sample[channel];
            }
            colour[3] += alpha * remaining;
            if colour[3] >= 0.95 {
                colour[3] = 1.0;
                break;
            }
        }
        Some((colour.map(|channel| (channel * 255.0) as u8), first))
    }

    /// DVR reference constrained to one admitted trusted ray interval.
    pub fn composite_dvr_ray(
        &self,
        ray: PortableRayInterval,
        samples: &[(u32, f32, f32)],
        opacity_reference: f32,
    ) -> Option<([u8; 4], f32)> {
        (samples.len() <= Self::MAX_DVR_SAMPLES_PER_RAY).then_some(())?;
        samples
            .iter()
            .all(|(_, distance, _)| *distance >= ray.near() && *distance <= ray.far())
            .then(|| self.composite_dvr_samples(samples, opacity_reference))?
    }

    /// CPU oracle for a complete bounded portable DVR frame. Every pixel supplies its own
    /// trusted clipped ray and ordered scalar samples; colour and first-opacity depth are then
    /// assembled through the single paired frame boundary.
    pub fn render_dvr_frame(
        &self,
        width: u32,
        height: u32,
        rays: Vec<(PortableRayInterval, Vec<(u32, f32, f32)>)>,
        opacity_reference: f32,
    ) -> Option<PortableFrameAttachments> {
        let pixels = rays
            .into_iter()
            .map(|(ray, samples)| self.composite_dvr_ray(ray, &samples, opacity_reference))
            .collect::<Option<Vec<_>>>()?;
        PortableFrameAttachments::from_ray_pixels(width, height, pixels)
    }

    pub fn render_dvr_input(
        &self,
        input: PortableDvrFrameInput,
        opacity_reference: f32,
    ) -> Option<PortableFrameAttachments> {
        let (width, height, rays) = input.into_parts();
        self.render_dvr_frame(width, height, rays, opacity_reference)
    }
}

/// Small backend-owned submission ledger suitable for a wgpu queue. `submit` is called directly
/// after `Queue::submit`; an `on_submitted_work_done` callback calls `mark_completed`. Storage
/// needs only monotonic ordering, so stale callbacks cannot move completion backwards.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WgpuSubmissionTracker {
    current: SubmissionEpoch,
    completed: SubmissionEpoch,
}

impl WgpuSubmissionTracker {
    /// Allocate the next submission epoch. Exhaustion is explicit rather than reusing the last
    /// epoch, which would invalidate storage's completion ordering.
    pub fn submit(&mut self) -> Option<SubmissionEpoch> {
        let next = self.current.value().checked_add(1)?;
        self.current = SubmissionEpoch::new(next);
        Some(self.current)
    }

    /// Record completion of a submitted epoch. Returns `false` for epochs that have not yet
    /// been submitted; stale callbacks are accepted but deliberately leave completion unchanged.
    pub fn mark_completed(&mut self, epoch: SubmissionEpoch) -> bool {
        if epoch > self.current {
            return false;
        }
        self.completed = self.completed.max(epoch);
        true
    }
}

impl SubmissionTracker for WgpuSubmissionTracker {
    fn current_submission_epoch(&self) -> SubmissionEpoch {
        self.current
    }
    fn oldest_completed_submission_epoch(&self) -> SubmissionEpoch {
        self.completed
    }
    fn submission_completed(&self, epoch: SubmissionEpoch) -> bool {
        epoch <= self.completed
    }
}

/// A fixed portable storage-page pool. Leases are contiguous because the first WGPU shader
/// addresses a channel as a page range, and released pages remain unavailable until the backend
/// reports the submission that last used them as complete.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WgpuPagePool {
    // `None` epoch means actively leased; `Some(epoch)` means released but retained until that
    // last-use epoch completes.
    pages: Vec<Option<(u64, Option<SubmissionEpoch>)>>,
}

impl WgpuPagePool {
    pub fn new(page_count: usize) -> Option<Self> {
        (page_count > 0).then(|| Self {
            pages: vec![None; page_count],
        })
    }

    /// Lease `page_count` contiguous pages for `owner`, reclaiming only entries whose last-use
    /// epoch is known complete. Returns `(first_page, count)` in the static binding pool.
    pub fn acquire(
        &mut self,
        owner: u64,
        page_count: usize,
        tracker: &impl SubmissionTracker,
    ) -> Option<(u32, u32)> {
        if owner == 0 || page_count == 0 || page_count > self.pages.len() {
            return None;
        }
        for page in &mut self.pages {
            if page.is_some_and(|(_, epoch)| {
                epoch.is_some_and(|epoch| tracker.submission_completed(epoch))
            }) {
                *page = None;
            }
        }
        if self
            .pages
            .iter()
            .any(|page| page.is_some_and(|(page_owner, _)| page_owner == owner))
        {
            return None;
        }
        let first = self
            .pages
            .windows(page_count)
            .position(|run| run.iter().all(Option::is_none))?;
        let count = u32::try_from(page_count).ok()?;
        for page in &mut self.pages[first..first + page_count] {
            *page = Some((owner, None));
        }
        Some((u32::try_from(first).ok()?, count))
    }

    /// Mark every lease owned by `owner` as last used at `epoch`. It cannot be reused until that
    /// epoch is complete; unknown owners are rejected instead of silently changing residency.
    pub fn release(&mut self, owner: u64, epoch: SubmissionEpoch) -> bool {
        let mut found = false;
        for page in &mut self.pages {
            if page.is_some_and(|(page_owner, last_use)| page_owner == owner && last_use.is_none())
            {
                *page = Some((owner, Some(epoch)));
                found = true;
            }
        }
        found
    }
}

/// One admitted WGPU storage-page range. The owner is a Palace-side chunk or work-item identity,
/// not a graphics API resource handle; the recorder maps the fixed range to static bindings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WgpuPageLease {
    owner: u64,
    first_page: u32,
    page_count: u32,
}

impl WgpuPageLease {
    pub const fn owner(self) -> u64 {
        self.owner
    }

    pub const fn first_page(self) -> u32 {
        self.first_page
    }

    pub const fn page_count(self) -> u32 {
        self.page_count
    }
}

/// Backend-owned residency admission for portable WGPU work.
///
/// This intentionally has no `wgpu` dependency: an operator scheduler can first obtain a bounded
/// lease for its input/output work items, while the recorder owns buffer creation and queue
/// submission. Releasing an admitted item records its final submission epoch, so later admission
/// cannot reuse its static pages prematurely.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WgpuPageResidency {
    pool: WgpuPagePool,
    active: Vec<WgpuPageLease>,
}

/// Border policy of the transform-compatible portable resample, spelled out rather than
/// inherited from whichever backend runs it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, id::Identify)]
pub enum PortableResampleBorder {
    /// Coordinates outside the input clamp to its nearest edge voxel (Palace's `Repeat`).
    Repeat,
    /// Coordinates outside the input read as zero (Palace's `Pad0`).
    Pad0,
}

/// Bounded nearest-neighbour resample of one scalar page under an explicit affine transform.
///
/// This is the transform-compatible counterpart of [`PortableResampleLayout`], and deliberately a
/// separate contract: that layout's `floor(output * input / output)` rule is exact integer
/// arithmetic with no transform, no rounding choice and no border, and callers that rely on it
/// must keep getting it. Palace's Vulkan `resample_transform` instead maps every *global* output
/// coordinate through an affine matrix into input voxel coordinates, rounds to the nearest voxel,
/// and applies a border policy; this layout encodes each of those three decisions explicitly so a
/// CPU oracle, a WGPU kernel and the Vulkan operator can be compared instead of assumed alike.
///
/// - **Coordinates** are Palace's fastest-last order: index 0 is the slowest axis. A global
///   output coordinate `g` (the chunk's `output_begin` plus its local coordinate) maps to
///   `p = A · [g0, g1, g2, 1]`, where `A` is a row-major 4x4 matrix whose fourth column is the
///   translation and whose fourth row is `[0, 0, 0, 1]` — projective matrices are refused. Axes
///   beyond the rank are identity. The product is evaluated in `f32` as the translation followed
///   by the axis terms in order, on every backend alike.
/// - **Rounding** is `floor(p + 0.5)`: round half up, in `f32`. GLSL's `round` leaves ties to the
///   implementation and WGSL's `round` is half-to-even, so the rule is written out rather than
///   named; the Vulkan comparison avoids exact ties.
/// - **Border** is [`PortableResampleBorder`]: `Repeat` clamps each rounded coordinate to
///   `[0, extent - 1]`, `Pad0` makes any coordinate outside `[0, extent)` read as zero.
///
/// Output may be one chunk of a larger output tensor, with the same begin/logical/memory
/// convention and zero padding as the other portable layouts.
#[derive(Clone, Debug, PartialEq, id::Identify)]
pub struct PortableAffineResampleLayout {
    input_dimensions: Vec<u32>,
    output_dimensions: Vec<u32>,
    output_begin: Vec<u32>,
    output_logical_dimensions: Vec<u32>,
    output_memory_dimensions: Vec<u32>,
    /// Row-major 4x4, acting on `[g0, g1, g2, 1]`.
    out_to_in: Vec<f32>,
    border: PortableResampleBorder,
}

impl PortableAffineResampleLayout {
    /// Fixed uniform: rank, input extents (3), output extents (3), output begin (3), logical
    /// extents (3), memory extents (3), border, then the 16 matrix coefficients as `f32` bits,
    /// row-major; three trailing zero words round the buffer up to a 16-byte multiple.
    pub const UNIFORM_WORDS: usize = 36;
    const MATRIX_WORD: usize = 17;

    pub fn new(
        input_dimensions: Vec<u32>,
        output_dimensions: Vec<u32>,
        out_to_in: [[f32; 4]; 4],
        border: PortableResampleBorder,
    ) -> Option<Self> {
        let rank = input_dimensions.len();
        if rank == 0
            || rank > 3
            || output_dimensions.len() != rank
            || input_dimensions
                .iter()
                .chain(&output_dimensions)
                .any(|&extent| extent == 0)
            || element_count(&input_dimensions)? > PortableTensorPage::MAX_WORDS
            || element_count(&output_dimensions)? > PortableTensorPage::MAX_WORDS
            || out_to_in.iter().flatten().any(|value| !value.is_finite())
            || out_to_in[3] != [0.0, 0.0, 0.0, 1.0]
        {
            return None;
        }
        // Axes beyond the rank must be inert: identity on their own row, absent from the others.
        for row in 0..3 {
            for column in 0..3 {
                let expected = if row == column { 1.0 } else { 0.0 };
                if (row >= rank || column >= rank) && out_to_in[row][column] != expected {
                    return None;
                }
            }
            if row >= rank && out_to_in[row][3] != 0.0 {
                return None;
            }
        }
        Some(Self {
            input_dimensions,
            output_begin: vec![0; rank],
            output_logical_dimensions: output_dimensions.clone(),
            output_memory_dimensions: output_dimensions.clone(),
            output_dimensions,
            out_to_in: out_to_in.iter().flatten().copied().collect(),
            border,
        })
    }

    pub fn with_output_chunk(
        input_dimensions: Vec<u32>,
        output_dimensions: Vec<u32>,
        out_to_in: [[f32; 4]; 4],
        border: PortableResampleBorder,
        output_begin: Vec<u32>,
        output_logical_dimensions: Vec<u32>,
        output_memory_dimensions: Vec<u32>,
    ) -> Option<Self> {
        let layout = Self::new(
            input_dimensions,
            output_dimensions.clone(),
            out_to_in,
            border,
        )?;
        let rank = layout.input_dimensions.len();
        if output_begin.len() != rank
            || output_logical_dimensions.len() != rank
            || output_memory_dimensions.len() != rank
            || output_logical_dimensions
                .iter()
                .zip(&output_memory_dimensions)
                .any(|(logical, memory)| logical > memory)
            || output_begin
                .iter()
                .zip(&output_logical_dimensions)
                .zip(&output_dimensions)
                .any(|((begin, logical), output)| begin.checked_add(*logical) > Some(*output))
            || element_count(&output_memory_dimensions)? > PortableTensorPage::MAX_WORDS
        {
            return None;
        }
        Some(Self {
            output_begin,
            output_logical_dimensions,
            output_memory_dimensions,
            ..layout
        })
    }

    pub fn rank(&self) -> usize {
        self.input_dimensions.len()
    }
    pub fn border(&self) -> PortableResampleBorder {
        self.border
    }
    pub fn input_dimensions(&self) -> &[u32] {
        &self.input_dimensions
    }
    pub fn output_dimensions(&self) -> &[u32] {
        &self.output_dimensions
    }
    pub fn out_to_in(&self) -> [[f32; 4]; 4] {
        std::array::from_fn(|row| std::array::from_fn(|column| self.coefficient(row, column)))
    }
    pub fn input_words(&self) -> usize {
        element_count(&self.input_dimensions).expect("validated layout")
    }
    pub fn output_words(&self) -> usize {
        element_count(&self.output_memory_dimensions).expect("validated layout")
    }
    fn coefficient(&self, row: usize, column: usize) -> f32 {
        self.out_to_in[row * 4 + column]
    }

    pub fn uniform_words(&self) -> [u32; Self::UNIFORM_WORDS] {
        let mut words = [0_u32; Self::UNIFORM_WORDS];
        words[0] = self.rank() as u32;
        words[1..16].fill(1);
        words[7..10].fill(0);
        for axis in 0..self.rank() {
            words[1 + axis] = self.input_dimensions[axis];
            words[4 + axis] = self.output_dimensions[axis];
            words[7 + axis] = self.output_begin[axis];
            words[10 + axis] = self.output_logical_dimensions[axis];
            words[13 + axis] = self.output_memory_dimensions[axis];
        }
        words[16] = match self.border {
            PortableResampleBorder::Repeat => 0,
            PortableResampleBorder::Pad0 => 1,
        };
        for (index, value) in self.out_to_in.iter().enumerate() {
            words[Self::MATRIX_WORD + index] = value.to_bits();
        }
        words
    }

    /// The input word an output word reads, or `None` when it is zero: memory padding beyond
    /// the logical extent, or a `Pad0` coordinate outside the input.
    pub fn input_index_for_output(&self, output_index: usize) -> Option<usize> {
        if output_index >= self.output_words() {
            return None;
        }
        let rank = self.rank();
        let mut remaining = output_index;
        let mut global = [0.0_f32; 3];
        for axis in (0..rank).rev() {
            let memory = self.output_memory_dimensions[axis] as usize;
            let coordinate = remaining % memory;
            remaining /= memory;
            if coordinate >= self.output_logical_dimensions[axis] as usize {
                return None;
            }
            global[axis] = (self.output_begin[axis] as usize + coordinate) as f32;
        }
        let mut input_index = 0_usize;
        let mut stride = 1_usize;
        for axis in (0..rank).rev() {
            let mut position = self.coefficient(axis, 3);
            for (column, coordinate) in global.iter().enumerate().take(rank) {
                position += self.coefficient(axis, column) * coordinate;
            }
            let rounded = (position + 0.5).floor();
            let extent = self.input_dimensions[axis] as f32;
            let coordinate = match self.border {
                PortableResampleBorder::Repeat => rounded.clamp(0.0, extent - 1.0),
                PortableResampleBorder::Pad0 => {
                    if rounded < 0.0 || rounded >= extent {
                        return None;
                    }
                    rounded
                }
            };
            input_index += coordinate as usize * stride;
            stride *= self.input_dimensions[axis] as usize;
        }
        Some(input_index)
    }

    /// Reference execution for a scalar page, the authority the WGPU kernel and the Vulkan
    /// comparison are held to.
    pub fn resample_words(&self, input: &[u32]) -> Option<Vec<u32>> {
        if input.len() != self.input_words() {
            return None;
        }
        Some(
            (0..self.output_words())
                .map(|output| {
                    self.input_index_for_output(output)
                        .map(|input_index| input[input_index])
                        .unwrap_or(0)
                })
                .collect(),
        )
    }
}

/// The first bounded operator kernels that can be recorded without Vulkan-only features.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortableOperatorKind {
    RechunkTwoRows,
    RechunkNd,
    SliceOrthogonal,
    ResampleNearest2x,
    ResampleNearest1d,
    ResampleNearestNd,
    ResampleAffineNd,
}

/// Backend-neutral work selected by Palace's tensor scheduler before a recorder is chosen.
///
/// Owners name the source and destination work items in the bounded page pool. They must differ:
/// allowing an in-place alias here would silently invalidate the producer lifetime that the
/// existing task graph tracks separately.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortableOperatorRequest {
    kind: PortableOperatorKind,
    source_owner: u64,
    destination_owner: u64,
    input_words: usize,
    output_words: usize,
    resample_uniform_words: Option<[u32; 16]>,
    rechunk_uniform_words: Option<[u32; 13]>,
    affine_uniform_words: Option<[u32; PortableAffineResampleLayout::UNIFORM_WORDS]>,
}

/// Object-safe portable recorder injected by a runtime without making Palace core depend on a
/// graphics API. Its input/output are deliberately bounded host words for the first two kernels;
/// general tensor storage will replace this transport as the scheduler migration expands.
pub trait PortableOperatorRecorder {
    fn record_portable_operator(
        &self,
        request: PortableOperatorRequest,
        input: &[u32],
    ) -> Result<Vec<u32>, String>;

    /// Render one bounded scalar-page DVR frame when the installed backend supports it. The
    /// default keeps existing recorder implementations and Vulkan-only operators unchanged;
    /// migrated raycasters opt in explicitly through the runtime's existing recorder seam.
    fn record_portable_dvr_page_frame(
        &self,
        _transfer: &PortableTransferFunction,
        _input: &PortableDvrPageFrameInput,
        _opacity_reference: f32,
    ) -> Result<PortableFrameAttachments, String> {
        Err("installed portable recorder does not support page DVR frames".into())
    }

    /// Render a bounded ordered physical scene.  This separate entry point deliberately prevents
    /// callers from flattening transformed layers into the single-volume page-DVR contract and
    /// accidentally losing per-channel transfer ownership or renderer-paired depth.
    fn record_portable_dvr_scene_frame(
        &self,
        _input: &PortableDvrSceneFrameInput,
    ) -> Result<PortableFrameAttachments, String> {
        Err("installed portable recorder does not support ordered scene DVR frames".into())
    }

    /// Composite ordered projected annotations over a frame this same recorder produced.  It is
    /// a separate entry point so a caller cannot smuggle annotations into the volume pass and
    /// lose the renderer-owned first-opacity attachment that picking depends on.
    fn record_portable_annotation_composite(
        &self,
        _input: &PortableAnnotationCompositeInput,
    ) -> Result<PortableFrameAttachments, String> {
        Err("installed portable recorder does not support annotation compositing".into())
    }

    fn record_portable_page(
        &self,
        request: PortableOperatorRequest,
        input: PortableTensorPage,
    ) -> Result<PortableTensorPage, String> {
        if input.owner() != request.source_owner() {
            return Err("portable operator input page owner does not match the request".into());
        }
        let output = self.record_portable_operator(request, input.words())?;
        PortableTensorPage::new(request.destination_owner(), output)
            .ok_or_else(|| "portable recorder returned an oversized output page".into())
    }
}

/// Bounded host-visible staging representation for one portable tensor page.
///
/// This is deliberately a value rather than a Vulkan/WGPU handle: task scheduling can move it
/// between CPU decode, portable recording, and readback without exposing device addresses. The
/// owner must match a `PortableOperatorRequest` endpoint before a recorder accepts it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortableTensorPage {
    owner: u64,
    words: std::sync::Arc<Vec<u32>>,
}

/// Scalar types that can cross the CPU-chunk/portable-page boundary losslessly.
pub trait PortablePageScalar: Copy {
    fn into_portable_word(self) -> u32;
    fn try_from_portable_word(word: u32) -> Option<Self>;
}

impl PortablePageScalar for u16 {
    fn into_portable_word(self) -> u32 {
        u32::from(self)
    }
    fn try_from_portable_word(word: u32) -> Option<Self> {
        u16::try_from(word).ok()
    }
}

impl PortablePageScalar for u32 {
    fn into_portable_word(self) -> u32 {
        self
    }
    fn try_from_portable_word(word: u32) -> Option<Self> {
        Some(word)
    }
}

/// Bounded row-major nearest-neighbour resample layout for scalar portable pages.
///
/// Coordinates are interpreted in Palace's existing fastest-last row-major order. Each output
/// coordinate maps to `floor(output * input_extent / output_extent)`, keeping every sampled input
/// coordinate in bounds and making the CPU and future WGSL implementations comparable.
#[derive(Clone, Debug, Eq, PartialEq, id::Identify)]
pub struct PortableResampleLayout {
    input_dimensions: Vec<u32>,
    output_dimensions: Vec<u32>,
    output_begin: Vec<u32>,
    output_logical_dimensions: Vec<u32>,
    output_memory_dimensions: Vec<u32>,
}

impl PortableResampleLayout {
    pub fn with_output_chunk(
        input_dimensions: Vec<u32>,
        output_dimensions: Vec<u32>,
        output_begin: Vec<u32>,
        output_logical_dimensions: Vec<u32>,
        output_memory_dimensions: Vec<u32>,
    ) -> Option<Self> {
        let layout = Self::new(input_dimensions, output_dimensions.clone())?;
        if output_begin.len() != layout.input_dimensions.len()
            || output_logical_dimensions.len() != layout.input_dimensions.len()
            || output_memory_dimensions.len() != layout.input_dimensions.len()
            || output_logical_dimensions
                .iter()
                .zip(&output_memory_dimensions)
                .any(|(logical, memory)| logical > memory)
            || output_begin
                .iter()
                .zip(&output_logical_dimensions)
                .zip(&output_dimensions)
                .any(|((begin, logical), output)| begin.checked_add(*logical) > Some(*output))
            || element_count(&output_memory_dimensions)? > PortableTensorPage::MAX_WORDS
        {
            return None;
        }
        Some(Self {
            output_begin,
            output_logical_dimensions,
            output_memory_dimensions,
            ..layout
        })
    }
    pub fn new(input_dimensions: Vec<u32>, output_dimensions: Vec<u32>) -> Option<Self> {
        if input_dimensions.is_empty()
            || input_dimensions.len() > 3
            || input_dimensions.len() != output_dimensions.len()
            || input_dimensions
                .iter()
                .chain(&output_dimensions)
                .any(|&v| v == 0)
            || input_dimensions
                .iter()
                .zip(&output_dimensions)
                .any(|(input, output)| output > input)
            || element_count(&input_dimensions)? > PortableTensorPage::MAX_WORDS
            || element_count(&output_dimensions)? > PortableTensorPage::MAX_WORDS
        {
            None
        } else {
            Some(Self {
                input_dimensions,
                output_begin: vec![0; output_dimensions.len()],
                output_logical_dimensions: output_dimensions.clone(),
                output_memory_dimensions: output_dimensions.clone(),
                output_dimensions,
            })
        }
    }

    pub fn input_words(&self) -> usize {
        element_count(&self.input_dimensions).expect("validated layout")
    }

    /// Fixed little-endian-unambiguous uniform words: rank, input XYZ padded with one, then
    /// output XYZ padded with one. It avoids a dynamically indexed binding or push constants.
    pub fn uniform_words(&self) -> [u32; 16] {
        let mut words = [1_u32; 16];
        words[0] = self.input_dimensions.len() as u32;
        words[7..10].fill(0);
        for (axis, &extent) in self.input_dimensions.iter().enumerate() {
            words[1 + axis] = extent;
        }
        for (axis, &extent) in self.output_dimensions.iter().enumerate() {
            words[4 + axis] = extent;
        }
        for (axis, &coordinate) in self.output_begin.iter().enumerate() {
            words[7 + axis] = coordinate;
        }
        for (axis, &extent) in self.output_logical_dimensions.iter().enumerate() {
            words[10 + axis] = extent;
        }
        for (axis, &extent) in self.output_memory_dimensions.iter().enumerate() {
            words[13 + axis] = extent;
        }
        words
    }
    pub fn output_words(&self) -> usize {
        element_count(&self.output_memory_dimensions).expect("validated layout")
    }

    pub fn input_index_for_output(&self, output_index: usize) -> Option<usize> {
        if output_index >= self.output_words() {
            return None;
        }
        let mut remaining = output_index;
        let mut input_index = 0_usize;
        let mut input_stride = 1_usize;
        for axis in (0..self.output_dimensions.len()).rev() {
            let output_extent = self.output_memory_dimensions[axis] as usize;
            let output_coordinate = remaining % output_extent;
            remaining /= output_extent;
            if output_coordinate >= self.output_logical_dimensions[axis] as usize {
                return None;
            }
            let input_coordinate = (self.output_begin[axis] as usize + output_coordinate)
                * self.input_dimensions[axis] as usize
                / self.output_dimensions[axis] as usize;
            input_index += input_coordinate * input_stride;
            input_stride *= self.input_dimensions[axis] as usize;
        }
        Some(input_index)
    }

    /// Reference execution for a scalar page. This is used by CPU-page adapters and GPU
    /// regressions to compare the complete output against the same coordinate authority.
    pub fn resample_words(&self, input: &[u32]) -> Option<Vec<u32>> {
        if input.len() != self.input_words() {
            return None;
        }
        Some(
            (0..self.output_words())
                .map(|output| {
                    self.input_index_for_output(output)
                        .map(|input_index| input[input_index])
                        .unwrap_or(0)
                })
                .collect(),
        )
    }
}

/// Bounded row-major extraction of one output chunk from a complete portable input page.
///
/// Unlike resampling, this preserves every scalar exactly and records the output chunk origin.
/// It is the shared coordinate authority for the first portable rechunk adapter: input and
/// output dimensions use the same fastest-last ordering as `PortableResampleLayout`.
#[derive(Clone, Debug, Eq, PartialEq, id::Identify)]
pub struct PortableRechunkLayout {
    input_dimensions: Vec<u32>,
    output_begin: Vec<u32>,
    output_dimensions: Vec<u32>,
    memory_dimensions: Vec<u32>,
}

/// Bounded extraction of an untransformed orthogonal plane from one complete three-dimensional
/// portable page.
///
/// This is the scalar-coordinate foundation for the portable sliceviewer route. Its output axes
/// deliberately match the legacy sliceviewer: `[vertical, horizontal]`, where horizontal and
/// vertical source axes are `(2, 1)`, `(2, 0)`, and `(1, 0)` for selected source axes `0`, `1`,
/// and `2` respectively. The transfer function and physical pixel transform remain separate
/// stages; keeping this layout raw makes the initial CPU oracle useful to both renderers.
#[derive(Clone, Debug, Eq, PartialEq, id::Identify)]
pub struct PortableOrthogonalSliceLayout {
    input_dimensions: [u32; 3],
    slice_axis: u32,
    slice_index: u32,
    output_logical_dimensions: [u32; 2],
    output_memory_dimensions: [u32; 2],
}

impl PortableOrthogonalSliceLayout {
    /// Creates one full-resolution plane. The allocated output may be larger than the visible
    /// plane so an edge frame has a fixed row stride; that padding is zero-filled by
    /// [`Self::slice_words`].
    pub fn new(
        input_dimensions: [u32; 3],
        slice_axis: u32,
        slice_index: u32,
        output_memory_dimensions: [u32; 2],
    ) -> Option<Self> {
        if input_dimensions.iter().any(|&extent| extent == 0)
            || slice_axis >= 3
            || slice_index >= input_dimensions[slice_axis as usize]
            || output_memory_dimensions.iter().any(|&extent| extent == 0)
            || element_count(&input_dimensions)? > PortableTensorPage::MAX_WORDS * 4
        {
            return None;
        }
        let (horizontal_axis, vertical_axis) = Self::plane_axes(slice_axis);
        let output_logical_dimensions = [
            input_dimensions[vertical_axis],
            input_dimensions[horizontal_axis],
        ];
        if output_logical_dimensions
            .iter()
            .zip(output_memory_dimensions)
            .any(|(&logical, memory)| logical > memory)
            || element_count(&output_memory_dimensions)? > PortableTensorPage::MAX_WORDS
        {
            return None;
        }
        Some(Self {
            input_dimensions,
            slice_axis,
            slice_index,
            output_logical_dimensions,
            output_memory_dimensions,
        })
    }

    fn plane_axes(slice_axis: u32) -> (usize, usize) {
        match slice_axis {
            0 => (2, 1),
            1 => (2, 0),
            2 => (1, 0),
            _ => unreachable!("validated slice axis"),
        }
    }

    pub fn input_words(&self) -> usize {
        element_count(&self.input_dimensions).expect("validated layout")
    }

    pub fn output_words(&self) -> usize {
        element_count(&self.output_memory_dimensions).expect("validated layout")
    }

    /// Fixed words for a future recorder: input XYZ, selected axis/index, then logical and
    /// allocated output `[vertical, horizontal]` dimensions.
    pub fn uniform_words(&self) -> [u32; 9] {
        [
            self.input_dimensions[0],
            self.input_dimensions[1],
            self.input_dimensions[2],
            self.slice_axis,
            self.slice_index,
            self.output_logical_dimensions[0],
            self.output_logical_dimensions[1],
            self.output_memory_dimensions[0],
            self.output_memory_dimensions[1],
        ]
    }

    /// Maps a row-major output word to the source page. Padded output cells return `None`.
    pub fn input_index_for_output(&self, output_index: usize) -> Option<usize> {
        if output_index >= self.output_words() {
            return None;
        }
        let horizontal = output_index % self.output_memory_dimensions[1] as usize;
        let vertical = output_index / self.output_memory_dimensions[1] as usize;
        if vertical >= self.output_logical_dimensions[0] as usize
            || horizontal >= self.output_logical_dimensions[1] as usize
        {
            return None;
        }
        let (horizontal_axis, vertical_axis) = Self::plane_axes(self.slice_axis);
        let mut source = [0_usize; 3];
        source[self.slice_axis as usize] = self.slice_index as usize;
        source[vertical_axis] = vertical;
        source[horizontal_axis] = horizontal;
        Some(
            (source[0] * self.input_dimensions[1] as usize + source[1])
                * self.input_dimensions[2] as usize
                + source[2],
        )
    }

    /// CPU reference execution for the first portable sliceviewer stage. It returns raw scalar
    /// words so transfer-function evaluation remains an explicit, independently testable pass.
    pub fn slice_words(&self, input: &[u32]) -> Option<Vec<u32>> {
        if input.len() != self.input_words() {
            return None;
        }
        Some(
            (0..self.output_words())
                .map(|output| {
                    self.input_index_for_output(output)
                        .map(|source| input[source])
                        .unwrap_or(0)
                })
                .collect(),
        )
    }

    /// CPU extraction from the ordered static four-page representation. A page sequence is
    /// deliberately explicit so a WGPU kernel can use the identical page/word lookup.
    pub fn slice_page_words(&self, pages: &[PortableTensorPage]) -> Option<Vec<u32>> {
        if pages.is_empty() || pages.len() > 4 {
            return None;
        }
        let total = pages
            .iter()
            .try_fold(0_usize, |sum, page| sum.checked_add(page.words().len()))?;
        if total < self.input_words()
            || pages.iter().enumerate().any(|(index, page)| {
                pages[..index]
                    .iter()
                    .any(|previous| previous.owner() == page.owner())
            })
        {
            return None;
        }
        (0..self.output_words())
            .map(|output| {
                let source = self.input_index_for_output(output)?;
                let mut remaining = source;
                for page in pages {
                    if remaining < page.words().len() {
                        return Some(page.words()[remaining]);
                    }
                    remaining -= page.words().len();
                }
                None
            })
            .collect()
    }
}

impl PortableRechunkLayout {
    pub fn new(
        input_dimensions: Vec<u32>,
        output_begin: Vec<u32>,
        output_dimensions: Vec<u32>,
    ) -> Option<Self> {
        Self::with_memory_dimensions(
            input_dimensions,
            output_begin,
            output_dimensions.clone(),
            output_dimensions,
        )
    }

    /// Construct a layout for a possibly partial edge chunk. `output_dimensions` is the logical
    /// in-volume region; `memory_dimensions` is the allocated chunk stride. Padded cells are
    /// explicitly emitted as zero portable words, never sampled from beyond the source volume.
    pub fn with_memory_dimensions(
        input_dimensions: Vec<u32>,
        output_begin: Vec<u32>,
        output_dimensions: Vec<u32>,
        memory_dimensions: Vec<u32>,
    ) -> Option<Self> {
        if input_dimensions.is_empty()
            || input_dimensions.len() > 3
            || input_dimensions.len() != output_begin.len()
            || input_dimensions.len() != output_dimensions.len()
            || input_dimensions.len() != memory_dimensions.len()
            || input_dimensions
                .iter()
                .chain(&output_dimensions)
                .chain(&memory_dimensions)
                .any(|&v| v == 0)
            || output_dimensions
                .iter()
                .zip(&memory_dimensions)
                .any(|(&logical, &memory)| logical > memory)
            || input_dimensions
                .iter()
                .zip(&output_begin)
                .zip(&output_dimensions)
                .any(|((&input, &begin), &output)| {
                    begin.checked_add(output).is_none_or(|end| end > input)
                })
            || element_count(&input_dimensions)? > PortableTensorPage::MAX_WORDS
            || element_count(&memory_dimensions)? > PortableTensorPage::MAX_WORDS
        {
            None
        } else {
            Some(Self {
                input_dimensions,
                output_begin,
                output_dimensions,
                memory_dimensions,
            })
        }
    }

    pub fn input_words(&self) -> usize {
        element_count(&self.input_dimensions).expect("validated layout")
    }

    pub fn output_words(&self) -> usize {
        element_count(&self.memory_dimensions).expect("validated layout")
    }

    /// Fixed words for WGPU: rank, input XYZ, output origin XYZ, logical XYZ, memory XYZ.
    pub fn uniform_words(&self) -> [u32; 13] {
        let mut words = [1_u32; 13];
        words[0] = self.input_dimensions.len() as u32;
        for (axis, &extent) in self.input_dimensions.iter().enumerate() {
            words[1 + axis] = extent;
        }
        for (axis, &begin) in self.output_begin.iter().enumerate() {
            words[4 + axis] = begin;
        }
        for (axis, &extent) in self.output_dimensions.iter().enumerate() {
            words[7 + axis] = extent;
        }
        for (axis, &extent) in self.memory_dimensions.iter().enumerate() {
            words[10 + axis] = extent;
        }
        words
    }

    pub fn input_index_for_output(&self, output_index: usize) -> Option<usize> {
        if output_index >= self.output_words() {
            return None;
        }
        let mut remaining = output_index;
        let mut input_index = 0_usize;
        let mut input_stride = 1_usize;
        for axis in (0..self.memory_dimensions.len()).rev() {
            let output_extent = self.memory_dimensions[axis] as usize;
            let output_coordinate = remaining % output_extent;
            remaining /= output_extent;
            if output_coordinate >= self.output_dimensions[axis] as usize {
                return None;
            }
            input_index += (self.output_begin[axis] as usize + output_coordinate) * input_stride;
            input_stride *= self.input_dimensions[axis] as usize;
        }
        Some(input_index)
    }

    pub fn rechunk_words(&self, input: &[u32]) -> Option<Vec<u32>> {
        if input.len() != self.input_words() {
            return None;
        }
        Some(
            (0..self.output_words())
                .map(|output| {
                    self.input_index_for_output(output)
                        .map(|input_index| input[input_index])
                        .unwrap_or(0)
                })
                .collect(),
        )
    }
}

/// One bounded step of a rechunk whose whole input does not fit a single portable page.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortableRechunkWindow {
    layout: PortableRechunkLayout,
    input_offset: usize,
    output_offset: usize,
}

impl PortableRechunkWindow {
    /// The bounded layout for this step. Its input fits one page, so it can be recorded by the
    /// existing fixed-binding rechunk kernel unchanged.
    pub const fn layout(&self) -> &PortableRechunkLayout {
        &self.layout
    }

    /// Where this window's input words begin in the full input. The split is along the slowest
    /// axis, so the run is contiguous and a caller can stream it without gathering.
    pub const fn input_offset(&self) -> usize {
        self.input_offset
    }

    /// Where this window's output words begin in the full output memory, likewise contiguous.
    pub const fn output_offset(&self) -> usize {
        self.output_offset
    }
}

/// A rechunk expressed as a sequence of page-bounded windows.
///
/// [`PortableRechunkLayout`] requires the *whole* input to fit one 4 MiB page, which caps a source
/// at about a million voxels — far below the volumes this renderer targets. This splits the work
/// along the slowest axis into windows that each satisfy that bound, so an arbitrarily tall input
/// can be rechunked by replaying one bounded kernel.
///
/// Zero padding stays explicit rather than becoming an emergent property of the split. Padding on
/// the fast axes remains inside each window's own memory extent, exactly as the single-window
/// layout emits it; padding on the split axis is not covered by any window and is reported
/// separately as [`Self::padding_words`], which the caller zero-fills. The two together are the
/// whole output, and a test asserts that.
///
/// The split axis is the slowest one, so both the input run and the output run of every window are
/// contiguous. Splitting a fast axis would make them strided and is not offered.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortableRechunkStream {
    windows: Vec<PortableRechunkWindow>,
    output_words: usize,
    padding_words: usize,
}

impl PortableRechunkStream {
    pub fn new(
        input_dimensions: Vec<u32>,
        output_begin: Vec<u32>,
        output_dimensions: Vec<u32>,
        memory_dimensions: Vec<u32>,
    ) -> Option<Self> {
        let rank = input_dimensions.len();
        if rank == 0
            || rank > 3
            || output_begin.len() != rank
            || output_dimensions.len() != rank
            || memory_dimensions.len() != rank
            || input_dimensions
                .iter()
                .chain(&output_dimensions)
                .chain(&memory_dimensions)
                .any(|&extent| extent == 0)
            || output_dimensions
                .iter()
                .zip(&memory_dimensions)
                .any(|(&logical, &memory)| logical > memory)
            || input_dimensions
                .iter()
                .zip(&output_begin)
                .zip(&output_dimensions)
                .any(|((&input, &begin), &output)| {
                    begin.checked_add(output).is_none_or(|end| end > input)
                })
        {
            return None;
        }
        // Extent of one slice along the split axis, on both sides.
        let input_slice = element_count(&input_dimensions[1..])?;
        let memory_slice = element_count(&memory_dimensions[1..])?;
        let widest = input_slice.max(memory_slice);
        if widest == 0 || widest > PortableTensorPage::MAX_WORDS {
            // A single slice already exceeds the page bound, so no split along this axis helps.
            // Splitting a fast axis instead would make the runs strided; that is a separate
            // contract, not a silent fallback.
            return None;
        }
        let rows_per_window = PortableTensorPage::MAX_WORDS / widest;
        let logical_rows = output_dimensions[0] as usize;
        let mut windows = Vec::new();
        let mut row = 0_usize;
        while row < logical_rows {
            let rows = rows_per_window.min(logical_rows - row);
            let mut window_input = input_dimensions.clone();
            window_input[0] = u32::try_from(rows).ok()?;
            let mut window_begin = output_begin.clone();
            window_begin[0] = 0;
            let mut window_output = output_dimensions.clone();
            window_output[0] = u32::try_from(rows).ok()?;
            let mut window_memory = memory_dimensions.clone();
            window_memory[0] = u32::try_from(rows).ok()?;
            let layout = PortableRechunkLayout::with_memory_dimensions(
                window_input,
                window_begin,
                window_output,
                window_memory,
            )?;
            windows.push(PortableRechunkWindow {
                layout,
                input_offset: (output_begin[0] as usize + row).checked_mul(input_slice)?,
                output_offset: row.checked_mul(memory_slice)?,
            });
            row += rows;
        }
        let output_words = element_count(&memory_dimensions)?;
        let padding_words = (memory_dimensions[0] as usize)
            .checked_sub(logical_rows)?
            .checked_mul(memory_slice)?;
        Some(Self {
            windows,
            output_words,
            padding_words,
        })
    }

    pub fn windows(&self) -> &[PortableRechunkWindow] {
        &self.windows
    }

    /// Total words of the assembled output, windows plus split-axis padding.
    pub const fn output_words(&self) -> usize {
        self.output_words
    }

    /// Words of split-axis padding no window covers. The caller zero-fills them.
    pub const fn padding_words(&self) -> usize {
        self.padding_words
    }

    /// CPU reference for the assembled result, for tests and for a host without an adapter.
    pub fn rechunk_words(&self, input: &[u32]) -> Option<Vec<u32>> {
        let mut output = vec![0_u32; self.output_words];
        for window in &self.windows {
            let words = window.layout.input_words();
            let slice = input.get(window.input_offset..window.input_offset + words)?;
            let produced = window.layout.rechunk_words(slice)?;
            let destination =
                output.get_mut(window.output_offset..window.output_offset + produced.len())?;
            destination.copy_from_slice(&produced);
        }
        Some(output)
    }
}

fn element_count(dimensions: &[u32]) -> Option<usize> {
    dimensions
        .iter()
        .try_fold(1_usize, |count, &extent| count.checked_mul(extent as usize))
}

impl PortableTensorPage {
    pub const MAX_WORDS: usize = 4 * 1024 * 1024 / std::mem::size_of::<u32>();

    pub fn new(owner: u64, words: Vec<u32>) -> Option<Self> {
        (owner != 0 && words.len() <= Self::MAX_WORDS).then_some(Self {
            owner,
            words: std::sync::Arc::new(words),
        })
    }

    pub const fn owner(&self) -> u64 {
        self.owner
    }
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// Whether two page handles share the same immutable host allocation.
    ///
    /// Portable backends use this as a process-local upload-cache identity. Owner tags alone are
    /// insufficient because a later residency generation may deliberately reuse an owner for
    /// different words; pointer identity stays valid because cache entries retain a page clone.
    pub fn shares_storage_with(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.words, &other.words)
    }
    pub fn into_words(self) -> Vec<u32> {
        std::sync::Arc::try_unwrap(self.words).unwrap_or_else(|words| (*words).clone())
    }

    /// Convert the viewer's common `u16` scalar tensor page to portable `u32` storage without
    /// depending on host byte layout or alignment.
    pub fn from_u16(owner: u64, values: &[u16]) -> Option<Self> {
        Self::from_scalars(owner, values)
    }

    /// Convert a portable scalar page back to `u16`, rejecting rather than truncating values
    /// that cannot be represented by the destination tensor type.
    pub fn to_u16(&self) -> Option<Vec<u16>> {
        self.to_scalars()
    }

    pub fn from_scalars<T: PortablePageScalar>(owner: u64, values: &[T]) -> Option<Self> {
        Self::new(
            owner,
            values.iter().copied().map(T::into_portable_word).collect(),
        )
    }

    pub fn to_scalars<T: PortablePageScalar>(&self) -> Option<Vec<T>> {
        self.words
            .iter()
            .copied()
            .map(T::try_from_portable_word)
            .collect()
    }

    /// CPU portable-page fallback using the same ND layout that the WGPU recorder will bind.
    /// The destination owner is explicit, preserving the scheduler's non-aliasing invariant.
    pub fn resample_with(
        &self,
        destination_owner: u64,
        layout: &PortableResampleLayout,
    ) -> Option<Self> {
        Self::new(destination_owner, layout.resample_words(self.words())?)
    }

    /// Convert a typed CPU chunk to a portable page, execute the authoritative CPU fallback,
    /// and convert it back without exposing a byte-layout cast to an operator closure.
    pub fn resample_scalars<T: PortablePageScalar>(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableResampleLayout,
        input: &[T],
    ) -> Option<Vec<T>> {
        Self::from_scalars(source_owner, input)?
            .resample_with(destination_owner, layout)?
            .to_scalars()
    }

    /// CPU fallback for the transform-compatible resample, same ownership rule as `resample_with`.
    pub fn resample_affine_with(
        &self,
        destination_owner: u64,
        layout: &PortableAffineResampleLayout,
    ) -> Option<Self> {
        Self::new(destination_owner, layout.resample_words(self.words())?)
    }

    pub fn resample_affine_scalars<T: PortablePageScalar>(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableAffineResampleLayout,
        input: &[T],
    ) -> Option<Vec<T>> {
        Self::from_scalars(source_owner, input)?
            .resample_affine_with(destination_owner, layout)?
            .to_scalars()
    }

    pub fn rechunk_with(
        &self,
        destination_owner: u64,
        layout: &PortableRechunkLayout,
    ) -> Option<Self> {
        Self::new(destination_owner, layout.rechunk_words(self.words())?)
    }

    pub fn rechunk_scalars<T: PortablePageScalar>(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableRechunkLayout,
        input: &[T],
    ) -> Option<Vec<T>> {
        Self::from_scalars(source_owner, input)?
            .rechunk_with(destination_owner, layout)?
            .to_scalars()
    }

    /// CPU fallback for a portable orthogonal slice, preserving the scheduler's explicit page
    /// ownership just as rechunk and resample do.
    pub fn slice_orthogonal_with(
        &self,
        destination_owner: u64,
        layout: &PortableOrthogonalSliceLayout,
    ) -> Option<Self> {
        Self::new(destination_owner, layout.slice_words(self.words())?)
    }

    pub fn slice_orthogonal_scalars<T: PortablePageScalar>(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableOrthogonalSliceLayout,
        input: &[T],
    ) -> Option<Vec<T>> {
        Self::from_scalars(source_owner, input)?
            .slice_orthogonal_with(destination_owner, layout)?
            .to_scalars()
    }
}

impl PortableOperatorRequest {
    pub const fn new(
        kind: PortableOperatorKind,
        source_owner: u64,
        destination_owner: u64,
    ) -> Option<Self> {
        if source_owner == 0 || destination_owner == 0 || source_owner == destination_owner {
            None
        } else {
            Some(Self {
                kind,
                source_owner,
                destination_owner,
                input_words: 4,
                output_words: match kind {
                    PortableOperatorKind::RechunkTwoRows => 4,
                    PortableOperatorKind::ResampleNearest2x => 2,
                    PortableOperatorKind::ResampleNearest1d
                    | PortableOperatorKind::ResampleNearestNd
                    | PortableOperatorKind::RechunkNd
                    | PortableOperatorKind::SliceOrthogonal
                    | PortableOperatorKind::ResampleAffineNd => return None,
                },
                resample_uniform_words: None,
                rechunk_uniform_words: None,
                affine_uniform_words: None,
            })
        }
    }

    /// Bounded nearest-neighbour resample of a flattened scalar page. This is the first request
    /// form whose word count matches a real decoded tensor page rather than a fixed probe.
    pub const fn resample_nearest_1d(
        source_owner: u64,
        destination_owner: u64,
        input_words: usize,
        output_words: usize,
    ) -> Option<Self> {
        if source_owner == 0
            || destination_owner == 0
            || source_owner == destination_owner
            || input_words == 0
            || output_words == 0
            || output_words > input_words
            || input_words > PortableTensorPage::MAX_WORDS
        {
            None
        } else {
            Some(Self {
                kind: PortableOperatorKind::ResampleNearest1d,
                source_owner,
                destination_owner,
                input_words,
                output_words,
                resample_uniform_words: Some([
                    1,
                    input_words as u32,
                    1,
                    1,
                    output_words as u32,
                    1,
                    1,
                    0,
                    0,
                    0,
                    output_words as u32,
                    1,
                    1,
                    output_words as u32,
                    1,
                    1,
                ]),
                rechunk_uniform_words: None,
                affine_uniform_words: None,
            })
        }
    }

    /// Bounded ND nearest-neighbour resample with the shared fixed-layout WGPU uniform.
    pub fn resample_nearest_nd(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableResampleLayout,
    ) -> Option<Self> {
        if source_owner == 0 || destination_owner == 0 || source_owner == destination_owner {
            None
        } else {
            Some(Self {
                kind: PortableOperatorKind::ResampleNearestNd,
                source_owner,
                destination_owner,
                input_words: layout.input_words(),
                output_words: layout.output_words(),
                resample_uniform_words: Some(layout.uniform_words()),
                rechunk_uniform_words: None,
                affine_uniform_words: None,
            })
        }
    }

    /// Bounded ND nearest-neighbour resample under an explicit affine transform, centre rounding
    /// and border policy — the transform-compatible path, kept apart from the floor-nearest one.
    pub fn resample_affine_nd(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableAffineResampleLayout,
    ) -> Option<Self> {
        if source_owner == 0 || destination_owner == 0 || source_owner == destination_owner {
            None
        } else {
            Some(Self {
                kind: PortableOperatorKind::ResampleAffineNd,
                source_owner,
                destination_owner,
                input_words: layout.input_words(),
                output_words: layout.output_words(),
                resample_uniform_words: None,
                rechunk_uniform_words: None,
                affine_uniform_words: Some(layout.uniform_words()),
            })
        }
    }

    pub fn rechunk_nd(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableRechunkLayout,
    ) -> Option<Self> {
        if source_owner == 0 || destination_owner == 0 || source_owner == destination_owner {
            None
        } else {
            Some(Self {
                kind: PortableOperatorKind::RechunkNd,
                source_owner,
                destination_owner,
                input_words: layout.input_words(),
                output_words: layout.output_words(),
                resample_uniform_words: None,
                rechunk_uniform_words: Some(layout.uniform_words()),
                affine_uniform_words: None,
            })
        }
    }

    /// Extract one raw orthogonal plane through the backend-neutral recorder boundary.
    pub fn slice_orthogonal(
        source_owner: u64,
        destination_owner: u64,
        layout: &PortableOrthogonalSliceLayout,
    ) -> Option<Self> {
        if source_owner == 0 || destination_owner == 0 || source_owner == destination_owner {
            return None;
        }
        let mut uniform = [0; 13];
        uniform[..9].copy_from_slice(&layout.uniform_words());
        Some(Self {
            kind: PortableOperatorKind::SliceOrthogonal,
            source_owner,
            destination_owner,
            input_words: layout.input_words(),
            output_words: layout.output_words(),
            resample_uniform_words: None,
            rechunk_uniform_words: Some(uniform),
            affine_uniform_words: None,
        })
    }

    pub const fn kind(self) -> PortableOperatorKind {
        self.kind
    }
    pub const fn source_owner(self) -> u64 {
        self.source_owner
    }
    pub const fn destination_owner(self) -> u64 {
        self.destination_owner
    }
    pub const fn input_words(self) -> usize {
        self.input_words
    }
    pub const fn output_words(self) -> usize {
        self.output_words
    }
    pub const fn resample_uniform_words(self) -> Option<[u32; 16]> {
        self.resample_uniform_words
    }
    pub const fn rechunk_uniform_words(self) -> Option<[u32; 13]> {
        self.rechunk_uniform_words
    }
    pub const fn affine_uniform_words(
        self,
    ) -> Option<[u32; PortableAffineResampleLayout::UNIFORM_WORDS]> {
        self.affine_uniform_words
    }
}

impl WgpuPageResidency {
    pub fn new(page_count: usize) -> Option<Self> {
        Some(Self {
            pool: WgpuPagePool::new(page_count)?,
            active: Vec::new(),
        })
    }

    /// Admit an operator work item into a contiguous static page range.
    pub fn admit(
        &mut self,
        owner: u64,
        page_count: usize,
        tracker: &impl SubmissionTracker,
    ) -> Option<WgpuPageLease> {
        if self.active.iter().any(|lease| lease.owner == owner) {
            return None;
        }
        let (first_page, page_count) = self.pool.acquire(owner, page_count, tracker)?;
        let lease = WgpuPageLease {
            owner,
            first_page,
            page_count,
        };
        self.active.push(lease);
        Some(lease)
    }

    pub fn active_lease(&self, owner: u64) -> Option<WgpuPageLease> {
        self.active
            .iter()
            .copied()
            .find(|lease| lease.owner == owner)
    }

    /// Retire an admitted item after the submission that last references its pages.
    pub fn retire(&mut self, owner: u64, epoch: SubmissionEpoch) -> bool {
        let Some(index) = self.active.iter().position(|lease| lease.owner == owner) else {
            return false;
        };
        if !self.pool.release(owner, epoch) {
            return false;
        }
        self.active.swap_remove(index);
        true
    }
}

/// The primitive topology accepted by the first bounded portable annotation pass.
///
/// A general polygon is triangulated by the scene/renderer before it reaches this boundary. This
/// keeps the GPU record fixed-size and lets a portable backend retain static bindings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum ProjectedPrimitiveKind {
    Point = 1,
    Segment = 2,
    Triangle = 3,
}

/// One depth-testable screen-space annotation primitive for a portable render pass.
///
/// The record preserves a stable application ID without silently truncating it: only IDs that
/// fit the first backend's `u32` ID attachment are admitted. `ray_distance` must be derived from
/// the same camera/physical transform used by the volume pass and is compared directly with its
/// first-opacity distance attachment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedAnnotationPrimitive {
    kind: ProjectedPrimitiveKind,
    annotation_id: u32,
    color_srgb: [u8; 3],
    transparency: u8,
    radius: f32,
    vertices: [[f32; 3]; 3],
}

impl ProjectedAnnotationPrimitive {
    /// Kind, stable ID, packed sRGB colour, radius, then three `(x, y, ray_distance)` vertices.
    pub const WORDS: usize = 13;

    pub fn point(
        annotation_id: u64,
        color_srgb: [u8; 3],
        radius: f32,
        center: [f32; 3],
    ) -> Option<Self> {
        Self::new(
            ProjectedPrimitiveKind::Point,
            annotation_id,
            color_srgb,
            radius,
            [center; 3],
        )
    }

    pub fn segment(
        annotation_id: u64,
        color_srgb: [u8; 3],
        radius: f32,
        start: [f32; 3],
        end: [f32; 3],
    ) -> Option<Self> {
        Self::new(
            ProjectedPrimitiveKind::Segment,
            annotation_id,
            color_srgb,
            radius,
            [start, end, end],
        )
    }

    pub fn triangle(
        annotation_id: u64,
        color_srgb: [u8; 3],
        vertices: [[f32; 3]; 3],
    ) -> Option<Self> {
        Self::new(
            ProjectedPrimitiveKind::Triangle,
            annotation_id,
            color_srgb,
            0.0,
            vertices,
        )
    }

    fn new(
        kind: ProjectedPrimitiveKind,
        annotation_id: u64,
        color_srgb: [u8; 3],
        radius: f32,
        vertices: [[f32; 3]; 3],
    ) -> Option<Self> {
        let annotation_id = u32::try_from(annotation_id).ok()?;
        (annotation_id != 0
            && radius.is_finite()
            && radius >= 0.0
            && vertices.iter().flatten().all(|value| value.is_finite())
            && vertices.iter().all(|vertex| vertex[2] >= 0.0))
        .then_some(Self {
            kind,
            annotation_id,
            color_srgb,
            transparency: 0,
            radius,
            vertices,
        })
    }

    /// Opacity is quantized to the shared eight-bit annotation wire encoding.
    pub fn with_opacity(mut self, opacity: f32) -> Option<Self> {
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return None;
        }
        self.transparency = ((1.0 - opacity) * 255.0).round() as u8;
        Some(self)
    }
    pub fn opacity(self) -> f32 {
        f32::from(255 - self.transparency) / 255.0
    }
    pub const fn annotation_id(self) -> u32 {
        self.annotation_id
    }

    pub const fn kind(self) -> ProjectedPrimitiveKind {
        self.kind
    }

    pub const fn color_srgb(self) -> [u8; 3] {
        self.color_srgb
    }

    pub const fn radius(self) -> f32 {
        self.radius
    }

    pub const fn vertices(self) -> [[f32; 3]; 3] {
        self.vertices
    }

    /// Fixed WGSL storage layout. Floating values are stored as IEEE-754 bit patterns, keeping
    /// per-vertex physical ray distance available for interpolation in the portable pass.
    pub const fn words(self) -> [u32; Self::WORDS] {
        [
            self.kind as u32,
            self.annotation_id,
            u32::from_be_bytes([
                self.transparency,
                self.color_srgb[0],
                self.color_srgb[1],
                self.color_srgb[2],
            ]),
            self.radius.to_bits(),
            self.vertices[0][0].to_bits(),
            self.vertices[0][1].to_bits(),
            self.vertices[0][2].to_bits(),
            self.vertices[1][0].to_bits(),
            self.vertices[1][1].to_bits(),
            self.vertices[1][2].to_bits(),
            self.vertices[2][0].to_bits(),
            self.vertices[2][1].to_bits(),
            self.vertices[2][2].to_bits(),
        ]
    }
}

/// Backend-neutral pipeline stages used by Palace's Vulkan synchronization translation.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Stage(u32);

impl Stage {
    pub const NONE: Self = Self(0);
    pub const COMPUTE_SHADER: Self = Self(1 << 0);
    pub const TRANSFER: Self = Self(1 << 1);
    pub const FRAGMENT_SHADER: Self = Self(1 << 2);
    pub const COLOR_ATTACHMENT_OUTPUT: Self = Self(1 << 3);
    pub const ALL_COMMANDS: Self = Self(1 << 4);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn bits(self) -> u32 {
        self.0
    }
}

impl BitOr for Stage {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Stage {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

/// Backend-neutral resource accesses used by Palace's Vulkan synchronization translation.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Access(u32);

impl Access {
    pub const NONE: Self = Self(0);
    pub const SHADER_READ: Self = Self(1 << 0);
    pub const SHADER_WRITE: Self = Self(1 << 1);
    pub const TRANSFER_READ: Self = Self(1 << 2);
    pub const TRANSFER_WRITE: Self = Self(1 << 3);
    pub const MEMORY_READ: Self = Self(1 << 4);
    pub const MEMORY_WRITE: Self = Self(1 << 5);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn bits(self) -> u32 {
        self.0
    }
}

impl BitOr for Access {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Access {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

/// Depth-tested compositing of ordered projected annotations over a rendered scene frame.
///
/// This is the Palace-owned replacement for the viewer's native annotation pass. Two properties
/// are deliberate and must not be "simplified" later:
///
/// * **The depth attachment is returned unchanged.** It stays the volume's first-opacity surface,
///   which is exactly what annotation picking and any later pass must test against. An annotation
///   that wrote depth would occlude itself.
/// * **Colour is composited in the attachment's own encoding.** A scene transfer LUT carries
///   encoded sRGB bytes, so the frame's RGBA is in that same space and a primitive's
///   `color_srgb` is written directly. The native viewer linearizes because it targets a linear
///   RGBA16Float surface presented through sRGB; copying that conversion here would double-apply
///   it.
#[derive(Clone, Debug)]
pub struct PortableAnnotationCompositeInput {
    frame: PortableFrameAttachments,
    primitives: Vec<ProjectedAnnotationPrimitive>,
}

/// Static-buffer form of an admitted annotation-composite pass: one packed RGBA word per pixel,
/// one first-opacity distance per pixel, then thirteen words per primitive in declaration order.
#[derive(Clone, Debug, PartialEq)]
pub struct PortableAnnotationCompositeGpuInput {
    pub rgba: Vec<u32>,
    pub first_opacity_distance: Vec<u32>,
    pub primitives: Vec<u32>,
}

/// One primitive's coverage decision at one pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
struct AnnotationCoverage {
    distance: f32,
    opacity: f32,
    color_srgb: [u8; 3],
}

impl PortableAnnotationCompositeInput {
    /// Matches the viewer's projected-annotation packet capacity, so a packet that the host was
    /// willing to build is also representable here.
    pub const MAX_PRIMITIVES: usize = 4_096;

    pub fn new(
        frame: PortableFrameAttachments,
        primitives: Vec<ProjectedAnnotationPrimitive>,
    ) -> Option<Self> {
        (primitives.len() <= Self::MAX_PRIMITIVES).then_some(Self { frame, primitives })
    }

    /// Rasterize a sparse overlay larger than the static GPU packet. Admission stays bounded
    /// by primitive count and clipped pixel work; GPU packet limits remain unchanged. A single
    /// winner buffer preserves nearest-depth and declaration-order ties across the whole set.
    pub fn composite_sparse_cpu(
        frame: PortableFrameAttachments,
        primitives: Vec<ProjectedAnnotationPrimitive>,
        max_raster_work: usize,
    ) -> Option<PortableFrameAttachments> {
        const MAX_CPU_PRIMITIVES: usize = 262_144;
        if primitives.len() > MAX_CPU_PRIMITIVES {
            return None;
        }
        let input = Self { frame, primitives };
        if input.estimated_raster_work() > max_raster_work {
            return None;
        }
        input.composite_cpu()
    }

    pub const fn frame(&self) -> &PortableFrameAttachments {
        &self.frame
    }

    pub fn primitives(&self) -> &[ProjectedAnnotationPrimitive] {
        &self.primitives
    }

    /// Conservative number of pixel/primitive coverage tests for bounded CPU rasterization.
    /// This counts clipped primitive bounding boxes, not frame pixels times every primitive, so a
    /// caller can keep sparse overlays on the CPU without risking a pathological full-screen
    /// triangle packet.
    pub fn estimated_raster_work(&self) -> usize {
        self.primitives
            .iter()
            .filter_map(|primitive| {
                Self::coverage_bounds(*primitive, self.frame.width, self.frame.height)
            })
            .fold(0_usize, |total, [x0, y0, x1, y1]| {
                total.saturating_add((x1 - x0).saturating_mul(y1 - y0))
            })
    }

    /// CPU oracle for the pass.
    ///
    /// For each pixel, a primitive contributes when it covers the integer pixel coordinate and
    /// its interpolated physical ray distance is at or in front of the frame's first-opacity
    /// distance. Among contributors the **nearest** distance wins, with declaration order
    /// breaking an exact tie; the winner alpha-blends over the volume. Nearest-wins
    /// is what a depth-buffered rasterizer of opaque primitives produces, and it is the point of
    /// owning this pass — the viewer's older pass let the last primitive in the packet win
    /// regardless of depth.
    pub fn composite_cpu(&self) -> Option<PortableFrameAttachments> {
        let width = usize::try_from(self.frame.width).ok()?;
        let height = usize::try_from(self.frame.height).ok()?;
        let mut winners = vec![None::<AnnotationCoverage>; width.checked_mul(height)?];
        // Rasterize only each primitive's clipped screen-space bounds. Strictly-nearer replacement
        // preserves declaration order for exact depth ties, matching the shader and old oracle.
        for primitive in &self.primitives {
            let Some([x0, y0, x1, y1]) =
                Self::coverage_bounds(*primitive, self.frame.width, self.frame.height)
            else {
                continue;
            };
            for y in y0..y1 {
                for x in x0..x1 {
                    let pixel = y.checked_mul(width)?.checked_add(x)?;
                    let Some(coverage) = Self::coverage(*primitive, [x as f32, y as f32]) else {
                        continue;
                    };
                    if coverage.distance > *self.frame.first_opacity_distance.get(pixel)? {
                        continue;
                    }
                    if winners[pixel].is_none_or(|best| coverage.distance < best.distance) {
                        winners[pixel] = Some(coverage);
                    }
                }
            }
        }
        let mut rgba = self.frame.rgba.clone();
        for (pixel, winner) in winners.into_iter().enumerate() {
            if let Some(winner) = winner {
                let bytes = rgba.get_mut(pixel * 4..pixel * 4 + 4)?;
                let alpha = winner.opacity;
                // Attachments use straight sRGB RGBA. Preserve volume depth and blend
                // the nearest visible annotation over the existing volume color.
                let dst_alpha = f32::from(bytes[3]) / 255.0;
                let out_alpha = alpha + dst_alpha * (1.0 - alpha);
                for i in 0..3 {
                    bytes[i] = ((f32::from(winner.color_srgb[i]) * alpha
                        + f32::from(bytes[i]) * dst_alpha * (1.0 - alpha))
                        / out_alpha)
                        .round() as u8;
                }
                bytes[3] = (out_alpha * 255.0).round() as u8;
            }
        }
        PortableFrameAttachments::new(
            self.frame.width,
            self.frame.height,
            rgba,
            self.frame.first_opacity_distance.clone(),
        )
    }

    /// Coverage and interpolated ray distance for one primitive at one pixel. These rules are the
    /// meaning of the thirteen-word record itself, not a rendering policy, so they are shared
    /// verbatim with the portable shader.
    fn coverage(
        primitive: ProjectedAnnotationPrimitive,
        pixel: [f32; 2],
    ) -> Option<AnnotationCoverage> {
        let opacity = primitive.opacity();
        if opacity <= 0.0 {
            return None;
        }
        let color_srgb = primitive.color_srgb();
        let radius = primitive.radius();
        let [a, b, c] = primitive.vertices();
        let hit = |distance: f32| {
            Some(AnnotationCoverage {
                distance,
                opacity,
                color_srgb,
            })
        };
        let round = |from: [f32; 3]| {
            let dx = pixel[0] - from[0];
            let dy = pixel[1] - from[1];
            (dx * dx + dy * dy).sqrt() <= radius
        };
        match primitive.kind() {
            ProjectedPrimitiveKind::Point => round(a).then(|| hit(a[2]))?,
            ProjectedPrimitiveKind::Segment => {
                let along = [b[0] - a[0], b[1] - a[1]];
                let length_squared = along[0] * along[0] + along[1] * along[1];
                if length_squared == 0.0 {
                    return round(a).then(|| hit(a[2]))?;
                }
                let projected =
                    ((pixel[0] - a[0]) * along[0] + (pixel[1] - a[1]) * along[1]) / length_squared;
                let t = projected.clamp(0.0, 1.0);
                let closest = [a[0] + t * along[0], a[1] + t * along[1], 0.0];
                round(closest).then(|| hit(a[2] + t * (b[2] - a[2])))?
            }
            ProjectedPrimitiveKind::Triangle => {
                let cross = |from: [f32; 3], to: [f32; 3], at: [f32; 2]| {
                    (at[0] - from[0]) * (to[1] - from[1]) - (at[1] - from[1]) * (to[0] - from[0])
                };
                let ab = cross(a, b, pixel);
                let bc = cross(b, c, pixel);
                let ca = cross(c, a, pixel);
                let covered =
                    (ab >= 0.0 && bc >= 0.0 && ca >= 0.0) || (ab <= 0.0 && bc <= 0.0 && ca <= 0.0);
                let denominator = cross(a, b, [c[0], c[1]]);
                if !covered || denominator.abs() <= 1e-6 {
                    return None;
                }
                let b_weight = cross(a, c, pixel) / -denominator;
                let c_weight = ab / denominator;
                hit(a[2] + b_weight * (b[2] - a[2]) + c_weight * (c[2] - a[2]))
            }
        }
    }

    pub fn coverage_bounds(
        primitive: ProjectedAnnotationPrimitive,
        width: u32,
        height: u32,
    ) -> Option<[usize; 4]> {
        let [a, b, c] = primitive.vertices();
        let vertices = [a, b, c];
        let vertex_count = match primitive.kind() {
            ProjectedPrimitiveKind::Point => 1,
            ProjectedPrimitiveKind::Segment => 2,
            ProjectedPrimitiveKind::Triangle => 3,
        };
        let vertices = &vertices[..vertex_count];
        let padding = match primitive.kind() {
            ProjectedPrimitiveKind::Point | ProjectedPrimitiveKind::Segment => primitive.radius(),
            ProjectedPrimitiveKind::Triangle => 0.0,
        };
        let minimum_x = vertices
            .iter()
            .map(|vertex| vertex[0])
            .fold(f32::INFINITY, f32::min)
            - padding;
        let minimum_y = vertices
            .iter()
            .map(|vertex| vertex[1])
            .fold(f32::INFINITY, f32::min)
            - padding;
        let maximum_x = vertices
            .iter()
            .map(|vertex| vertex[0])
            .fold(f32::NEG_INFINITY, f32::max)
            + padding;
        let maximum_y = vertices
            .iter()
            .map(|vertex| vertex[1])
            .fold(f32::NEG_INFINITY, f32::max)
            + padding;
        if !minimum_x.is_finite()
            || !minimum_y.is_finite()
            || !maximum_x.is_finite()
            || !maximum_y.is_finite()
        {
            return None;
        }
        let x0 = minimum_x.floor().clamp(0.0, width as f32) as usize;
        let y0 = minimum_y.floor().clamp(0.0, height as f32) as usize;
        let x1 = (maximum_x.ceil() + 1.0).clamp(0.0, width as f32) as usize;
        let y1 = (maximum_y.ceil() + 1.0).clamp(0.0, height as f32) as usize;
        (x0 < x1 && y0 < y1).then_some([x0, y0, x1, y1])
    }

    /// Serialize the admitted pass for a fixed-binding backend.
    pub fn to_gpu_input(&self) -> Option<PortableAnnotationCompositeGpuInput> {
        let rgba = self
            .frame
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| u32::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        (rgba.len() == self.frame.first_opacity_distance.len()).then(|| {
            PortableAnnotationCompositeGpuInput {
                rgba,
                first_opacity_distance: self
                    .frame
                    .first_opacity_distance
                    .iter()
                    .map(|distance| distance.to_bits())
                    .collect(),
                primitives: self
                    .primitives
                    .iter()
                    .flat_map(|primitive| primitive.words())
                    .collect(),
            }
        })
    }
}

/// Rasterize the nearest triangle at every pixel into events suitable for insertion into the
/// volume ray march. Points and segments remain ordinary screen overlays.
pub fn projected_triangle_surface_events(
    width: u32,
    height: u32,
    primitives: &[ProjectedAnnotationPrimitive],
) -> Option<Vec<Option<PortableSurfaceEvent>>> {
    let pixels = usize::try_from(width).ok()?.checked_mul(height as usize)?;
    let mut events: Vec<Option<PortableSurfaceEvent>> = vec![None; pixels];
    if width == 0 || height == 0 || primitives.is_empty() {
        return Some(events);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let workers = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(height as usize);
        let rows_per_worker = (height as usize).div_ceil(workers);
        std::thread::scope(|scope| {
            for (worker, rows) in events
                .chunks_mut(rows_per_worker * width as usize)
                .enumerate()
            {
                let row_start = worker * rows_per_worker;
                scope.spawn(move || {
                    raster_triangle_surface_rows(rows, row_start, width as usize, primitives)
                });
            }
        });
        return Some(events);
    }
    #[cfg(target_arch = "wasm32")]
    {
        raster_triangle_surface_rows(&mut events, 0, width as usize, primitives);
        Some(events)
    }
}

fn raster_triangle_surface_rows(
    events: &mut [Option<PortableSurfaceEvent>],
    row_start: usize,
    width: usize,
    primitives: &[ProjectedAnnotationPrimitive],
) {
    let row_end = row_start + events.len() / width;
    for primitive in primitives
        .iter()
        .copied()
        .filter(|primitive| primitive.kind() == ProjectedPrimitiveKind::Triangle)
    {
        let vertices = primitive.vertices();
        let x0 = vertices
            .iter()
            .map(|vertex| vertex[0])
            .fold(f32::INFINITY, f32::min)
            .floor()
            .max(0.0) as usize;
        let y0 = (vertices
            .iter()
            .map(|vertex| vertex[1])
            .fold(f32::INFINITY, f32::min)
            .floor()
            .max(0.0) as usize)
            .max(row_start);
        let x1 = (vertices
            .iter()
            .map(|vertex| vertex[0])
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil() as i64
            + 1)
        .clamp(0, width as i64) as usize;
        let y1 = (vertices
            .iter()
            .map(|vertex| vertex[1])
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil() as i64
            + 1)
        .clamp(row_start as i64, row_end as i64) as usize;
        for y in y0.min(y1)..y1 {
            for x in x0.min(x1)..x1 {
                let at = (y - row_start) * width + x;
                let Some(coverage) =
                    PortableAnnotationCompositeInput::coverage(primitive, [x as f32, y as f32])
                else {
                    continue;
                };
                if coverage.opacity <= 0.0
                    || events[at].is_some_and(|event| event.distance <= coverage.distance)
                {
                    continue;
                }
                events[at] = Some(PortableSurfaceEvent {
                    distance: coverage.distance,
                    color_srgb: coverage.color_srgb,
                    opacity: coverage.opacity,
                });
            }
        }
    }
}

/// One LOD level's chunk grid: enough to turn a portable feedback key back into the chunk's
/// position and extent without consulting a Vulkan tensor operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortableChunkGrid {
    dimensions_xyz: [u32; 3],
    chunk_shape_xyz: [u32; 3],
}

impl PortableChunkGrid {
    pub fn new(dimensions_xyz: [u32; 3], chunk_shape_xyz: [u32; 3]) -> Option<Self> {
        (dimensions_xyz.iter().all(|extent| *extent != 0)
            && chunk_shape_xyz.iter().all(|extent| *extent != 0))
        .then_some(Self {
            dimensions_xyz,
            chunk_shape_xyz,
        })
    }

    pub const fn dimensions_xyz(&self) -> [u32; 3] {
        self.dimensions_xyz
    }

    pub const fn chunk_shape_xyz(&self) -> [u32; 3] {
        self.chunk_shape_xyz
    }

    /// Chunk count per axis, X fastest, matching Palace's chunk numbering.
    pub fn counts_xyz(&self) -> [u32; 3] {
        std::array::from_fn(|axis| self.dimensions_xyz[axis].div_ceil(self.chunk_shape_xyz[axis]))
    }

    pub fn chunk_count(&self) -> Option<u32> {
        self.counts_xyz()
            .into_iter()
            .try_fold(1_u32, |total, count| total.checked_mul(count))
    }

    /// Chunk grid coordinate of one linear chunk index, X fastest.
    pub fn coordinate_of(&self, chunk_index: u32) -> Option<[u32; 3]> {
        let [x_count, y_count, _] = self.counts_xyz();
        (chunk_index < self.chunk_count()?).then(|| {
            let x = chunk_index % x_count;
            let y = (chunk_index / x_count) % y_count;
            let z = chunk_index / (x_count * y_count);
            [x, y, z]
        })
    }

    /// Voxel origin of one chunk within this level.
    pub fn chunk_origin_xyz(&self, chunk_index: u32) -> Option<[u32; 3]> {
        let coordinate = self.coordinate_of(chunk_index)?;
        Some(std::array::from_fn(|axis| {
            coordinate[axis] * self.chunk_shape_xyz[axis]
        }))
    }

    /// Logical voxel extent of one chunk. An edge chunk is clipped to the level, so a planner
    /// never claims the source's allocation padding as real data.
    pub fn chunk_logical_xyz(&self, chunk_index: u32) -> Option<[u32; 3]> {
        let origin = self.chunk_origin_xyz(chunk_index)?;
        Some(std::array::from_fn(|axis| {
            self.chunk_shape_xyz[axis].min(self.dimensions_xyz[axis] - origin[axis])
        }))
    }
}

/// One demanded chunk placed in the concatenated portable scalar layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortablePlannedChunk {
    pub chunk_index: u32,
    pub origin_xyz: [u32; 3],
    pub logical_xyz: [u32; 3],
    /// Page ordinal within the plan, i.e. the static binding slot this chunk's scalars land in.
    pub page: u32,
    /// First word of this chunk inside that page.
    pub first_word: u32,
}

/// Result of translating a level's demanded chunk set into the bounded portable representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PortableChunkPlanOutcome {
    Planned(PortableChunkPlan),
    /// The demanded working set is valid but cannot be represented within the portable page
    /// bound. The caller must fall back to Vulkan deterministically; truncating the request would
    /// silently render a partial volume.
    ExceedsPortableBound {
        required_pages: usize,
    },
}

/// A bounded, deterministic page/residency plan for one level's demanded chunks.
///
/// This is the translation stage §9.3.1 item 4 names: normal Palace planning produces demand as
/// request-table keys, and this converts that demand into the ordered page layout the portable
/// shader's static bindings expect.
///
/// Chunks are ordered by ascending chunk index, never by the order they were demanded.
/// `PortableFeedbackTable::keys` iterates hash slots, so its order depends on insertion history;
/// because a page ordinal *is* a static binding slot, letting that history choose page slots
/// would make the same demanded set bind differently from frame to frame and defeat residency
/// reuse. Sorting makes the plan a pure function of the demanded set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortableChunkPlan {
    level: u32,
    grid: PortableChunkGrid,
    chunks: Vec<PortablePlannedChunk>,
    page_owners: Vec<u64>,
    page_words: Vec<u32>,
}

impl PortableChunkPlan {
    /// Words per portable page, matching the owner-tagged 4 MiB scalar page bound.
    pub const PAGE_WORDS: usize = PortableTensorPage::MAX_WORDS;

    /// Translate one level's demanded chunk keys into a bounded page plan.
    ///
    /// `owner_base` is the first global page owner to assign; owners are consecutive from there
    /// so a plan's pages never alias another admitted layer's pages. Returns `None` for demand
    /// that is not planning-valid at all — a key naming a different level, a chunk index outside
    /// the grid, or an owner range that would reach zero or overflow — because those are caller
    /// bugs rather than a working set that is merely too large.
    pub fn from_demand(
        level: u32,
        grid: PortableChunkGrid,
        demand: impl IntoIterator<Item = PortableFeedbackKey>,
        owner_base: u64,
    ) -> Option<PortableChunkPlanOutcome> {
        let mut indices = Vec::new();
        for key in demand {
            if key.level() != level {
                return None;
            }
            let chunk_index = key.chunk_index();
            grid.coordinate_of(chunk_index)?;
            if !indices.contains(&chunk_index) {
                indices.push(chunk_index);
            }
        }
        indices.sort_unstable();
        let mut chunks = Vec::with_capacity(indices.len());
        let mut page_words = Vec::new();
        let mut used = Self::PAGE_WORDS;
        for chunk_index in indices {
            let logical_xyz = grid.chunk_logical_xyz(chunk_index)?;
            let words = logical_xyz.into_iter().try_fold(1_usize, |total, extent| {
                usize::try_from(extent).ok()?.checked_mul(total)
            })?;
            if words > Self::PAGE_WORDS {
                // A single chunk larger than one page is a residency-layout expansion, not
                // something to split silently across binding slots.
                return Some(PortableChunkPlanOutcome::ExceedsPortableBound {
                    required_pages: words.div_ceil(Self::PAGE_WORDS),
                });
            }
            if used.checked_add(words)? > Self::PAGE_WORDS {
                page_words.push(0);
                used = 0;
            }
            let page = u32::try_from(page_words.len().checked_sub(1)?).ok()?;
            chunks.push(PortablePlannedChunk {
                chunk_index,
                origin_xyz: grid.chunk_origin_xyz(chunk_index)?,
                logical_xyz,
                page,
                first_word: u32::try_from(used).ok()?,
            });
            used = used.checked_add(words)?;
            *page_words.last_mut()? = u32::try_from(used).ok()?;
        }
        if page_words.len() > PortableDvrPageFrameInput::MAX_PAGES {
            return Some(PortableChunkPlanOutcome::ExceedsPortableBound {
                required_pages: page_words.len(),
            });
        }
        let page_owners = (0..page_words.len())
            .map(|ordinal| {
                let owner = owner_base.checked_add(ordinal as u64)?;
                (owner != 0).then_some(owner)
            })
            .collect::<Option<Vec<_>>>()?;
        Some(PortableChunkPlanOutcome::Planned(Self {
            level,
            grid,
            chunks,
            page_owners,
            page_words,
        }))
    }

    pub const fn level(&self) -> u32 {
        self.level
    }

    pub const fn grid(&self) -> &PortableChunkGrid {
        &self.grid
    }

    /// Demanded chunks in ascending chunk-index order with their page placement.
    pub fn chunks(&self) -> &[PortablePlannedChunk] {
        &self.chunks
    }

    /// Global page owners in binding-slot order.
    pub fn page_owners(&self) -> &[u64] {
        &self.page_owners
    }

    /// Word length of each planned page, so a caller can size its uploads before reading chunks.
    pub fn page_words(&self) -> &[u32] {
        &self.page_words
    }
}

/// Namespaces several channels inside one shared residency map.
///
/// The portable scene pass has a single page-table binding — the storage-binding budget is eight
/// and the pass already uses all of them — so every demand-resident channel in a frame resolves
/// through the same table. Two channels of the same volume hold the *same* chunk indices at the
/// same level, so without a namespace their keys would collide and one channel would read the
/// other's scalars.
///
/// The key's seven-bit level field carries both: `channel * MAX_LEVELS + level`. Four channels at
/// up to thirty-two levels is exactly the 0..=127 the field admits, which is why those bounds are
/// what they are rather than round numbers.
pub struct PortableResidencyTag;

impl PortableResidencyTag {
    /// Matches the four static scalar page bindings.
    pub const MAX_CHANNELS: u32 = 4;
    /// Chosen so `MAX_CHANNELS * MAX_LEVELS - 1` is exactly `PortableFeedbackKey::MAX_LEVEL`.
    pub const MAX_LEVELS: u32 = 32;

    pub const fn compose(channel: u32, level: u32) -> Option<u32> {
        if channel < Self::MAX_CHANNELS && level < Self::MAX_LEVELS {
            Some(channel * Self::MAX_LEVELS + level)
        } else {
            None
        }
    }

    pub const fn channel(tag: u32) -> u32 {
        tag / Self::MAX_LEVELS
    }

    pub const fn level(tag: u32) -> u32 {
        tag % Self::MAX_LEVELS
    }
}

/// Where one resident chunk lives in the portable static-page layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortablePageLocation {
    page: u32,
    word: u32,
}

impl PortablePageLocation {
    /// Words addressable within one page. The portable page bound is well inside this, but the
    /// packed field is what the shader decodes, so the limit belongs here.
    pub const WORD_BITS: u32 = 24;
    pub const MAX_WORD: u32 = (1 << Self::WORD_BITS) - 1;
    pub const MAX_PAGE: u32 = (1 << (32 - Self::WORD_BITS)) - 1;

    pub const fn new(page: u32, word: u32) -> Option<Self> {
        if page <= Self::MAX_PAGE && word <= Self::MAX_WORD {
            Some(Self { page, word })
        } else {
            None
        }
    }

    pub const fn page(self) -> u32 {
        self.page
    }

    pub const fn word(self) -> u32 {
        self.word
    }

    pub const fn packed(self) -> u32 {
        (self.page << Self::WORD_BITS) | self.word
    }

    pub const fn from_packed(packed: u32) -> Self {
        Self {
            page: packed >> Self::WORD_BITS,
            word: packed & Self::MAX_WORD,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortablePageTableInsert {
    Inserted,
    /// The key was already resident and its location was overwritten.
    Replaced,
    /// Probing gave up. The caller must treat the chunk as absent rather than assume residency.
    Dropped,
}

/// Shader-visible residency map from a portable feedback key to a static page slot and word.
///
/// This is the portable stand-in for Palace's Vulkan page table, which resolves through 64-bit
/// buffer addresses that WebGPU does not expose. It is deliberately the *same* open-addressed
/// probing rule as [`PortableFeedbackTable`], so a shader that misses a lookup here and records
/// the key there cannot disagree with the host about which slot a key belongs in.
///
/// A lookup is total: an absent key returns `None` rather than a sentinel location, so a caller
/// cannot accidentally sample page zero for a chunk that was never uploaded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PortablePageTable {
    keys: Vec<u32>,
    locations: Vec<u32>,
    /// Decoded scalar bounds for each resident chunk. They share the key-table slot so the
    /// shader can reject isosurface samples from chunks that provably cannot cross the selected
    /// value without touching the (much larger) scalar pages. An unset range is conservative:
    /// it disables the optimization rather than classifying the chunk as empty.
    range_minimum: Vec<u32>,
    range_maximum: Vec<u32>,
    max_probes: usize,
}

impl PortablePageTable {
    pub const EMPTY: u32 = u32::MAX;

    pub fn new(capacity: usize, max_probes: usize) -> Option<Self> {
        (capacity != 0 && max_probes != 0).then(|| Self {
            keys: vec![Self::EMPTY; capacity],
            locations: vec![0; capacity],
            range_minimum: vec![f32::INFINITY.to_bits(); capacity],
            range_maximum: vec![f32::NEG_INFINITY.to_bits(); capacity],
            max_probes,
        })
    }

    pub fn capacity(&self) -> usize {
        self.keys.len()
    }

    pub const fn max_probes(&self) -> usize {
        self.max_probes
    }

    pub fn clear(&mut self) {
        self.keys.fill(Self::EMPTY);
        self.locations.fill(0);
        self.range_minimum.fill(f32::INFINITY.to_bits());
        self.range_maximum.fill(f32::NEG_INFINITY.to_bits());
    }

    pub fn insert(
        &mut self,
        key: PortableFeedbackKey,
        location: PortablePageLocation,
    ) -> PortablePageTableInsert {
        let capacity = self.keys.len();
        let first = feedback_hash(key.packed()) as usize % capacity;
        for probe in 0..self.max_probes.min(capacity) {
            let slot = (first + probe) % capacity;
            if self.keys[slot] == key.packed() {
                self.locations[slot] = location.packed();
                return PortablePageTableInsert::Replaced;
            }
            if self.keys[slot] == Self::EMPTY {
                self.keys[slot] = key.packed();
                self.locations[slot] = location.packed();
                return PortablePageTableInsert::Inserted;
            }
        }
        PortablePageTableInsert::Dropped
    }

    /// CPU oracle for the shader's residency lookup.
    pub fn lookup(&self, key: PortableFeedbackKey) -> Option<PortablePageLocation> {
        let capacity = self.keys.len();
        let first = feedback_hash(key.packed()) as usize % capacity;
        for probe in 0..self.max_probes.min(capacity) {
            let slot = (first + probe) % capacity;
            if self.keys[slot] == key.packed() {
                return Some(PortablePageLocation::from_packed(self.locations[slot]));
            }
            if self.keys[slot] == Self::EMPTY {
                return None;
            }
        }
        None
    }

    /// Attach a finite decoded scalar range to an already resident chunk.
    pub fn set_scalar_range(
        &mut self,
        key: PortableFeedbackKey,
        minimum: f32,
        maximum: f32,
    ) -> Option<()> {
        if !minimum.is_finite() || !maximum.is_finite() || minimum > maximum {
            return None;
        }
        let capacity = self.keys.len();
        let first = feedback_hash(key.packed()) as usize % capacity;
        for probe in 0..self.max_probes.min(capacity) {
            let slot = (first + probe) % capacity;
            if self.keys[slot] == key.packed() {
                self.range_minimum[slot] = minimum.to_bits();
                self.range_maximum[slot] = maximum.to_bits();
                return Some(());
            }
            if self.keys[slot] == Self::EMPTY {
                return None;
            }
        }
        None
    }

    pub fn scalar_range(&self, key: PortableFeedbackKey) -> Option<[f32; 2]> {
        let capacity = self.keys.len();
        let first = feedback_hash(key.packed()) as usize % capacity;
        for probe in 0..self.max_probes.min(capacity) {
            let slot = (first + probe) % capacity;
            if self.keys[slot] == key.packed() {
                let range = [
                    f32::from_bits(self.range_minimum[slot]),
                    f32::from_bits(self.range_maximum[slot]),
                ];
                return (range[0].is_finite() && range[1].is_finite()).then_some(range);
            }
            if self.keys[slot] == Self::EMPTY {
                return None;
            }
        }
        None
    }

    /// Build the residency map for an already-planned working set.
    ///
    /// Returns `None` when any chunk cannot be inserted, because a silently dropped entry would
    /// make the renderer re-request a chunk that is in fact resident, forever.
    pub fn from_plan(plan: &PortableChunkPlan, capacity: usize, max_probes: usize) -> Option<Self> {
        let mut table = Self::new(capacity, max_probes)?;
        table.insert_plan(plan)?;
        Some(table)
    }

    /// Add one plan's chunks to this map.
    ///
    /// Several demand-resident channels share a single page table, because the portable scene pass
    /// has one page-table binding. They stay separate because each plan's level is a
    /// [`PortableResidencyTag`], so two channels holding the same chunk index at the same pyramid
    /// level still occupy different keys. Page ordinals stay plan-relative, so each channel
    /// resolves against its own first static page.
    ///
    /// Returns `None` if any chunk cannot be inserted, or if a key is already present — a repeated
    /// key across two plans means their tags collided, which would silently make one channel read
    /// the other's scalars.
    pub fn insert_plan(&mut self, plan: &PortableChunkPlan) -> Option<()> {
        for chunk in plan.chunks() {
            let key = PortableFeedbackKey::new(chunk.chunk_index, plan.level())?;
            let location = PortablePageLocation::new(chunk.page, chunk.first_word)?;
            match self.insert(key, location) {
                PortablePageTableInsert::Inserted => {}
                PortablePageTableInsert::Replaced | PortablePageTableInsert::Dropped => {
                    return None;
                }
            }
        }
        Some(())
    }

    /// Fixed storage-buffer layout: every key, packed location, decoded minimum and decoded
    /// maximum. Capacity and probe count travel in the caller's uniform, not in the buffer, so
    /// the shader never derives a bound from data it is about to index with.
    pub fn words(&self) -> Vec<u32> {
        self.keys
            .iter()
            .copied()
            .chain(self.locations.iter().copied())
            .chain(self.range_minimum.iter().copied())
            .chain(self.range_maximum.iter().copied())
            .collect()
    }
}

/// The outcome of resolving one voxel of a demand-resident channel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortableChunkedSample {
    /// The chunk is resident; the scalar is this word of this static page slot.
    Resident { page: u32, word: u32 },
    /// The chunk is absent. The renderer must treat the sample as empty for this pass and record
    /// this key so the host can plan it in.
    Missing(PortableFeedbackKey),
}

/// Voxel addressing for one chunked channel whose residency is demand-driven.
///
/// This is the piece that lets a portable raymarcher stop depending on a statically bound page
/// range: a voxel resolves to a chunk key plus an offset, the key resolves through a
/// [`PortablePageTable`], and a miss becomes a request instead of a wrong scalar.
///
/// The intra-chunk stride is the chunk's **logical** extent, not its nominal shape. An edge chunk
/// is clipped to the level, and [`PortableChunkPlan`] sizes it by that clipped extent, so any
/// other stride would read a neighbour's scalars at every level whose dimensions are not an exact
/// multiple of the chunk shape.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PortableChunkedChannel {
    grid: PortableChunkGrid,
    level: u32,
}

impl PortableChunkedChannel {
    pub fn new(grid: PortableChunkGrid, level: u32) -> Option<Self> {
        (level <= PortableFeedbackKey::MAX_LEVEL).then_some(Self { grid, level })
    }

    pub const fn grid(&self) -> &PortableChunkGrid {
        &self.grid
    }

    pub const fn level(&self) -> u32 {
        self.level
    }

    /// Chunk key and intra-chunk word offset for one voxel of this level, or `None` outside it.
    pub fn locate(&self, voxel_xyz: [u32; 3]) -> Option<(PortableFeedbackKey, u32)> {
        let dimensions = self.grid.dimensions_xyz();
        let shape = self.grid.chunk_shape_xyz();
        if voxel_xyz
            .iter()
            .zip(dimensions)
            .any(|(voxel, extent)| *voxel >= extent)
        {
            return None;
        }
        let coordinate: [u32; 3] = std::array::from_fn(|axis| voxel_xyz[axis] / shape[axis]);
        let [x_count, y_count, _] = self.grid.counts_xyz();
        let chunk_index =
            coordinate[0]
                .checked_add(x_count.checked_mul(
                    coordinate[1].checked_add(y_count.checked_mul(coordinate[2])?)?,
                )?)?;
        let origin: [u32; 3] = std::array::from_fn(|axis| coordinate[axis] * shape[axis]);
        let logical: [u32; 3] =
            std::array::from_fn(|axis| shape[axis].min(dimensions[axis] - origin[axis]));
        let local: [u32; 3] = std::array::from_fn(|axis| voxel_xyz[axis] - origin[axis]);
        let offset = local[0].checked_add(
            logical[0].checked_mul(local[1].checked_add(logical[1].checked_mul(local[2])?)?)?,
        )?;
        Some((PortableFeedbackKey::new(chunk_index, self.level)?, offset))
    }

    /// CPU oracle for the shader's demand-resident scalar fetch.
    pub fn resolve(
        &self,
        table: &PortablePageTable,
        voxel_xyz: [u32; 3],
    ) -> Option<PortableChunkedSample> {
        let (key, offset) = self.locate(voxel_xyz)?;
        Some(match table.lookup(key) {
            Some(location) => PortableChunkedSample::Resident {
                page: location.page(),
                word: location.word().checked_add(offset)?,
            },
            None => PortableChunkedSample::Missing(key),
        })
    }
}

/// Outcome of absorbing one render pass's requests into the demand-driven residency state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PortableResidencyStep {
    /// The pass reported no misses. The frame is complete.
    Complete,
    /// New chunks were planned. The caller must upload them and re-run its pass.
    Planned,
    /// The accumulated working set no longer fits the portable page bound. The caller must fall
    /// back to Vulkan for this frame rather than rendering part of the volume.
    ExceedsPortableBound { required_pages: usize },
    /// The iteration cap was reached without converging. Palace's Vulkan viewers present a
    /// preview version in the equivalent situation rather than spinning.
    Exhausted,
    /// The pass reported a miss for a chunk that is already resident. Host and shader disagree
    /// about residency, which would otherwise spin forever, so it is surfaced instead of retried.
    Desynchronized { chunk_index: u32 },
}

/// Drives the demand-driven residency loop that normal Palace planning performs with its
/// request/use tables.
///
/// This owns planning only. Uploading a planned chunk's scalars is the caller's job, because the
/// bytes come from the caller's source; the loop's contract is which chunks must be resident and
/// where they live once they are.
///
/// Convergence rests on the request table being *lossy but monotone*: a pass may report only some
/// of its misses, but every iteration plans at least one chunk that was not planned before, so
/// the demanded set strictly grows and the loop terminates at the page bound, the iteration cap,
/// or completion.
#[derive(Clone, Debug)]
pub struct PortableResidencyLoop {
    level: u32,
    grid: PortableChunkGrid,
    owner_base: u64,
    page_capacity: usize,
    page_probes: usize,
    max_iterations: usize,
    demanded: Vec<u32>,
    plan: PortableChunkPlan,
    table: PortablePageTable,
    iterations: usize,
}

impl PortableResidencyLoop {
    pub fn new(
        level: u32,
        grid: PortableChunkGrid,
        owner_base: u64,
        page_capacity: usize,
        page_probes: usize,
        max_iterations: usize,
    ) -> Option<Self> {
        if max_iterations == 0 {
            return None;
        }
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(level, grid, [], owner_base)?
        else {
            return None;
        };
        let table = PortablePageTable::from_plan(&plan, page_capacity, page_probes)?;
        Some(Self {
            level,
            grid,
            owner_base,
            page_capacity,
            page_probes,
            max_iterations,
            demanded: Vec::new(),
            plan,
            table,
            iterations: 0,
        })
    }

    pub const fn level(&self) -> u32 {
        self.level
    }

    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// The chunks planned so far, in ascending chunk-index order.
    pub fn demanded(&self) -> &[u32] {
        &self.demanded
    }

    /// Start from an exact recently packed plan. The first feedback pass validates whether it is
    /// still the visible working set; callers must reset and retry if adding new demand would
    /// exceed the page bound, because cache history may never change renderer correctness.
    pub fn seed_plan(&mut self, plan: &PortableChunkPlan) -> Option<()> {
        if plan.level != self.level || plan.grid != self.grid {
            return None;
        }
        let expected_owners = (0..plan.page_owners.len())
            .map(|index| self.owner_base.checked_add(index as u64))
            .collect::<Option<Vec<_>>>()?;
        if plan.page_owners != expected_owners {
            return None;
        }
        self.demanded = plan.chunks.iter().map(|chunk| chunk.chunk_index).collect();
        self.plan = plan.clone();
        self.table = PortablePageTable::from_plan(plan, self.page_capacity, self.page_probes)?;
        self.iterations = 0;
        Some(())
    }

    pub fn reset(&mut self) {
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(self.level, self.grid, [], self.owner_base)
                .expect("the loop's empty plan remains valid")
        else {
            unreachable!("an empty plan cannot exceed the page bound")
        };
        self.demanded.clear();
        self.table = PortablePageTable::from_plan(&plan, self.page_capacity, self.page_probes)
            .expect("the loop's empty table remains valid");
        self.plan = plan;
        self.iterations = 0;
    }

    pub const fn plan(&self) -> &PortableChunkPlan {
        &self.plan
    }

    /// The residency map a pass should be given for its next run.
    pub const fn page_table(&self) -> &PortablePageTable {
        &self.table
    }

    /// Merge one pass's reported misses and replan.
    ///
    /// Returns `None` only for demand that is not planning-valid at all — a key naming another
    /// level or a chunk outside the grid — which is a caller bug rather than a loop state.
    pub fn absorb(
        &mut self,
        requests: impl IntoIterator<Item = PortableFeedbackKey>,
    ) -> Option<PortableResidencyStep> {
        let mut fresh = Vec::new();
        let mut any = false;
        for key in requests {
            any = true;
            if key.level() != self.level {
                return None;
            }
            let chunk_index = key.chunk_index();
            self.grid.coordinate_of(chunk_index)?;
            if !self.demanded.contains(&chunk_index) && !fresh.contains(&chunk_index) {
                fresh.push(chunk_index);
            }
        }
        if !any {
            return Some(PortableResidencyStep::Complete);
        }
        if fresh.is_empty() {
            // Every reported miss is already resident, so re-planning would change nothing and
            // the next pass would report the same misses forever.
            return Some(PortableResidencyStep::Desynchronized {
                chunk_index: self.demanded.first().copied().unwrap_or_default(),
            });
        }
        if self.iterations >= self.max_iterations {
            return Some(PortableResidencyStep::Exhausted);
        }
        let mut demanded = self.demanded.clone();
        demanded.extend(fresh);
        demanded.sort_unstable();
        let keys = demanded
            .iter()
            .map(|chunk_index| PortableFeedbackKey::new(*chunk_index, self.level))
            .collect::<Option<Vec<_>>>()?;
        match PortableChunkPlan::from_demand(self.level, self.grid, keys, self.owner_base)? {
            PortableChunkPlanOutcome::ExceedsPortableBound { required_pages } => {
                // Leave the loop's committed state untouched: the caller falls back to Vulkan for
                // this frame, and a later, smaller working set can still use what is resident.
                Some(PortableResidencyStep::ExceedsPortableBound { required_pages })
            }
            PortableChunkPlanOutcome::Planned(plan) => {
                let table =
                    PortablePageTable::from_plan(&plan, self.page_capacity, self.page_probes)?;
                self.demanded = demanded;
                self.plan = plan;
                self.table = table;
                self.iterations += 1;
                Some(PortableResidencyStep::Planned)
            }
        }
    }
}

/// Physical separation of two neighbouring pixel rays at one distance along them.
///
/// This is the ray-cast equivalent of the `out_pixel_dist_in_input_physical` term in Palace's
/// `sliceviewer::select_level`, computed from the trusted rays themselves rather than from a
/// projection matrix, so no camera convention enters `palace-core`.
pub fn portable_pixel_footprint(
    first: PortableRayInterval,
    second: PortableRayInterval,
    distance: f32,
) -> Option<f32> {
    let a = first.point_at(distance)?;
    let b = second.point_at(distance)?;
    let footprint = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    footprint.is_finite().then_some(footprint)
}

/// Choose the level a portable ray-cast frame should sample.
///
/// This deliberately **mirrors** `palace_core::operators::sliceviewer::select_level` rather than
/// introducing a second level policy: walking from the finest level, a level is acceptable while
/// its voxel extent along each supplied direction is no coarser than the pixel footprint times
/// `coarse_lod_factor`, and the *coarsest* acceptable level wins. Every supplied direction must
/// accept a level, matching the `break 'outer` over neighbour directions in the Vulkan viewer.
///
/// `levels` is ordered finest first, as Palace's `LODTensorOperator::levels` is, and holds each
/// level's physical voxel spacing.
pub fn select_portable_level(
    levels: &[[f32; 3]],
    directions: &[[f32; 3]],
    pixel_footprint: f32,
    coarse_lod_factor: f32,
) -> Option<usize> {
    if levels.is_empty()
        || directions.is_empty()
        || !pixel_footprint.is_finite()
        || pixel_footprint <= 0.0
        || !coarse_lod_factor.is_finite()
        || coarse_lod_factor <= 0.0
        || levels
            .iter()
            .flatten()
            .any(|spacing| !spacing.is_finite() || *spacing <= 0.0)
    {
        return None;
    }
    // Precompute each direction as Palace does: absolute value, then normalized.
    let normalized = directions
        .iter()
        .map(|direction| {
            let absolute = direction.map(f32::abs);
            let length = absolute
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            (length.is_finite() && length > 0.0).then(|| absolute.map(|value| value / length))
        })
        .collect::<Option<Vec<_>>>()?;
    let limit = pixel_footprint * coarse_lod_factor;
    let mut selected = 0;
    for (index, spacing) in levels.iter().enumerate() {
        let acceptable = normalized.iter().all(|direction| {
            let extent = direction
                .iter()
                .zip(spacing)
                .map(|(direction, spacing)| (direction * spacing) * (direction * spacing))
                .sum::<f32>()
                .sqrt();
            extent <= limit
        });
        if !acceptable {
            break;
        }
        selected = index;
    }
    Some(selected)
}

/// A portable request/use-table key for backends without 64-bit shader atomics.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PortableFeedbackKey(u32);

impl PortableFeedbackKey {
    pub const CHUNK_INDEX_BITS: u32 = 24;
    pub const LEVEL_BITS: u32 = 7;
    pub const MAX_CHUNK_INDEX: u32 = (1 << Self::CHUNK_INDEX_BITS) - 1;
    pub const MAX_LEVEL: u32 = (1 << Self::LEVEL_BITS) - 1;

    pub const fn new(chunk_index: u32, level: u32) -> Option<Self> {
        if chunk_index <= Self::MAX_CHUNK_INDEX && level <= Self::MAX_LEVEL {
            Some(Self((level << Self::CHUNK_INDEX_BITS) | chunk_index))
        } else {
            None
        }
    }
    pub const fn packed(self) -> u32 {
        self.0
    }
    pub const fn chunk_index(self) -> u32 {
        self.0 & Self::MAX_CHUNK_INDEX
    }
    pub const fn level(self) -> u32 {
        self.0 >> Self::CHUNK_INDEX_BITS
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PortableFeedbackInsert {
    Inserted,
    AlreadyPresent,
    Dropped,
}

/// CPU model of the bounded WGPU feedback table.
#[derive(Clone, Debug)]
pub struct PortableFeedbackTable {
    entries: Vec<u32>,
    max_probes: usize,
}

impl PortableFeedbackTable {
    pub const EMPTY: u32 = u32::MAX;
    pub fn new(capacity: usize, max_probes: usize) -> Option<Self> {
        (capacity != 0 && max_probes != 0).then(|| Self {
            entries: vec![Self::EMPTY; capacity],
            max_probes,
        })
    }
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }
    pub fn clear(&mut self) {
        self.entries.fill(Self::EMPTY);
    }
    pub fn insert(&mut self, key: PortableFeedbackKey) -> PortableFeedbackInsert {
        let capacity = self.entries.len();
        let first = feedback_hash(key.packed()) as usize % capacity;
        for probe in 0..self.max_probes.min(capacity) {
            let entry = &mut self.entries[(first + probe) % capacity];
            if *entry == key.packed() {
                return PortableFeedbackInsert::AlreadyPresent;
            }
            if *entry == Self::EMPTY {
                *entry = key.packed();
                return PortableFeedbackInsert::Inserted;
            }
        }
        PortableFeedbackInsert::Dropped
    }
    pub fn keys(&self) -> impl Iterator<Item = PortableFeedbackKey> + '_ {
        self.entries
            .iter()
            .copied()
            .filter(|&entry| entry != Self::EMPTY)
            .map(PortableFeedbackKey)
    }
}

const fn feedback_hash(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_camera_rejects_nonrepresentable_inputs() {
        let make = |width, origin, forward, right, focal| {
            PortableDvrCamera::new(
                width,
                49,
                origin,
                forward,
                right,
                [0., 1., 0.],
                focal,
                [-1., -1., 0.],
                [1., 1., 3.],
            )
        };
        let origin = [0., 0., -6.];
        let forward = [1., 0., 0.];
        let right = [0., 0., 1.];
        assert!(make(65, origin, forward, right, 0.4).is_some());
        assert!(make(0, origin, forward, right, 0.4).is_none());
        assert!(make(u32::MAX, origin, forward, right, 0.4).is_none());
        assert!(make(65, [f32::NAN, 0., 0.], forward, right, 0.4).is_none());
        assert!(make(65, [1e20, 0., 0.], forward, right, 0.4).is_none());
        assert!(make(65, origin, [2., 0., 0.], right, 0.4).is_none());
        assert!(make(65, origin, forward, forward, 0.4).is_none());
        assert!(make(65, origin, forward, right, f32::MAX).is_none());
    }

    #[test]
    fn shared_scene_rays_retain_storage_and_step_admission() {
        let ray = PortableRayInterval::new([0., 0., 0.], [0., 0., 1.], 0., 10.).unwrap();
        let rays = PortableDvrRayTable::from(vec![ray]);
        let make = |step| {
            let volume = PortableDvrVolumeLevel::new(
                [1, 1, 1],
                [0.; 3],
                [1.; 3],
                vec![PortableTensorPage::new(1, vec![0]).unwrap()],
            )
            .unwrap();
            let transfer =
                PortableTransferFunction::new(0., 1., vec![[0, 0, 0, 0], [255; 4]]).unwrap();
            PortableDvrSceneFrameInput::with_ray_table(
                1,
                1,
                vec![
                    PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::new(
                        volume, transfer,
                    )])
                    .unwrap(),
                ],
                rays.clone(),
                step,
                1.,
            )
        };
        let frame = make(1.).unwrap();
        assert_eq!(frame.rays().as_ptr(), rays.as_ptr());
        assert_eq!(frame.clone().rays().as_ptr(), rays.as_ptr());
        assert!(make(0.0001).is_none());
        assert!(make(f32::NAN).is_none());
    }

    fn affine_identity() -> [[f32; 4]; 4] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    #[test]
    fn affine_resample_identity_reproduces_the_input_and_pads_chunk_memory() {
        let identity = affine_identity();
        let layout = PortableAffineResampleLayout::new(
            vec![2, 3],
            vec![2, 3],
            identity,
            PortableResampleBorder::Pad0,
        )
        .unwrap();
        let input: Vec<u32> = (10..16).collect();
        assert_eq!(layout.resample_words(&input).unwrap(), input);
        assert!(layout.resample_words(&input[..5]).is_none());

        // Second row of the output as a chunk, in memory two wide beyond its one logical row.
        let chunk = PortableAffineResampleLayout::with_output_chunk(
            vec![2, 3],
            vec![2, 3],
            identity,
            PortableResampleBorder::Pad0,
            vec![1, 0],
            vec![1, 3],
            vec![2, 4],
        )
        .unwrap();
        assert_eq!(
            chunk.resample_words(&input).unwrap(),
            [13, 14, 15, 0, 0, 0, 0, 0]
        );
    }

    /// The one-dimensional case makes each rule visible on its own: `out * 0.5` lands on exact
    /// halves, which round *up* (a floor would give `10,10,11,11,...`), and the last output falls
    /// outside the input, where the two borders part ways.
    #[test]
    fn affine_resample_rounds_half_up_and_applies_the_stated_border() {
        let mut half = affine_identity();
        half[0][0] = 0.5;
        let input = [10, 11, 12, 13];
        let repeat = PortableAffineResampleLayout::new(
            vec![4],
            vec![8],
            half,
            PortableResampleBorder::Repeat,
        )
        .unwrap();
        assert_eq!(
            repeat.resample_words(&input).unwrap(),
            [10, 11, 11, 12, 12, 13, 13, 13]
        );
        let pad =
            PortableAffineResampleLayout::new(vec![4], vec![8], half, PortableResampleBorder::Pad0)
                .unwrap();
        assert_eq!(
            pad.resample_words(&input).unwrap(),
            [10, 11, 11, 12, 12, 13, 13, 0]
        );

        // A negative translation only differs from clamping under Pad0.
        let mut shifted = affine_identity();
        shifted[0][3] = -1.0;
        let pad = PortableAffineResampleLayout::new(
            vec![4],
            vec![4],
            shifted,
            PortableResampleBorder::Pad0,
        )
        .unwrap();
        assert_eq!(pad.resample_words(&input).unwrap(), [0, 10, 11, 12]);
        let repeat = PortableAffineResampleLayout::new(
            vec![4],
            vec![4],
            shifted,
            PortableResampleBorder::Repeat,
        )
        .unwrap();
        assert_eq!(repeat.resample_words(&input).unwrap(), [10, 10, 11, 12]);
    }

    #[test]
    fn affine_resample_refuses_projective_inert_axis_and_oversized_layouts() {
        let mut projective = affine_identity();
        projective[3][0] = 0.5;
        assert!(PortableAffineResampleLayout::new(
            vec![2],
            vec![2],
            projective,
            PortableResampleBorder::Repeat
        )
        .is_none());
        // A rank-1 layout may not couple its axis to an axis it does not have.
        let mut coupled = affine_identity();
        coupled[0][1] = 1.0;
        assert!(PortableAffineResampleLayout::new(
            vec![2],
            vec![2],
            coupled,
            PortableResampleBorder::Repeat
        )
        .is_none());
        let mut nan = affine_identity();
        nan[1][3] = f32::NAN;
        assert!(PortableAffineResampleLayout::new(
            vec![2, 2],
            vec![2, 2],
            nan,
            PortableResampleBorder::Repeat
        )
        .is_none());
        assert!(PortableAffineResampleLayout::new(
            vec![2, 2, 2, 2],
            vec![2, 2, 2, 2],
            affine_identity(),
            PortableResampleBorder::Repeat
        )
        .is_none());
        assert!(PortableAffineResampleLayout::new(
            vec![2048, 2048],
            vec![2, 2],
            affine_identity(),
            PortableResampleBorder::Repeat
        )
        .is_none());
        // The uniform carries the rule words where the kernel reads them.
        let layout = PortableAffineResampleLayout::new(
            vec![3, 5],
            vec![2, 3],
            affine_identity(),
            PortableResampleBorder::Pad0,
        )
        .unwrap();
        let words = layout.uniform_words();
        assert_eq!(&words[..7], &[2, 3, 5, 1, 2, 3, 1]);
        assert_eq!(words[16], 1);
        assert_eq!(f32::from_bits(words[17]), 1.0);
        assert_eq!(f32::from_bits(words[17 + 5]), 1.0);
        assert_eq!(words[33..], [0, 0, 0]);
        let request = PortableOperatorRequest::resample_affine_nd(3, 4, &layout).unwrap();
        assert_eq!(request.kind(), PortableOperatorKind::ResampleAffineNd);
        assert_eq!((request.input_words(), request.output_words()), (15, 6));
        assert!(PortableOperatorRequest::resample_affine_nd(3, 3, &layout).is_none());
    }

    #[test]
    fn backend_neutral_flags_preserve_combined_usage() {
        let stages = Stage::COMPUTE_SHADER | Stage::TRANSFER;
        let access = Access::SHADER_READ | Access::SHADER_WRITE;
        assert!(stages.contains(Stage::COMPUTE_SHADER));
        assert!(!stages.contains(Stage::FRAGMENT_SHADER));
        assert!(access.contains(Access::SHADER_READ));
        assert_eq!(Stage::NONE.bits(), 0);
        assert_eq!(Access::NONE.bits(), 0);
    }

    #[test]
    fn portable_feedback_table_is_deduplicating_and_explicitly_lossy() {
        let first = PortableFeedbackKey::new(1, 0).unwrap();
        let second = PortableFeedbackKey::new(2, 0).unwrap();
        let mut table = PortableFeedbackTable::new(1, 1).unwrap();
        assert_eq!(table.insert(first), PortableFeedbackInsert::Inserted);
        assert_eq!(table.insert(first), PortableFeedbackInsert::AlreadyPresent);
        assert_eq!(table.insert(second), PortableFeedbackInsert::Dropped);
        assert_eq!(table.keys().collect::<Vec<_>>(), vec![first]);
        assert!(PortableFeedbackKey::new(PortableFeedbackKey::MAX_CHUNK_INDEX + 1, 0).is_none());
    }

    #[test]
    fn portable_page_dvr_raymarches_across_static_pages() {
        let volume = PortableDvrVolumeLevel::new(
            [2, 1, 1],
            [0.0, 0.0, 0.0],
            [2.0, 1.0, 1.0],
            vec![
                PortableTensorPage::new(1, vec![0]).unwrap(),
                PortableTensorPage::new(2, vec![1]).unwrap(),
            ],
        )
        .unwrap();
        let ray = PortableRayInterval::new([-1.0, 0.5, 0.5], [1.0, 0.0, 0.0], 0.0, 3.0).unwrap();
        let input = volume.raymarch_input(1, 1, vec![ray], 1.0).unwrap();
        let transfer =
            PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [255, 0, 0, 255]]).unwrap();
        let frame = input.render_cpu(&transfer, 1.0 / 256.0).unwrap();
        assert_eq!(frame.rgba, [255, 0, 0, 255]);
        assert_eq!(frame.first_opacity_distance, [2.0]);
        assert_eq!(volume.sample_at_physical([0.5, 0.5, 0.5]), Some(0));
        assert_eq!(volume.sample_at_physical([1.5, 0.5, 0.5]), Some(1));
        assert_eq!(volume.sample_at_physical([2.0, 0.5, 0.5]), None);
        assert_eq!(volume.sample_at_physical([-0.001, 0.5, 0.5]), None);
        assert!(PortableDvrVolumeLevel::new(
            [1, 1, 1],
            [0.0; 3],
            [1.0; 3],
            (10..15)
                .map(|owner| PortableTensorPage::new(owner, vec![1]).unwrap())
                .collect(),
        )
        .is_none());
    }

    #[test]
    fn portable_scene_rigid_sampling_preserves_pages_and_rotates_gradients() {
        let page = PortableTensorPage::new(145, vec![0, 1]).unwrap();
        let volume =
            PortableDvrVolumeLevel::new([2, 1, 1], [-0.5; 3], [1.5, 0.5, 0.5], vec![page]).unwrap();
        let transfer =
            PortableTransferFunction::new(0., 1., vec![[0; 4], [255, 0, 0, 255]]).unwrap();
        let rows = [[0., 1., 0., -20.], [-1., 0., 0., 10.], [0., 0., 1., -30.]];
        let channel = PortableDvrSceneChannel::new(volume, transfer)
            .with_scene_to_source(rows)
            .unwrap();
        assert_eq!(channel.sample_at_scene([10., 21., 30.]), Some(1));
        assert_eq!(channel.sample_at_scene([10., 20., 30.]), Some(0));
        assert_eq!(channel.sample_at_scene([10., 22., 30.]), None);
        assert_eq!(channel.source_gradient_to_scene([1., 0., 0.]), [0., 1., 0.]);
        let frame = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![PortableDvrSceneLayer::new(vec![channel.clone()]).unwrap()],
            vec![PortableRayInterval::new([10., 21., 28.], [0., 0., 1.], 0., 4.).unwrap()],
            0.1,
            0.1,
        )
        .unwrap();
        assert_eq!(frame.render_cpu().unwrap().rgba, [255, 0, 0, 255]);
        let gpu = frame.to_gpu_input().unwrap();
        assert_eq!(gpu.pages, vec![vec![0, 1]]);
        assert_eq!(
            &gpu.channels[0][27..],
            &rows
                .into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
        assert!(channel
            .clone()
            .with_scene_to_source([[-1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]])
            .is_none());
        assert!(channel
            .with_scene_to_source([[2., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]])
            .is_none());
    }

    #[test]
    fn portable_scene_dvr_composites_channels_and_layers_in_physical_order() {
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
                    // This resident page proves a disjoint physical layer is transparent rather
                    // than clamped into the ray sample at x=0.5.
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
        let frame = scene.render_cpu().unwrap();
        // Red is the first channel and sits over the otherwise opaque green channel. The later
        // blue layer is behind that opaque layer, so source-over order is observable.
        assert_eq!(frame.rgba, [128, 126, 0, 255]);
        assert_eq!(frame.first_opacity_distance, [1.0 + 1.0 / 512.0]);

        let surface = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![
                PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::new(
                    level(15, [0.0, 1.0]),
                    PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [0, 255, 0, 255]])
                        .unwrap(),
                )])
                .unwrap(),
            ],
            vec![PortableRayInterval::new([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], 0.0, 2.0).unwrap()],
            1.0 / 256.0,
            1.0 / 256.0,
        )
        .unwrap()
        .with_surface_events(vec![Some(PortableSurfaceEvent {
            distance: 0.5,
            color_srgb: [0, 0, 255],
            opacity: 1.0,
        })])
        .unwrap()
        .render_cpu()
        .unwrap();
        assert_eq!(surface.rgba, [0, 0, 255, 255]);
        assert_eq!(surface.first_opacity_distance, [0.5]);

        // The four-page ceiling is global and page owners cannot alias between channels. This is
        // what lets a WGPU recorder bind four fixed buffers without silently changing which
        // scalar source an ordered channel reads.
        let duplicate_owner = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![PortableDvrSceneLayer::new(vec![
                PortableDvrSceneChannel::new(
                    level(99, [0.0, 1.0]),
                    PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [255; 4]]).unwrap(),
                ),
                PortableDvrSceneChannel::new(
                    level(99, [1.0, 2.0]),
                    PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [255; 4]]).unwrap(),
                ),
            ])
            .unwrap()],
            vec![PortableRayInterval::new([0.5, 0.5, -1.0], [0.0, 0.0, 1.0], 0.0, 2.0).unwrap()],
            1.0,
            1.0 / 256.0,
        );
        assert!(duplicate_owner.is_none());
    }

    #[test]
    fn portable_scene_isosurface_finds_and_shades_a_scalar_boundary() {
        let words = (0..27)
            .map(|linear| if linear % 3 >= 1 { 100 } else { 0 })
            .collect::<Vec<_>>();
        let volume = PortableDvrVolumeLevel::new(
            [3, 3, 3],
            [0.0; 3],
            [3.0; 3],
            vec![PortableTensorPage::new(101, words).unwrap()],
        )
        .unwrap();
        let transfer =
            PortableTransferFunction::new(0.0, 100.0, vec![[255, 40, 20, 0], [255, 40, 20, 255]])
                .unwrap();
        let channel = PortableDvrSceneChannel::new(volume, transfer)
            .with_render_mode(PortableDvrChannelMode::Isosurface, 50.0);
        let scene = PortableDvrSceneFrameInput::new(
            1,
            1,
            vec![PortableDvrSceneLayer::new(vec![channel]).unwrap()],
            vec![PortableRayInterval::new([-1.0, 1.5, 1.5], [1.0, 0.0, 0.0], 0.0, 5.0).unwrap()],
            0.25,
            1.0,
        )
        .unwrap();
        let frame = scene.render_cpu().unwrap();
        assert!(frame.first_opacity_distance[0].is_finite());
        assert_eq!(frame.rgba[3], 255);
        assert!(frame.rgba[0] > frame.rgba[1]);
    }

    #[test]
    fn orthogonal_slice_reads_the_ordered_four_page_scalar_representation() {
        let layout = PortableOrthogonalSliceLayout::new([2, 2, 1], 2, 0, [2, 2]).unwrap();
        let pages = (0..4)
            .map(|word| PortableTensorPage::new(word as u64 + 1, vec![word]).unwrap())
            .collect::<Vec<_>>();

        assert_eq!(layout.slice_page_words(&pages), Some(vec![0, 1, 2, 3]));
        assert!(layout.slice_page_words(&pages[..3]).is_none());
        assert!(layout
            .slice_page_words(&[
                PortableTensorPage::new(1, vec![0, 1]).unwrap(),
                PortableTensorPage::new(1, vec![2, 3]).unwrap(),
            ])
            .is_none());
    }

    /// A 3x1 frame whose middle pixel is opaque at distance 2.0 and whose outer pixels are
    /// transparent.  Two points cover the middle pixel: the second in declaration order is
    /// farther away, so a last-wins pass would show it.  Nearest-wins must show the first.
    #[test]
    fn portable_annotation_composite_picks_the_nearest_covering_primitive() {
        let frame = PortableFrameAttachments::new(
            3,
            1,
            vec![10, 10, 10, 255, 20, 20, 20, 255, 30, 30, 30, 255],
            vec![f32::INFINITY, 2.0, f32::INFINITY],
        )
        .unwrap();
        let near =
            ProjectedAnnotationPrimitive::point(1, [255, 0, 0], 0.5, [1.0, 0.0, 0.5]).unwrap();
        let far =
            ProjectedAnnotationPrimitive::point(2, [0, 255, 0], 0.5, [1.0, 0.0, 1.5]).unwrap();
        let composited = PortableAnnotationCompositeInput::new(frame.clone(), vec![near, far])
            .unwrap()
            .composite_cpu()
            .unwrap();
        assert_eq!(&composited.rgba[4..8], &[255, 0, 0, 255]);
        // Declaration order must not decide it, so the reversed packet agrees.
        let reversed = PortableAnnotationCompositeInput::new(frame.clone(), vec![far, near])
            .unwrap()
            .composite_cpu()
            .unwrap();
        assert_eq!(&reversed.rgba[4..8], &[255, 0, 0, 255]);
        // Uncovered pixels and the volume's first-opacity surface are untouched.
        assert_eq!(&composited.rgba[..4], &[10, 10, 10, 255]);
        assert_eq!(&composited.rgba[8..], &[30, 30, 30, 255]);
        assert_eq!(
            composited.first_opacity_distance,
            frame.first_opacity_distance
        );
    }

    #[test]
    fn portable_annotation_composite_hides_a_primitive_behind_the_first_opacity_surface() {
        let frame = PortableFrameAttachments::new(1, 1, vec![7, 7, 7, 255], vec![1.0]).unwrap();
        let behind =
            ProjectedAnnotationPrimitive::point(1, [255, 0, 0], 0.5, [0.0, 0.0, 1.25]).unwrap();
        assert_eq!(
            PortableAnnotationCompositeInput::new(frame.clone(), vec![behind])
                .unwrap()
                .composite_cpu()
                .unwrap()
                .rgba,
            vec![7, 7, 7, 255]
        );
        // Exactly at the surface still counts as visible, matching the established record rule.
        let touching =
            ProjectedAnnotationPrimitive::point(1, [255, 0, 0], 0.5, [0.0, 0.0, 1.0]).unwrap();
        assert_eq!(
            PortableAnnotationCompositeInput::new(frame, vec![touching])
                .unwrap()
                .composite_cpu()
                .unwrap()
                .rgba,
            vec![255, 0, 0, 255]
        );
    }

    /// A segment's distance is interpolated along its clamped closest point, and a triangle's is
    /// interpolated barycentrically.  Both are checked against a first-opacity limit that admits
    /// one end of the primitive and rejects the other, so a constant-distance implementation
    /// would fail.
    #[test]
    fn portable_annotation_composite_interpolates_segment_and_triangle_distance() {
        let frame = PortableFrameAttachments::new(
            4,
            1,
            vec![0; 16],
            // Admits a primitive closer than 1.0 at every pixel.
            vec![1.0; 4],
        )
        .unwrap();
        // Distance runs 0.0 at x = 0 to 2.0 at x = 3, crossing the 1.0 limit halfway.
        let segment = ProjectedAnnotationPrimitive::segment(
            1,
            [255, 255, 0],
            0.25,
            [0.0, 0.0, 0.0],
            [3.0, 0.0, 2.0],
        )
        .unwrap();
        let composited = PortableAnnotationCompositeInput::new(frame.clone(), vec![segment])
            .unwrap()
            .composite_cpu()
            .unwrap();
        assert_eq!(&composited.rgba[..4], &[255, 255, 0, 255]);
        assert_eq!(&composited.rgba[4..8], &[255, 255, 0, 255]);
        assert_eq!(
            &composited.rgba[8..12],
            &[0, 0, 0, 0],
            "x=2 is at 1.333, behind the limit"
        );
        assert_eq!(&composited.rgba[12..], &[0, 0, 0, 0]);

        let triangle = ProjectedAnnotationPrimitive::triangle(
            2,
            [0, 128, 255],
            [[0.0, -4.0, 0.0], [0.0, 4.0, 0.0], [3.0, 0.0, 2.0]],
        )
        .unwrap();
        let composited = PortableAnnotationCompositeInput::new(frame, vec![triangle])
            .unwrap()
            .composite_cpu()
            .unwrap();
        assert_eq!(&composited.rgba[..4], &[0, 128, 255, 255]);
        assert_eq!(&composited.rgba[4..8], &[0, 128, 255, 255]);
        assert_eq!(
            &composited.rgba[8..12],
            &[0, 0, 0, 0],
            "the barycentric distance at x=2 must exceed the limit"
        );
    }

    #[test]
    fn portable_annotation_composite_serializes_its_frame_and_records() {
        let frame = PortableFrameAttachments::new(
            2,
            1,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            vec![0.5, f32::INFINITY],
        )
        .unwrap();
        let primitive =
            ProjectedAnnotationPrimitive::point(3, [9, 8, 7], 1.0, [0.0, 0.0, 0.25]).unwrap();
        let gpu = PortableAnnotationCompositeInput::new(frame, vec![primitive])
            .unwrap()
            .to_gpu_input()
            .unwrap();
        assert_eq!(
            gpu.rgba,
            vec![
                u32::from_le_bytes([1, 2, 3, 4]),
                u32::from_le_bytes([5, 6, 7, 8])
            ]
        );
        assert_eq!(
            gpu.first_opacity_distance,
            vec![0.5_f32.to_bits(), f32::INFINITY.to_bits()]
        );
        assert_eq!(gpu.primitives, primitive.words().to_vec());
    }

    #[test]
    fn portable_chunk_grid_numbers_chunks_x_fastest_and_clips_edge_extents() {
        // 10x6x3 voxels in 4x4x2 chunks gives a 3x2x2 chunk grid with clipped edges.
        let grid = PortableChunkGrid::new([10, 6, 3], [4, 4, 2]).unwrap();
        assert_eq!(grid.counts_xyz(), [3, 2, 2]);
        assert_eq!(grid.chunk_count(), Some(12));
        assert_eq!(grid.coordinate_of(0), Some([0, 0, 0]));
        assert_eq!(grid.coordinate_of(1), Some([1, 0, 0]));
        assert_eq!(grid.coordinate_of(3), Some([0, 1, 0]));
        assert_eq!(grid.coordinate_of(6), Some([0, 0, 1]));
        assert_eq!(grid.coordinate_of(11), Some([2, 1, 1]));
        assert_eq!(grid.coordinate_of(12), None);
        // Interior chunk keeps the full chunk shape.
        assert_eq!(grid.chunk_logical_xyz(0), Some([4, 4, 2]));
        // X edge is clipped to 10 - 8 = 2, Y edge to 6 - 4 = 2, Z edge to 3 - 2 = 1.
        assert_eq!(grid.chunk_origin_xyz(11), Some([8, 4, 2]));
        assert_eq!(grid.chunk_logical_xyz(11), Some([2, 2, 1]));
    }

    /// A page ordinal is a static binding slot, so the plan must be a pure function of the
    /// demanded set rather than of how that demand happened to be discovered.
    #[test]
    fn portable_chunk_plan_is_deterministic_regardless_of_demand_order() {
        let grid = PortableChunkGrid::new([1024, 1024, 8], [512, 512, 4]).unwrap();
        let plan_for = |order: &[u32]| {
            let mut table = PortableFeedbackTable::new(64, 8).unwrap();
            for &chunk_index in order {
                assert_eq!(
                    table.insert(PortableFeedbackKey::new(chunk_index, 2).unwrap()),
                    PortableFeedbackInsert::Inserted
                );
            }
            table
        };
        // The hazard is real for this exact fixture: the table hands these four chunks back in
        // hash-slot order, not ascending order. Asserting that first keeps the test below from
        // silently becoming vacuous if the hash or probing ever changes.
        let table = plan_for(&[0, 1, 2, 3]);
        assert_eq!(
            table
                .keys()
                .map(PortableFeedbackKey::chunk_index)
                .collect::<Vec<_>>(),
            vec![2, 0, 3, 1],
            "this fixture only tests sorting while the table's own order is unsorted"
        );
        let forward = PortableChunkPlan::from_demand(2, grid, table.keys(), 900).unwrap();
        // Insertion order must not matter either, whether or not it changes the slot layout.
        let shuffled =
            PortableChunkPlan::from_demand(2, grid, plan_for(&[3, 1, 0, 2]).keys(), 900).unwrap();
        assert_eq!(forward, shuffled);
        // A demand iterator in descending order plans identically.
        let descending = PortableChunkPlan::from_demand(
            2,
            grid,
            (0..4)
                .rev()
                .map(|index| PortableFeedbackKey::new(index, 2).unwrap()),
            900,
        )
        .unwrap();
        assert_eq!(forward, descending);
        let PortableChunkPlanOutcome::Planned(plan) = forward else {
            panic!("four full-page chunks must fit the portable bound");
        };
        assert_eq!(plan.level(), 2);
        assert_eq!(
            plan.chunks()
                .iter()
                .map(|chunk| chunk.chunk_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        // 512*512*4 = 1_048_576 words is exactly one page, so each chunk gets its own slot.
        assert_eq!(plan.page_words(), &[1_048_576; 4]);
        assert_eq!(plan.page_owners(), &[900, 901, 902, 903]);
        assert_eq!(
            plan.chunks()
                .iter()
                .map(|chunk| (chunk.page, chunk.first_word))
                .collect::<Vec<_>>(),
            vec![(0, 0), (1, 0), (2, 0), (3, 0)]
        );
    }

    #[test]
    fn portable_chunk_plan_packs_several_chunks_per_page_in_index_order() {
        // Quarter-page chunks: 512*512*1 = 262_144 words, so four share one page.
        let grid = PortableChunkGrid::new([1024, 1024, 2], [512, 512, 1]).unwrap();
        let demand = (0..6).map(|index| PortableFeedbackKey::new(index, 0).unwrap());
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(0, grid, demand, 1).unwrap()
        else {
            panic!("six quarter-page chunks must fit two pages");
        };
        assert_eq!(plan.page_words(), &[1_048_576, 524_288]);
        assert_eq!(plan.page_owners(), &[1, 2]);
        assert_eq!(
            plan.chunks()
                .iter()
                .map(|chunk| (chunk.chunk_index, chunk.page, chunk.first_word))
                .collect::<Vec<_>>(),
            vec![
                (0, 0, 0),
                (1, 0, 262_144),
                (2, 0, 524_288),
                (3, 0, 786_432),
                (4, 1, 0),
                (5, 1, 262_144),
            ]
        );
    }

    /// Too much demand must be reported as a bound overflow so the caller can fall back to
    /// Vulkan deterministically. A truncated plan would silently render a partial volume.
    #[test]
    fn portable_chunk_plan_reports_a_bound_overflow_instead_of_truncating() {
        let grid = PortableChunkGrid::new([1024, 1024, 10], [512, 512, 4]).unwrap();
        // Eight full-page chunks against a four-page bound.
        let demand = (0..8).map(|index| PortableFeedbackKey::new(index, 0).unwrap());
        assert_eq!(
            PortableChunkPlan::from_demand(0, grid, demand, 1),
            Some(PortableChunkPlanOutcome::ExceedsPortableBound { required_pages: 8 })
        );
        // A single chunk larger than one page is also an expansion, not a silent split.
        let oversized = PortableChunkGrid::new([2048, 1024, 4], [2048, 1024, 4]).unwrap();
        assert_eq!(
            PortableChunkPlan::from_demand(
                0,
                oversized,
                [PortableFeedbackKey::new(0, 0).unwrap()],
                1
            ),
            Some(PortableChunkPlanOutcome::ExceedsPortableBound { required_pages: 8 })
        );
    }

    #[test]
    fn portable_chunk_plan_rejects_demand_that_is_not_planning_valid() {
        let grid = PortableChunkGrid::new([8, 8, 8], [4, 4, 4]).unwrap();
        // A key naming another level is a caller bug, never silently dropped demand.
        assert_eq!(
            PortableChunkPlan::from_demand(0, grid, [PortableFeedbackKey::new(0, 1).unwrap()], 1),
            None
        );
        // A chunk index outside the grid is likewise rejected rather than clamped.
        assert_eq!(
            PortableChunkPlan::from_demand(0, grid, [PortableFeedbackKey::new(8, 0).unwrap()], 1),
            None
        );
        // Owner zero is reserved as "unowned" by PortableTensorPage.
        assert_eq!(
            PortableChunkPlan::from_demand(0, grid, [PortableFeedbackKey::new(0, 0).unwrap()], 0),
            None
        );
        // Empty demand is a valid, empty plan rather than an error.
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(0, grid, [], 5).unwrap()
        else {
            panic!("empty demand plans trivially");
        };
        assert!(plan.chunks().is_empty() && plan.page_owners().is_empty());
    }

    #[test]
    fn portable_page_location_round_trips_its_packed_form() {
        let location = PortablePageLocation::new(3, 1_048_575).unwrap();
        assert_eq!(location.page(), 3);
        assert_eq!(location.word(), 1_048_575);
        assert_eq!(
            PortablePageLocation::from_packed(location.packed()),
            location
        );
        // A word offset must not silently borrow bits from the page field.
        assert_eq!(
            PortablePageLocation::new(0, PortablePageLocation::MAX_WORD + 1),
            None
        );
        assert_eq!(
            PortablePageLocation::new(PortablePageLocation::MAX_PAGE + 1, 0),
            None
        );
    }

    /// An absent key must be distinguishable from a resident chunk at page zero, word zero.
    #[test]
    fn portable_page_table_lookup_is_total_and_never_aliases_page_zero() {
        let mut table = PortablePageTable::new(16, 4).unwrap();
        let resident = PortableFeedbackKey::new(7, 1).unwrap();
        assert_eq!(
            table.insert(resident, PortablePageLocation::new(0, 0).unwrap()),
            PortablePageTableInsert::Inserted
        );
        assert_eq!(
            table.lookup(resident),
            Some(PortablePageLocation::new(0, 0).unwrap())
        );
        assert_eq!(table.lookup(PortableFeedbackKey::new(8, 1).unwrap()), None);
        // Same chunk index at another level is a different key.
        assert_eq!(table.lookup(PortableFeedbackKey::new(7, 2).unwrap()), None);
        // Re-inserting overwrites in place rather than consuming a second slot.
        assert_eq!(
            table.insert(resident, PortablePageLocation::new(2, 99).unwrap()),
            PortablePageTableInsert::Replaced
        );
        assert_eq!(
            table.lookup(resident),
            Some(PortablePageLocation::new(2, 99).unwrap())
        );
        table.clear();
        assert_eq!(table.lookup(resident), None);
    }

    /// The page table and the request table must agree on which slot a key belongs in, otherwise
    /// a shader that misses one and records into the other desynchronizes from the host.
    #[test]
    fn portable_page_table_shares_the_request_table_probing_rule() {
        let capacity = 16;
        let mut requests = PortableFeedbackTable::new(capacity, 4).unwrap();
        let mut pages = PortablePageTable::new(capacity, 4).unwrap();
        let keys = (0..6)
            .map(|index| PortableFeedbackKey::new(index, 3).unwrap())
            .collect::<Vec<_>>();
        for key in &keys {
            requests.insert(*key);
            pages.insert(
                *key,
                PortablePageLocation::new(0, key.chunk_index()).unwrap(),
            );
        }
        // Identical occupancy pattern across both tables.
        let request_slots = requests
            .keys()
            .map(PortableFeedbackKey::packed)
            .collect::<Vec<_>>();
        let page_slots = pages
            .words()
            .into_iter()
            .take(capacity)
            .filter(|entry| *entry != PortablePageTable::EMPTY)
            .collect::<Vec<_>>();
        assert_eq!(request_slots, page_slots);
    }

    #[test]
    fn portable_page_table_is_built_from_a_bounded_chunk_plan() {
        let grid = PortableChunkGrid::new([1024, 1024, 2], [512, 512, 1]).unwrap();
        let demand = (0..6).map(|index| PortableFeedbackKey::new(index, 0).unwrap());
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(0, grid, demand, 1).unwrap()
        else {
            panic!("six quarter-page chunks must fit two pages");
        };
        let table = PortablePageTable::from_plan(&plan, 32, 8).unwrap();
        for chunk in plan.chunks() {
            assert_eq!(
                table.lookup(PortableFeedbackKey::new(chunk.chunk_index, 0).unwrap()),
                Some(PortablePageLocation::new(chunk.page, chunk.first_word).unwrap()),
                "chunk {} lost its planned residency",
                chunk.chunk_index
            );
        }
        assert_eq!(table.lookup(PortableFeedbackKey::new(6, 0).unwrap()), None);
        assert_eq!(table.words().len(), 128);
        // A capacity that cannot hold the plan must fail loudly: a dropped entry would make the
        // renderer re-request a chunk that is in fact resident, forever.
        assert_eq!(PortablePageTable::from_plan(&plan, 4, 2), None);
    }

    /// The intra-chunk stride must be the chunk's clipped extent, not its nominal shape. This
    /// level is 6 wide in 4-wide chunks, so the edge chunk is 2 wide; a nominal stride would
    /// address a neighbour's scalars.
    #[test]
    fn portable_chunked_channel_strides_edge_chunks_by_their_clipped_extent() {
        let grid = PortableChunkGrid::new([6, 5, 1], [4, 4, 1]).unwrap();
        let channel = PortableChunkedChannel::new(grid, 0).unwrap();
        assert_eq!(grid.counts_xyz(), [2, 2, 1]);
        // Interior chunk 0 is 4x4x1: voxel (1, 2, 0) is 1 + 4 * 2 = 9.
        assert_eq!(
            channel.locate([1, 2, 0]),
            Some((PortableFeedbackKey::new(0, 0).unwrap(), 9))
        );
        // Chunk 1 spans x in 4..6, so its stride is 2. Voxel (5, 3, 0) is local (1, 3) and
        // therefore 1 + 2 * 3 = 7, not 1 + 4 * 3 = 13.
        assert_eq!(
            channel.locate([5, 3, 0]),
            Some((PortableFeedbackKey::new(1, 0).unwrap(), 7))
        );
        // Chunk 2 spans y in 4..5, so its extent is 4x1x1 and the last voxel is offset 3.
        assert_eq!(
            channel.locate([3, 4, 0]),
            Some((PortableFeedbackKey::new(2, 0).unwrap(), 3))
        );
        // Every voxel of the level must map to a distinct (chunk, offset) pair.
        let mut seen = Vec::new();
        for y in 0..5 {
            for x in 0..6 {
                let located = channel.locate([x, y, 0]).unwrap();
                assert!(
                    !seen.contains(&located),
                    "voxel ({x}, {y}) aliased {located:?}"
                );
                seen.push(located);
            }
        }
        assert_eq!(seen.len(), 30);
        // Outside the level is not a chunk at all.
        assert_eq!(channel.locate([6, 0, 0]), None);
        assert_eq!(channel.locate([0, 5, 0]), None);
    }

    #[test]
    fn portable_chunked_channel_resolves_residency_or_reports_the_missing_key() {
        let grid = PortableChunkGrid::new([1024, 1024, 2], [512, 512, 1]).unwrap();
        let channel = PortableChunkedChannel::new(grid, 4).unwrap();
        // Plan only the first three chunks, so the rest must report as missing.
        let demand = (0..3).map(|index| PortableFeedbackKey::new(index, 4).unwrap());
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(4, grid, demand, 1).unwrap()
        else {
            panic!("three quarter-page chunks must fit one page");
        };
        let table = PortablePageTable::from_plan(&plan, 32, 8).unwrap();
        // Chunk 1 starts one quarter-page in; voxel (512, 0, 0) is its first scalar.
        assert_eq!(
            channel.resolve(&table, [512, 0, 0]),
            Some(PortableChunkedSample::Resident {
                page: 0,
                word: 262_144
            })
        );
        // Its voxel (513, 1, 0) is offset 1 + 512 = 513 inside that chunk.
        assert_eq!(
            channel.resolve(&table, [513, 1, 0]),
            Some(PortableChunkedSample::Resident {
                page: 0,
                word: 262_144 + 513
            })
        );
        // Chunk 3 was never planned: a miss must name the key to request, not a scalar.
        assert_eq!(
            channel.resolve(&table, [512, 512, 0]),
            Some(PortableChunkedSample::Missing(
                PortableFeedbackKey::new(3, 4).unwrap()
            ))
        );
        assert_eq!(channel.resolve(&table, [1024, 0, 0]), None);
    }

    /// Every resident voxel must resolve to a word inside its own chunk's allotment, and the
    /// whole plan's voxels must cover each page exactly once.
    #[test]
    fn portable_chunked_channel_resolution_stays_inside_each_planned_chunk() {
        let grid = PortableChunkGrid::new([6, 5, 1], [4, 4, 1]).unwrap();
        let channel = PortableChunkedChannel::new(grid, 0).unwrap();
        let demand = (0..4).map(|index| PortableFeedbackKey::new(index, 0).unwrap());
        let PortableChunkPlanOutcome::Planned(plan) =
            PortableChunkPlan::from_demand(0, grid, demand, 7).unwrap()
        else {
            panic!("a tiny level must plan within one page");
        };
        let table = PortablePageTable::from_plan(&plan, 16, 8).unwrap();
        assert_eq!(plan.page_owners(), &[7]);
        let mut words = Vec::new();
        for y in 0..5 {
            for x in 0..6 {
                let Some(PortableChunkedSample::Resident { page, word }) =
                    channel.resolve(&table, [x, y, 0])
                else {
                    panic!("voxel ({x}, {y}) must be resident");
                };
                assert_eq!(page, 0);
                words.push(word);
            }
        }
        words.sort_unstable();
        // 6*5 = 30 voxels occupying words 0..30 of the single page, each exactly once.
        assert_eq!(words, (0..30).collect::<Vec<_>>());
        assert_eq!(plan.page_words(), &[30]);
    }

    /// A lossy pass that reports at most two misses per run must still converge, because every
    /// iteration plans at least one chunk that was not planned before.
    #[test]
    fn portable_residency_loop_converges_under_a_lossy_request_pass() {
        let grid = PortableChunkGrid::new([24, 16, 1], [8, 8, 1]).unwrap();
        let mut residency = PortableResidencyLoop::new(2, grid, 500, 64, 8, 32).unwrap();
        let needed = (0..6).collect::<Vec<u32>>();
        let mut passes = 0;
        loop {
            passes += 1;
            assert!(passes < 20, "the loop failed to converge");
            // Simulated render pass: report the first two chunks that are not yet resident.
            let misses = needed
                .iter()
                .filter(|chunk_index| {
                    residency
                        .page_table()
                        .lookup(PortableFeedbackKey::new(**chunk_index, 2).unwrap())
                        .is_none()
                })
                .take(2)
                .map(|chunk_index| PortableFeedbackKey::new(*chunk_index, 2).unwrap())
                .collect::<Vec<_>>();
            match residency.absorb(misses).unwrap() {
                PortableResidencyStep::Complete => break,
                PortableResidencyStep::Planned => {}
                other => panic!("unexpected residency step {other:?}"),
            }
        }
        assert_eq!(residency.demanded(), &needed);
        assert_eq!(
            residency.iterations(),
            3,
            "two misses per pass over six chunks"
        );
        for chunk_index in needed {
            assert!(residency
                .page_table()
                .lookup(PortableFeedbackKey::new(chunk_index, 2).unwrap())
                .is_some());
        }
    }

    #[test]
    fn portable_residency_loop_reports_a_bound_overflow_without_losing_its_committed_state() {
        let grid = PortableChunkGrid::new([1024, 1024, 10], [512, 512, 4]).unwrap();
        let mut residency = PortableResidencyLoop::new(0, grid, 1, 64, 8, 32).unwrap();
        // Four full-page chunks fit exactly.
        assert_eq!(
            residency
                .absorb((0..4).map(|index| PortableFeedbackKey::new(index, 0).unwrap()))
                .unwrap(),
            PortableResidencyStep::Planned
        );
        assert_eq!(residency.demanded(), &[0, 1, 2, 3]);
        // A fifth does not, and the committed state must survive so a later, smaller working set
        // can still use what is resident.
        assert_eq!(
            residency
                .absorb([PortableFeedbackKey::new(4, 0).unwrap()])
                .unwrap(),
            PortableResidencyStep::ExceedsPortableBound { required_pages: 5 }
        );
        assert_eq!(residency.demanded(), &[0, 1, 2, 3]);
        assert!(residency
            .page_table()
            .lookup(PortableFeedbackKey::new(0, 0).unwrap())
            .is_some());
    }

    #[test]
    fn portable_residency_loop_stops_at_its_iteration_cap_instead_of_spinning() {
        let grid = PortableChunkGrid::new([24, 8, 1], [8, 8, 1]).unwrap();
        let mut residency = PortableResidencyLoop::new(0, grid, 1, 64, 8, 2).unwrap();
        assert_eq!(
            residency
                .absorb([PortableFeedbackKey::new(0, 0).unwrap()])
                .unwrap(),
            PortableResidencyStep::Planned
        );
        assert_eq!(
            residency
                .absorb([PortableFeedbackKey::new(1, 0).unwrap()])
                .unwrap(),
            PortableResidencyStep::Planned
        );
        // The cap is reached, so a third distinct chunk is refused rather than planned.
        assert_eq!(
            residency
                .absorb([PortableFeedbackKey::new(2, 0).unwrap()])
                .unwrap(),
            PortableResidencyStep::Exhausted
        );
        assert_eq!(residency.demanded(), &[0, 1]);
    }

    /// A pass that reports a miss for an already-resident chunk means host and shader disagree.
    /// Retrying would spin forever, so the loop names it instead.
    #[test]
    fn portable_residency_loop_surfaces_a_desynchronized_pass() {
        let grid = PortableChunkGrid::new([16, 8, 1], [8, 8, 1]).unwrap();
        let mut residency = PortableResidencyLoop::new(0, grid, 1, 64, 8, 8).unwrap();
        assert_eq!(
            residency
                .absorb([PortableFeedbackKey::new(1, 0).unwrap()])
                .unwrap(),
            PortableResidencyStep::Planned
        );
        assert_eq!(
            residency
                .absorb([PortableFeedbackKey::new(1, 0).unwrap()])
                .unwrap(),
            PortableResidencyStep::Desynchronized { chunk_index: 1 }
        );
        // Planning-invalid demand stays a caller bug, distinct from every loop state.
        assert_eq!(
            residency.absorb([PortableFeedbackKey::new(1, 3).unwrap()]),
            None
        );
        assert_eq!(
            residency.absorb([PortableFeedbackKey::new(99, 0).unwrap()]),
            None
        );
        // No requests at all is completion, not a desync.
        assert_eq!(
            residency.absorb([]).unwrap(),
            PortableResidencyStep::Complete
        );
    }

    /// Mirrors `sliceviewer::select_level`: walk from the finest level and keep the coarsest one
    /// whose voxel extent along every supplied direction still fits the pixel footprint.
    #[test]
    fn portable_level_selection_keeps_the_coarsest_level_that_still_fits_the_pixel_footprint() {
        // Isotropic pyramid: 1, 2, 4, 8 physical units per voxel.
        let levels = [[1.0; 3], [2.0; 3], [4.0; 3], [8.0; 3]];
        let axis = [[1.0, 0.0, 0.0]];
        // A four-unit footprint admits levels 0..2 and rejects level 3.
        assert_eq!(select_portable_level(&levels, &axis, 4.0, 1.0), Some(2));
        // A tiny footprint admits nothing beyond the finest level.
        assert_eq!(select_portable_level(&levels, &axis, 0.5, 1.0), Some(0));
        // A huge footprint admits the whole pyramid.
        assert_eq!(select_portable_level(&levels, &axis, 1_000.0, 1.0), Some(3));
        // The comparison rejects only a strictly coarser level, exactly as Palace's `>` does, so
        // a footprint equal to a level's extent still admits it.
        assert_eq!(select_portable_level(&levels, &axis, 8.0, 1.0), Some(3));
        assert_eq!(select_portable_level(&levels, &axis, 7.999, 1.0), Some(2));
        // The factor scales the limit the same way.
        assert_eq!(select_portable_level(&levels, &axis, 4.0, 2.0), Some(3));
        assert_eq!(select_portable_level(&levels, &axis, 4.0, 0.5), Some(1));
        // Level zero is the floor even when it is already too coarse.
        assert_eq!(select_portable_level(&levels, &axis, 0.001, 1.0), Some(0));
    }

    #[test]
    fn portable_level_selection_respects_anisotropy_and_the_most_restrictive_direction() {
        // Coarse along z only.
        let levels = [[1.0, 1.0, 4.0], [2.0, 2.0, 8.0]];
        let along_x = [[1.0, 0.0, 0.0]];
        let along_z = [[0.0, 0.0, 1.0]];
        // Looking along x sees 1.0 then 2.0, so a 2.0 footprint admits both levels.
        assert_eq!(select_portable_level(&levels, &along_x, 2.0, 1.0), Some(1));
        // Looking along z sees 4.0 then 8.0, so the same footprint admits neither beyond zero.
        assert_eq!(select_portable_level(&levels, &along_z, 2.0, 1.0), Some(0));
        // Supplying both directions must take the restrictive answer, as Palace's loop over
        // neighbour directions does.
        assert_eq!(
            select_portable_level(&levels, &[along_x[0], along_z[0]], 2.0, 1.0),
            Some(0)
        );
        // A diagonal direction projects the spacing onto it rather than taking the coarsest axis,
        // which is what Palace's `(abs_dir.normalized() * spacing).length()` does. With spacing
        // [1, 1, 1] then [1, 1, 4] and a 45-degree direction in xz, level one's projected extent
        // is 0.7071 * sqrt(1 + 16) = 2.915, so a 3.0 footprint admits it; a coarsest-axis rule
        // would see 4.0 and reject it.
        let blended = [[1.0, 1.0, 1.0], [1.0, 1.0, 4.0]];
        let diagonal = [[1.0, 0.0, 1.0]];
        assert_eq!(
            select_portable_level(&blended, &diagonal, 3.0, 1.0),
            Some(1)
        );
        assert_eq!(
            select_portable_level(&blended, &diagonal, 2.0, 1.0),
            Some(0)
        );
    }

    #[test]
    fn portable_level_selection_rejects_input_it_cannot_reason_about() {
        let levels = [[1.0; 3]];
        let axis = [[1.0, 0.0, 0.0]];
        assert_eq!(select_portable_level(&[], &axis, 1.0, 1.0), None);
        assert_eq!(select_portable_level(&levels, &[], 1.0, 1.0), None);
        assert_eq!(select_portable_level(&levels, &axis, 0.0, 1.0), None);
        assert_eq!(select_portable_level(&levels, &axis, f32::NAN, 1.0), None);
        assert_eq!(select_portable_level(&levels, &axis, 1.0, 0.0), None);
        assert_eq!(select_portable_level(&[[0.0; 3]], &axis, 1.0, 1.0), None);
        // A zero-length direction has no orientation to project the spacing onto.
        assert_eq!(select_portable_level(&levels, &[[0.0; 3]], 1.0, 1.0), None);
    }

    #[test]
    fn portable_pixel_footprint_measures_neighbouring_rays_at_a_distance() {
        // Two parallel rays one unit apart stay one unit apart at every distance.
        let first = PortableRayInterval::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0, 10.0).unwrap();
        let second = PortableRayInterval::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0, 10.0).unwrap();
        assert_eq!(portable_pixel_footprint(first, second, 0.0), Some(1.0));
        assert_eq!(portable_pixel_footprint(first, second, 10.0), Some(1.0));
        // Diverging rays spread with distance, which is what makes a perspective camera choose a
        // coarser level further from the eye.
        let diverging =
            PortableRayInterval::new([0.0, 0.0, 0.0], [0.6, 0.0, 0.8], 0.0, 10.0).unwrap();
        let near = portable_pixel_footprint(first, diverging, 1.0).unwrap();
        let far = portable_pixel_footprint(first, diverging, 5.0).unwrap();
        assert!(
            far > near,
            "a diverging pair must spread: {near} then {far}"
        );
        // A distance outside the ray's admitted interval is not measurable.
        assert_eq!(portable_pixel_footprint(first, second, 11.0), None);
    }

    /// A demand-resident frame legitimately starts with no resident chunks and grows as the
    /// renderer reports misses, so its pages cannot be required to cover the volume. The static
    /// constructor must keep requiring coverage, because there a ray would otherwise read past
    /// the admitted scalars.
    #[test]
    fn demand_resident_levels_admit_pages_that_do_not_cover_the_volume() {
        let dimensions = [4, 4, 4];
        let minimum = [0.0; 3];
        let maximum = [4.0, 4.0, 4.0];
        let short = || vec![PortableTensorPage::new(51, vec![0]).unwrap()];
        assert!(
            PortableDvrVolumeLevel::new(dimensions, minimum, maximum, short()).is_none(),
            "a statically paged level must still cover its 64 voxels"
        );
        let resident =
            PortableDvrVolumeLevel::new_demand_resident(dimensions, minimum, maximum, short())
                .expect("residency decides readability, not page length");
        assert_eq!(resident.dimensions_xyz(), dimensions);
        assert_eq!(resident.pages().len(), 1);
        // Everything else the static constructor validates still applies.
        assert!(
            PortableDvrVolumeLevel::new_demand_resident([0, 4, 4], minimum, maximum, short())
                .is_none(),
            "a zero dimension is still rejected"
        );
        assert!(
            PortableDvrVolumeLevel::new_demand_resident(dimensions, minimum, minimum, short())
                .is_none(),
            "an empty physical extent is still rejected"
        );
        assert!(
            PortableDvrVolumeLevel::new_demand_resident(dimensions, minimum, maximum, Vec::new())
                .is_none(),
            "a level with no pages at all is still rejected"
        );
        assert!(
            PortableDvrVolumeLevel::new_demand_resident(
                dimensions,
                minimum,
                maximum,
                vec![
                    PortableTensorPage::new(52, vec![0]).unwrap(),
                    PortableTensorPage::new(52, vec![0]).unwrap(),
                ]
            )
            .is_none(),
            "aliasing page owners are still rejected"
        );
    }

    /// Several demand-resident channels share one page table, so their keys must not collide.
    #[test]
    fn portable_residency_tags_keep_every_channel_and_level_pair_distinct() {
        let mut seen = Vec::new();
        for channel in 0..PortableResidencyTag::MAX_CHANNELS {
            for level in 0..PortableResidencyTag::MAX_LEVELS {
                let tag = PortableResidencyTag::compose(channel, level).unwrap();
                assert!(!seen.contains(&tag), "tag {tag} collided");
                seen.push(tag);
                assert_eq!(PortableResidencyTag::channel(tag), channel);
                assert_eq!(PortableResidencyTag::level(tag), level);
                // Every composed tag must be a usable feedback-key level, and the composition is
                // sized so the whole space is usable rather than mostly wasted.
                assert!(tag <= PortableFeedbackKey::MAX_LEVEL);
                assert!(PortableFeedbackKey::new(0, tag).is_some());
            }
        }
        assert_eq!(seen.len(), 128);
        assert_eq!(
            seen.iter().copied().max(),
            Some(PortableFeedbackKey::MAX_LEVEL),
            "the composition must exactly fill the key's level field"
        );
    }

    #[test]
    fn portable_residency_tags_reject_what_they_cannot_represent() {
        assert_eq!(
            PortableResidencyTag::compose(PortableResidencyTag::MAX_CHANNELS, 0),
            None,
            "a fifth channel has no static page binding"
        );
        assert_eq!(
            PortableResidencyTag::compose(0, PortableResidencyTag::MAX_LEVELS),
            None,
            "a level beyond the composition would alias the next channel"
        );
        // The aliasing this prevents is concrete: without the bound, channel 0 level 32 and
        // channel 1 level 0 would both compose to 32.
        assert_eq!(PortableResidencyTag::compose(1, 0), Some(32));
    }

    /// The same chunk of two different channels must resolve to different pages.
    #[test]
    fn portable_residency_tags_separate_two_channels_in_one_page_table() {
        let mut table = PortablePageTable::new(32, 8).unwrap();
        let first = PortableResidencyTag::compose(0, 2).unwrap();
        let second = PortableResidencyTag::compose(1, 2).unwrap();
        assert_ne!(first, second);
        let chunk = 7;
        table.insert(
            PortableFeedbackKey::new(chunk, first).unwrap(),
            PortablePageLocation::new(0, 100).unwrap(),
        );
        table.insert(
            PortableFeedbackKey::new(chunk, second).unwrap(),
            PortablePageLocation::new(1, 200).unwrap(),
        );
        assert_eq!(
            table.lookup(PortableFeedbackKey::new(chunk, first).unwrap()),
            Some(PortablePageLocation::new(0, 100).unwrap())
        );
        assert_eq!(
            table.lookup(PortableFeedbackKey::new(chunk, second).unwrap()),
            Some(PortablePageLocation::new(1, 200).unwrap())
        );
        // A channel that was never made resident still misses rather than borrowing a neighbour.
        let third = PortableResidencyTag::compose(2, 2).unwrap();
        assert_eq!(
            table.lookup(PortableFeedbackKey::new(chunk, third).unwrap()),
            None
        );
    }

    /// Two channels' plans in one map: separate because their levels are residency tags, and a
    /// tag collision must be refused rather than silently overwriting.
    #[test]
    fn portable_page_table_holds_several_channel_plans_and_refuses_a_tag_collision() {
        let grid = PortableChunkGrid::new([1024, 1024, 2], [512, 512, 1]).unwrap();
        let plan_for = |tag: u32, owner: u64| {
            let demand = (0..3).map(|index| PortableFeedbackKey::new(index, tag).unwrap());
            let PortableChunkPlanOutcome::Planned(plan) =
                PortableChunkPlan::from_demand(tag, grid, demand, owner).unwrap()
            else {
                panic!("three quarter-page chunks must plan");
            };
            plan
        };
        let first_tag = PortableResidencyTag::compose(0, 1).unwrap();
        let second_tag = PortableResidencyTag::compose(1, 1).unwrap();
        let first = plan_for(first_tag, 1);
        let second = plan_for(second_tag, 8);
        let mut table = PortablePageTable::new(64, 8).unwrap();
        assert_eq!(table.insert_plan(&first), Some(()));
        assert_eq!(table.insert_plan(&second), Some(()));
        // Both channels hold chunk 0, and both resolve to their own plan-relative page zero; the
        // shader separates them by adding each channel's own first static page.
        for chunk in 0..3 {
            assert_eq!(
                table.lookup(PortableFeedbackKey::new(chunk, first_tag).unwrap()),
                table.lookup(PortableFeedbackKey::new(chunk, second_tag).unwrap()),
                "identical plans must resolve identically within their own page range"
            );
            assert!(table
                .lookup(PortableFeedbackKey::new(chunk, first_tag).unwrap())
                .is_some());
        }
        // Re-inserting the same tag is a collision, not an update: it would make one channel read
        // the other's scalars.
        assert_eq!(table.insert_plan(&first), None);
    }

    /// The opacity reference must actually scale the correction.
    ///
    /// Every other fixture passes `1/256` with a `1/256` step, which makes the exponent `1.0`
    /// whatever the reference means — the one value at which a wrong reference is invisible, and
    /// exactly why the units bug survived. This renders one scene at two references and requires
    /// the documented exponent `step / reference`.
    #[test]
    fn portable_scene_opacity_follows_its_declared_reference_length() {
        // One voxel filling a 4x4x4 physical box, sampled once, at a tenth opacity.
        let render = |reference: f32| {
            let level = PortableDvrVolumeLevel::new(
                [1, 1, 1],
                [0.0; 3],
                [4.0, 4.0, 4.0],
                vec![PortableTensorPage::new(1, vec![1]).unwrap()],
            )
            .unwrap();
            let transfer =
                PortableTransferFunction::new(0.0, 2.0, vec![[0; 4], [255, 255, 255, 26]]).unwrap();
            let scene = PortableDvrSceneFrameInput::new(
                1,
                1,
                vec![
                    PortableDvrSceneLayer::new(vec![PortableDvrSceneChannel::new(level, transfer)])
                        .unwrap(),
                ],
                // A single step that lands inside the box.
                vec![PortableRayInterval::new([2.0, 2.0, 0.0], [0.0, 0.0, 1.0], 0.0, 1.0).unwrap()],
                1.0,
                reference,
            )
            .unwrap();
            scene.render_cpu().unwrap().rgba[3]
        };
        let alpha = |exponent: f32| {
            let base: f32 = 1.0 - 26.0 / 255.0;
            (((1.0 - base.powf(exponent)) * 255.0) as u8).max(0)
        };
        // The declared rule is `step / reference`, with step 1.0 here.
        assert_eq!(render(1.0), alpha(1.0));
        assert_eq!(render(0.5), alpha(2.0));
        assert_eq!(render(0.25), alpha(4.0));
        // A shorter reference means the sample spans more reference lengths, so it is more opaque.
        assert!(render(0.25) > render(0.5) && render(0.5) > render(1.0));

        // The concrete regression: Palace's convention is `reference = diagonal / 256`. For this
        // box the diagonal is 4*sqrt(3) = 6.928, so the reference is 0.02706 and a 0.13 step gives
        // exponent 4.8 — not the 33.3 that feeding the physical step into a fixed 256x correction
        // would produce.
        let diagonal = (3.0_f32 * 16.0).sqrt();
        let reference = diagonal / 256.0;
        assert!((diagonal - 6.9282).abs() < 1e-3);
        assert!(((0.13_f32 / reference) - 4.803).abs() < 1e-2);
        assert!(((0.13_f32 * 256.0) - 33.28).abs() < 1e-2);
    }

    /// A stream whose input already fits one page must be the single-window layout, word for word.
    #[test]
    fn portable_rechunk_stream_matches_the_single_window_layout_when_it_fits() {
        let input = vec![4_u32, 3, 5];
        let begin = vec![1_u32, 0, 2];
        let logical = vec![2_u32, 3, 2];
        let memory = vec![2_u32, 4, 3];
        let direct = PortableRechunkLayout::with_memory_dimensions(
            input.clone(),
            begin.clone(),
            logical.clone(),
            memory.clone(),
        )
        .unwrap();
        let stream = PortableRechunkStream::new(input, begin, logical, memory).unwrap();
        assert_eq!(stream.windows().len(), 1);
        assert_eq!(stream.padding_words(), 0);
        assert_eq!(stream.output_words(), direct.output_words());
        let source = (0..direct.input_words() as u32).collect::<Vec<_>>();
        assert_eq!(
            stream.rechunk_words(&source).unwrap(),
            direct.rechunk_words(&source).unwrap()
        );
    }

    /// The whole point: an input too tall for one page still rechunks, by replaying a bounded
    /// kernel over contiguous windows. Every window must satisfy the page bound, the windows must
    /// tile the output exactly once, and the assembled result must equal the direct layout's.
    #[test]
    fn portable_rechunk_stream_splits_a_source_that_exceeds_one_page() {
        // A slice is 1024 x 512 = 524 288 words, so only two rows fit one 1 048 576-word page.
        let input = vec![7_u32, 1024, 512];
        let begin = vec![1_u32, 0, 0];
        let logical = vec![5_u32, 1024, 512];
        let memory = vec![6_u32, 1024, 512];
        let stream = PortableRechunkStream::new(
            input.clone(),
            begin.clone(),
            logical.clone(),
            memory.clone(),
        )
        .unwrap();
        // The single-window layout cannot express this at all.
        assert!(
            PortableRechunkLayout::with_memory_dimensions(input, begin, logical, memory).is_none(),
            "this fixture must exceed the single-page bound"
        );

        let slice = 1024 * 512;
        assert_eq!(
            stream.windows().len(),
            3,
            "five rows at two rows per window"
        );
        for window in stream.windows() {
            assert!(window.layout().input_words() <= PortableTensorPage::MAX_WORDS);
            assert!(window.layout().output_words() <= PortableTensorPage::MAX_WORDS);
        }
        // Windows tile the output contiguously from zero, and stop at the logical extent.
        let mut expected_output = 0_usize;
        let mut expected_input = slice; // output_begin[0] == 1
        for window in stream.windows() {
            assert_eq!(window.output_offset(), expected_output);
            assert_eq!(window.input_offset(), expected_input);
            expected_output += window.layout().output_words();
            expected_input += window.layout().input_words();
        }
        // The split-axis padding row is the remainder, and the two account for the whole output.
        assert_eq!(expected_output, 5 * slice);
        assert_eq!(stream.padding_words(), slice);
        assert_eq!(
            expected_output + stream.padding_words(),
            stream.output_words()
        );
        assert_eq!(stream.output_words(), 6 * slice);
    }

    /// Zero padding must survive the split, on both the fast axes and the split axis.
    #[test]
    fn portable_rechunk_stream_keeps_zero_padding_explicit_across_windows() {
        // Three logical rows into four memory rows, with fast-axis padding too.
        let stream =
            PortableRechunkStream::new(vec![5, 3, 3], vec![1, 0, 0], vec![3, 2, 2], vec![4, 3, 3])
                .unwrap();
        let source = (1..=45_u32).collect::<Vec<_>>();
        let output = stream.rechunk_words(&source).unwrap();
        assert_eq!(output.len(), 4 * 3 * 3);
        // The trailing split-axis row is entirely zero.
        assert!(
            output[3 * 9..].iter().all(|word| *word == 0),
            "split-axis padding must be zero: {:?}",
            &output[3 * 9..]
        );
        // Within a row, the fast-axis padding column and row are zero.
        for row in 0..3 {
            let base = row * 9;
            assert_eq!(output[base + 2], 0, "fast-axis column padding");
            assert_eq!(output[base + 5], 0, "fast-axis column padding");
            assert!(
                output[base + 6..base + 9].iter().all(|word| *word == 0),
                "fast-axis row padding"
            );
        }
        // And the real cells came from the right place: output row 0 is input row 1.
        assert_eq!(output[0], source[1 * 9]);
        assert_eq!(output[1], source[1 * 9 + 1]);
    }

    #[test]
    fn portable_rechunk_stream_refuses_what_a_split_cannot_bound() {
        // One slice alone exceeds the page bound, so splitting the slow axis cannot help.
        assert_eq!(
            PortableRechunkStream::new(
                vec![4, 2048, 1024],
                vec![0, 0, 0],
                vec![4, 2048, 1024],
                vec![4, 2048, 1024],
            ),
            None
        );
        // Ordinary validation still applies.
        assert_eq!(
            PortableRechunkStream::new(vec![4, 4, 4], vec![3, 0, 0], vec![2, 4, 4], vec![2, 4, 4]),
            None,
            "a region running past the input end is rejected"
        );
        assert_eq!(
            PortableRechunkStream::new(vec![4, 4, 4], vec![0, 0, 0], vec![4, 4, 4], vec![2, 4, 4]),
            None,
            "logical extent may not exceed its memory extent"
        );
        assert_eq!(
            PortableRechunkStream::new(vec![], vec![], vec![], vec![]),
            None
        );
    }
}

// ---------------------------------------------------------------------------------------------
// The scene DVR dispatch: the recorder's packing of an admitted scene frame into the nine
// bindings of `SCENE_DVR_SHADER`, and the decoding of its output. Host-independent (no wgpu
// type is touched), so a browser page can produce byte-identical inputs and run the same
// residency loop; `palace-wgpu` re-exports these and drives them on a device. Moved here from
// `palace-wgpu` on 2026-09-20 for exactly that reason.
// ---------------------------------------------------------------------------------------------

pub const SCENE_TRACE_WORDS: usize = 28;

/// Names each traced word so a divergence report reads as decoded state rather than raw indices.
pub const SCENE_TRACE_LABELS: [&str; SCENE_TRACE_WORDS] = [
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
/// Everything a host uploads to run [`SCENE_DVR_SHADER`] once: the four static scalar pages
/// (bindings 0–3), the scene metadata + transfer LUT + residency map words (binding 4), the
/// ray words (binding 5), the 16-word uniform (binding 7), the request-table capacity whose
/// buffer starts as all `u32::MAX` (binding 8), and the output word count (binding 6, read-write)
/// with the workgroup count to dispatch. This is the recorder's own packing, factored out so a
/// host that cannot run the recorder — the browser — dispatches byte-identical inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneDvrDispatch {
    pub pages: [Vec<u32>; 4],
    pub scene_data: Vec<u32>,
    pub rays: Vec<u32>,
    pub params: [u32; 16],
    pub request_capacity: usize,
    pub pixels: usize,
    pub output_words: usize,
    pub workgroups: u32,
}

/// Pack an admitted scene frame input for [`SCENE_DVR_SHADER`].
pub fn scene_dvr_dispatch(
    input: &PortableDvrSceneFrameInput,
    residency: Option<&PortablePageTable>,
    request_capacity: usize,
    request_probes: usize,
) -> Result<SceneDvrDispatch, String> {
    scene_dvr_dispatch_impl(input, residency, request_capacity, request_probes, true)
}

/// Native-recorder variant of [`scene_dvr_dispatch`] which packs identical metadata and rays but
/// leaves page vectors empty. The recorder binds `input`'s immutable pages directly.
pub fn scene_dvr_dispatch_without_page_words(
    input: &PortableDvrSceneFrameInput,
    residency: Option<&PortablePageTable>,
    request_capacity: usize,
    request_probes: usize,
) -> Result<SceneDvrDispatch, String> {
    scene_dvr_dispatch_impl(input, residency, request_capacity, request_probes, false)
}

fn scene_dvr_dispatch_impl(
    input: &PortableDvrSceneFrameInput,
    residency: Option<&PortablePageTable>,
    request_capacity: usize,
    request_probes: usize,
    include_page_words: bool,
) -> Result<SceneDvrDispatch, String> {
    let scene = (if include_page_words {
        input.to_gpu_input()
    } else {
        input.to_gpu_input_without_page_words()
    })
    .ok_or_else(|| "portable scene DVR could not serialize admitted input".to_owned())?;
    let pixels = usize::try_from(input.width)
        .ok()
        .and_then(|width| width.checked_mul(input.height as usize))
        .ok_or_else(|| "portable scene DVR pixel count overflows".to_owned())?;
    let output_words = pixels
        .checked_mul(2)
        .and_then(|words| words.checked_add(SCENE_TRACE_WORDS))
        .ok_or_else(|| "portable scene DVR output word count overflows".to_owned())?;
    let mut pages = scene.pages;
    pages.resize_with(4, Vec::new);
    let pages: [Vec<u32>; 4] = pages
        .try_into()
        .map_err(|_| "portable scene DVR needs exactly four static pages".to_owned())?;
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
    let scene_data = [
        layer_word_count,
        lut_base,
        residency_base,
        scene.ray_encoding,
    ]
    .into_iter()
    .chain(metadata)
    .chain(scene.transfer_lut.iter().copied())
    .chain(residency_words)
    .collect::<Vec<_>>();
    let request_capacity = request_capacity.max(1);
    let request_probes = request_probes.max(1);
    // Keep this 16-byte aligned for uniform-buffer portability.
    let params = [
        input.width,
        input.height,
        u32::try_from(scene.layers.len()).map_err(|_| "portable scene has too many layers")?,
        u32::try_from(scene.channels.len()).map_err(|_| "portable scene has too many channels")?,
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
    let workgroups = u32::try_from(pixels.div_ceil(64))
        .map_err(|_| "portable scene DVR dispatch overflows u32")?;
    Ok(SceneDvrDispatch {
        pages,
        scene_data,
        rays: scene.rays,
        params,
        request_capacity,
        pixels,
        output_words,
        workgroups,
    })
}

/// Decode [`SCENE_DVR_SHADER`]'s output words: `pixels` colour words (little-endian RGBA bytes),
/// `pixels` first-opacity distance bits, then the pixel-zero trace.
pub fn scene_frame_from_output(
    width: u32,
    height: u32,
    words: &[u32],
) -> Result<(PortableFrameAttachments, Vec<u32>), String> {
    let pixels = width as usize * height as usize;
    if words.len() < pixels * 2 {
        return Err("portable scene DVR output is shorter than its frame".into());
    }
    let trace = words[pixels * 2..].to_vec();
    let rgba = words[..pixels]
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let depth = words[pixels..pixels * 2]
        .iter()
        .copied()
        .map(f32::from_bits)
        .collect();
    let rendered = PortableFrameAttachments::new(width, height, rgba, depth).ok_or_else(|| {
        "portable scene DVR dispatch produced invalid paired attachments".to_owned()
    })?;
    Ok((rendered, trace))
}

/// The ordered-scene DVR compute shader. Public so a host that cannot run this recorder — the
/// browser — can dispatch the identical WGSL over a [`SceneDvrDispatch`] it fetched.
pub const SCENE_DVR_SHADER: &str = r#"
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
struct ResidentRange { present:bool, minimum:f32, maximum:f32 };
fn resident_range(base:u32, voxel:vec3u)->ResidentRange {
  let shape=vec3u(scene_word(base+16u), scene_word(base+17u), scene_word(base+18u));
  let level=scene_word(base+19u);
  let counts=vec3u(scene_word(base+20u), scene_word(base+21u), scene_word(base+22u));
  let coordinate=voxel/shape;
  let chunk_index=coordinate.x + counts.x*(coordinate.y + counts.y*coordinate.z);
  let key=(level << LOCATION_WORD_BITS) | chunk_index;
  let slot_base=feedback_hash(key) % p.page_capacity;
  let probes=min(p.page_probes, p.page_capacity);
  for(var probe=0u; probe<probes; probe=probe+1u) {
    let slot=(slot_base+probe) % p.page_capacity;
    let entry=page_table_word(slot);
    if(entry==key) {
      let minimum=bitcast<f32>(page_table_word(2u*p.page_capacity+slot));
      let maximum=bitcast<f32>(page_table_word(3u*p.page_capacity+slot));
      return ResidentRange(minimum<=maximum,minimum,maximum);
    }
    if(entry==EMPTY) { break; }
  }
  return ResidentRange(false,0.0,0.0);
}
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
fn channel_value(base:u32, coordinate:vec3u, dims:vec3u)->ResidentScalar {
  if(scene_word(base+15u)==1u) {
    return resident_scalar(base, scene_word(base+3u), coordinate, dims);
  }
  let linear=coordinate.x+dims.x*(coordinate.y+dims.y*coordinate.z);
  return ResidentScalar(true, channel_scalar(scene_word(base+3u),scene_word(base+4u),linear));
}
fn decoded_value(base:u32, word:u32)->f32 {
  return select(f32(word),bitcast<f32>(word),scene_word(base+23u)==1u);
}
fn ray_vec(offset:u32)->vec3f {
  return vec3f(bitcast<f32>(rays[offset]),bitcast<f32>(rays[offset+1u]),bitcast<f32>(rays[offset+2u]));
}
struct SceneRay { origin:vec3f, direction:vec3f, near:f32, far:f32, };
fn scene_ray(pixel:u32)->SceneRay {
  if ((metadata[3u]&1u)==0u) {
    let base=pixel*8u;
    return SceneRay(ray_vec(base),ray_vec(base+3u),bitcast<f32>(rays[base+6u]),bitcast<f32>(rays[base+7u]));
  }
  let width=f32(rays[17u]); let height=f32(rays[18u]);
  let horizontal=2.0*(f32(pixel%p.width)+0.5)/width-1.0;
  let vertical=1.0-2.0*(f32(pixel/p.width)+0.5)/height;
  let focal=bitcast<f32>(rays[16u]);
  let zyx=normalize(ray_vec(4u)+ray_vec(8u)*(horizontal*(width/height)*focal)+ray_vec(12u)*(vertical*focal));
  let direction=zyx.zyx; let origin=ray_vec(0u);
  let minimum=ray_vec(20u); let maximum=ray_vec(24u);
  var near=0.0; var far=bitcast<f32>(0x7f7fffffu);
  for(var axis=0u;axis<3u;axis=axis+1u) {
    if(direction[axis]==0.0) {
      if(origin[axis]<minimum[axis] || origin[axis]>maximum[axis]) { return SceneRay(origin,direction,0.0,0.0); }
    } else {
      let first=(minimum[axis]-origin[axis])/direction[axis];
      let second=(maximum[axis]-origin[axis])/direction[axis];
      near=max(near,min(first,second)); far=min(far,max(first,second));
    }
  }
  if(far<near) { near=0.0;far=0.0; }
  return SceneRay(origin,direction,near,far);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u, @builtin(num_workgroups) groups:vec3u) {
  let pixel=id.x+id.y*groups.x*64u; let pixels=p.width*p.height; if(pixel>=pixels){return;}
  let traced=pixel==0u;
  let ray=scene_ray(pixel);
  let origin=ray.origin; let direction=ray.direction;
  let near=ray.near; let far=ray.far; let step_size=bitcast<f32>(p.step_bits);
  var surface_distance=bitcast<f32>(0x7f800000u); var surface_colour=0xff000000u;
  if((metadata[3u]&2u)==0u) {
    let base=select(pixels*8u,32u,(metadata[3u]&1u)!=0u)+pixel*2u;
    surface_distance=bitcast<f32>(rays[base]); surface_colour=rays[base+1u];
  }
  let surface_alpha=1.0-byte(surface_colour,24u); var surface_done=false;
  var colour=vec4f(0.0); var first=0.0; var has_first=false;
  var previous_values:array<f32,16>; var previous_valid:array<u32,16>;
  let steps=u32(ceil((far-near)/step_size));
  var executed=0u; var hits=0u;
  let trace_base=pixels*2u;
  if(traced) {
    output[trace_base]=steps; output[trace_base+1u]=bitcast<u32>(origin.x);
    output[trace_base+2u]=bitcast<u32>(direction.z); output[trace_base+3u]=bitcast<u32>(near);
    output[trace_base+4u]=bitcast<u32>(far); output[trace_base+5u]=p.step_bits;
    output[trace_base+6u]=p.layer_count; output[trace_base+7u]=metadata[0u];
    output[trace_base+8u]=metadata[1u];
  }
  for(var step=0u; step<steps; step=step+1u) {
    let distance=near+(f32(step)+0.5)*step_size; if(distance>=far){break;}
    if(!surface_done && surface_distance>=near && surface_distance<=distance) {
      let remaining=1.0-colour.a;
      colour=vec4f(colour.rgb+remaining*surface_alpha*vec3f(byte(surface_colour,16u),byte(surface_colour,8u),byte(surface_colour,0u)),colour.a+remaining*surface_alpha);
      if(!has_first && surface_alpha>0.0){first=surface_distance;has_first=true;}
      surface_done=true;
    }
    executed=executed+1u;
    let point=origin+direction*distance; var sample=vec4f(0.0);
    for(var layer_index=0u; layer_index<4u; layer_index=layer_index+1u) {
      if(layer_index<p.layer_count) {
      let layer_base=layer_index*2u; let channel_offset=scene_word(layer_base); let channel_count=scene_word(layer_base+1u); var layer_sample=vec4f(0.0);
      for(var local_channel=0u; local_channel<4u; local_channel=local_channel+1u) {
        if(local_channel<channel_count) {
        let channel_ordinal=channel_offset+local_channel;
        let base=metadata[0u]+channel_ordinal*39u; let dims=vec3u(scene_word(base),scene_word(base+1u),scene_word(base+2u));
        let minimum=vec3f(bitcast<f32>(scene_word(base+5u)),bitcast<f32>(scene_word(base+6u)),bitcast<f32>(scene_word(base+7u)));
        let maximum=vec3f(bitcast<f32>(scene_word(base+8u)),bitcast<f32>(scene_word(base+9u)),bitcast<f32>(scene_word(base+10u)));
        let map0=vec4f(bitcast<f32>(scene_word(base+27u)),bitcast<f32>(scene_word(base+28u)),bitcast<f32>(scene_word(base+29u)),bitcast<f32>(scene_word(base+30u)));
        let map1=vec4f(bitcast<f32>(scene_word(base+31u)),bitcast<f32>(scene_word(base+32u)),bitcast<f32>(scene_word(base+33u)),bitcast<f32>(scene_word(base+34u)));
        let map2=vec4f(bitcast<f32>(scene_word(base+35u)),bitcast<f32>(scene_word(base+36u)),bitcast<f32>(scene_word(base+37u)),bitcast<f32>(scene_word(base+38u)));
        let source_point=vec3f(dot(map0,vec4f(point,1.0)),dot(map1,vec4f(point,1.0)),dot(map2,vec4f(point,1.0)));
        if(source_point.x >= minimum.x && source_point.y >= minimum.y && source_point.z >= minimum.z && source_point.x < maximum.x && source_point.y < maximum.y && source_point.z < maximum.z) {
          // Clamped: a point just inside the far face can round up to `dims` in f32, one voxel
          // past the volume; the CPU oracle clamps the same way.
          let coordinate=min(vec3u(floor((source_point-minimum)/(maximum-minimum)*vec3f(dims))), dims-vec3u(1u));
          let linear=coordinate.x+dims.x*(coordinate.y+dims.y*coordinate.z);
          let resident=channel_value(base,coordinate,dims);
          if(!resident.present) { continue; }
          let value=decoded_value(base,resident.value);
          let lut_offset=scene_word(base+11u); let lut_count=scene_word(base+12u);
          let lo=bitcast<f32>(scene_word(base+13u)); let hi=bitcast<f32>(scene_word(base+14u));
          let normalized=max(0.0,(value-lo)/(hi-lo));
          let index=min(u32(normalized*f32(lut_count)),lut_count-1u);
          let packed=metadata[metadata[1u]+lut_offset+index];
          var alpha=step_corrected_alpha(byte(packed,24u),step_size/bitcast<f32>(p.opacity_reference_bits));
          var shade=1.0;
          if((scene_word(base+24u)&0xffu)==1u) {
            let iso=bitcast<f32>(scene_word(base+25u));
            let previous=select(0.0,previous_values[channel_ordinal],previous_valid[channel_ordinal]==1u);
            if((scene_word(base+24u)&0x100u)!=0u && previous_valid[channel_ordinal]==1u) {
              let range=resident_range(base,coordinate);
              // A chunk wholly on the same side as the previous sampled value cannot contain a
              // crossing. The current scalar was fetched by the ordinary path above; the jump
              // avoids every remaining sample up to this chunk's exit.
              if(range.present && ((previous<iso && range.maximum<iso)||(previous>=iso && range.minimum>=iso))) {
                let shape=vec3u(scene_word(base+16u),scene_word(base+17u),scene_word(base+18u));
                let chunk_coordinate=coordinate/shape;
                let source_direction=vec3f(dot(map0.xyz,direction),dot(map1.xyz,direction),dot(map2.xyz,direction));
                let low_voxel=chunk_coordinate*shape;
                let high_voxel=min((chunk_coordinate+vec3u(1u))*shape,dims);
                let exit_voxel=select(low_voxel,high_voxel,source_direction>vec3f(0.0));
                let exit_point=minimum+vec3f(exit_voxel)/vec3f(dims)*(maximum-minimum);
                var skip_distance=far-distance;
                for(var axis=0u;axis<3u;axis=axis+1u) {
                  if(abs(source_direction[axis])>1e-8) {
                    let candidate=(exit_point[axis]-source_point[axis])/source_direction[axis];
                    if(candidate>0.0){skip_distance=min(skip_distance,candidate);}
                  }
                }
                if(!surface_done && surface_distance>distance) {
                  skip_distance=min(skip_distance,surface_distance-distance);
                }
                let skip_steps=max(1u,u32(floor(skip_distance/step_size)));
                let actual_skip=min(skip_steps,steps-step);
                executed=executed+actual_skip-1u;
                step=step+actual_skip-1u;
                continue;
              }
            }
            previous_values[channel_ordinal]=value; previous_valid[channel_ordinal]=1u;
            if(!((previous<iso && value>=iso)||(previous>=iso && value<iso))) { continue; }
            let xm=vec3u(select(coordinate.x-1u,coordinate.x,coordinate.x==0u),coordinate.y,coordinate.z);
            let xp=vec3u(min(coordinate.x+1u,dims.x-1u),coordinate.y,coordinate.z);
            let ym=vec3u(coordinate.x,select(coordinate.y-1u,coordinate.y,coordinate.y==0u),coordinate.z);
            let yp=vec3u(coordinate.x,min(coordinate.y+1u,dims.y-1u),coordinate.z);
            let zm=vec3u(coordinate.x,coordinate.y,select(coordinate.z-1u,coordinate.z,coordinate.z==0u));
            let zp=vec3u(coordinate.x,coordinate.y,min(coordinate.z+1u,dims.z-1u));
            let sxm=channel_value(base,xm,dims); let sxp=channel_value(base,xp,dims);
            let sym=channel_value(base,ym,dims); let syp=channel_value(base,yp,dims);
            let szm=channel_value(base,zm,dims); let szp=channel_value(base,zp,dims);
            if(!(sxm.present&&sxp.present&&sym.present&&syp.present&&szm.present&&szp.present)){continue;}
            let voxel=(maximum-minimum)/vec3f(dims);
            let source_gradient=vec3f(
              (decoded_value(base,sxp.value)-decoded_value(base,sxm.value))/(2.0*voxel.x),
              (decoded_value(base,syp.value)-decoded_value(base,sym.value))/(2.0*voxel.y),
              (decoded_value(base,szp.value)-decoded_value(base,szm.value))/(2.0*voxel.z));
            let gradient=vec3f(dot(vec3f(map0.x,map1.x,map2.x),source_gradient),dot(vec3f(map0.y,map1.y,map2.y),source_gradient),dot(vec3f(map0.z,map1.z,map2.z),source_gradient));
            let gradient_length=length(gradient);
            let facing=select(1.0,abs(dot(gradient/gradient_length,-direction)),gradient_length>0.0);
            shade=0.22+0.78*min(facing,1.0);
            alpha=f32(scene_word(base+26u)&255u)/255.0;
          }
          let remaining=1.0-layer_sample.a;
          if(traced && hits==0u) {
            output[trace_base+11u]=step; output[trace_base+12u]=base; output[trace_base+13u]=dims.x; output[trace_base+14u]=linear;
            output[trace_base+15u]=u32(value); output[trace_base+16u]=lut_offset; output[trace_base+17u]=lut_count; output[trace_base+18u]=index;
            output[trace_base+19u]=packed; output[trace_base+20u]=bitcast<u32>(alpha);
          }
          if(traced && hits==1u){output[trace_base+24u]=bitcast<u32>(alpha);}
          if(traced && hits==2u){output[trace_base+25u]=bitcast<u32>(alpha);}
          hits=hits+1u;
          layer_sample=vec4f(layer_sample.rgb+remaining*alpha*shade*vec3f(byte(packed,0u),byte(packed,8u),byte(packed,16u)),layer_sample.a+remaining*alpha);
          if(layer_sample.a>=0.999999){break;}
        }
        else { previous_valid[channel_ordinal]=0u; }
        }
      }
      if(traced && hits>0u && output[trace_base+26u]==0u){output[trace_base+26u]=bitcast<u32>(layer_sample.a);}
      let remaining=1.0-sample.a; sample=vec4f(sample.rgb+remaining*layer_sample.rgb,sample.a+remaining*layer_sample.a);
      if(sample.a>=0.999999){break;}
      }
    }
    if(traced && hits>0u && output[trace_base+27u]==0u){output[trace_base+27u]=bitcast<u32>(sample.a);}
    if(!has_first && sample.a>0.0){first=distance;has_first=true;}
    let remaining=1.0-colour.a; colour=vec4f(colour.rgb+remaining*sample.rgb,colour.a+remaining*sample.a);
    if(colour.a>=0.95){colour=vec4f(colour.rgb,1.0);break;}
  }
  if(!surface_done && colour.a<0.95 && surface_distance>=near && surface_distance<far) {
    let remaining=1.0-colour.a;
    colour=vec4f(colour.rgb+remaining*surface_alpha*vec3f(byte(surface_colour,16u),byte(surface_colour,8u),byte(surface_colour,0u)),colour.a+remaining*surface_alpha);
    if(!has_first && surface_alpha>0.0){first=surface_distance;has_first=true;}
  }
  output[pixel]=u32(colour.r*255.0)|(u32(colour.g*255.0)<<8u)|(u32(colour.b*255.0)<<16u)|(u32(colour.a*255.0)<<24u);
  output[pixels+pixel]=select(0x7f800000u,bitcast<u32>(first),has_first);
  if(traced) {
    output[trace_base+9u]=executed; output[trace_base+10u]=hits; output[trace_base+21u]=bitcast<u32>(colour.r);
    output[trace_base+22u]=bitcast<u32>(colour.a); output[trace_base+23u]=select(0x7f800000u,bitcast<u32>(first),has_first);
  }
}
"#;

#[path = "gpu_world_annotation.rs"]
pub mod world_annotation;
#[path = "gpu_world_mesh.rs"]
pub mod world_mesh;

#[path = "gpu_scene_overlay.rs"]
pub mod scene_overlay;
