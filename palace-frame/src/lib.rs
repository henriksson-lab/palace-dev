//! Window-independent Palace frame rendering.
//!
//! The renderer produces PNG bytes through Palace's normal CPU storage path. It deliberately
//! has no webview, HTTP, or OME-NGFF policy knowledge; callers own those boundaries.

use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

pub use palace_core::gpu::ProjectedAnnotationPrimitive;
pub use palace_core::operators::raycaster::{RayDisplacement, RayDisplacementLevel, RenderMode, Shading, MAX_DISPLACEMENT_LEVELS};
pub use palace_core::transfunc::TransFuncOperator;
use palace_core::{
    array::{ImageMetaData, VolumeMetaData},
    data::{LocalVoxelPosition, Vector, VoxelPosition},
    dim::{DDyn, Dimension, D1, D3, D4},
    dtypes::{DType, ElementType, ScalarType, StaticElementType},
    jit::jit,
    mat::Matrix,
    operators::{
        self,
        raycaster::{
            entry_exit_points, raycast, raycast_multi_sources, CameraState, CompositingMode,
            ConstBrickTable, RaycastQuality, RaycasterConfig,
        },
        rechunk::{rechunk, ChunkSize},
        slice::{slice_and_squash_embedded, Range},
        sliceviewer::{render_slice, slice_projection_mat, RenderConfig2D},
        tensor::{LODTensorOperator, LODVolumeOperator, TensorOperator},
    },
    runtime::{Deadline, RunTime},
};

/// A long-lived headless Palace renderer.
///
/// Palace's runtime is deliberately stateful: its CPU/GPU allocators, compiled Vulkan pipelines,
/// feedback tables and progressive raycasting state are caches keyed across calls to
/// [`RunTime::resolve`]. Constructing a runtime for every HTTP frame throws that work away.
/// Servers should own one of these per render device/worker for the worker's lifetime.
///
/// Opened volume operator graphs are retained by path as well. The source is assumed immutable
/// while cached; callers which replace a dataset in place must call
/// [`Self::invalidate_dataset`] before drawing it again.
pub struct PersistentFrameRenderer {
    runtime: RunTime,
    volumes: HashMap<VolumeKey, LODVolumeOperator<StaticElementType<f32>>>,
    /// Scalar selections with their per-level constant-brick tables (empty Zarr chunks).
    raw_scalar_volumes: HashMap<VolumeKey, (LODVolumeOperator<DType>, ConstBrickTable)>,
    volume_lru: VecDeque<VolumeKey>,
    max_cached_datasets: usize,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct VolumeKey {
    root: PathBuf,
    selection: Option<ScalarVolumeSelection>,
}

/// Selection of one scalar XYZ volume from an NGFF array with optional channel/time axes.
/// Axis indices refer to the source array before either scalar axis is removed. The remaining
/// axes must be raw Z,Y,X order so Palace and ROZT retain one physical camera convention.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ScalarVolumeSelection {
    /// Caller-owned immutable source identity. A changed revision creates a fresh Palace graph
    /// even when a registry path is reused in place.
    pub source_revision: String,
    pub source_index: u32,
    pub timepoint: u32,
    pub channel_axis: Option<u32>,
    pub time_axis: Option<u32>,
    pub spatial_axes_xyz: [u32; 3],
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ScalarVolumeSource {
    pub root: PathBuf,
    pub selection: ScalarVolumeSelection,
}

/// One immutable categorical label volume ready for Palace's GPU mask compositor.
/// The cache id is process-local and must change whenever any voxel, palette, or static display
/// parameter changes. Large arrays are shared across camera requests rather than copied.
#[derive(Clone, Debug)]
pub struct NativeMaskVolume {
    pub cache_id: u64,
    pub dimensions_xyz: [u32; 3],
    pub occupied_min_xyz: [u32; 3],
    pub occupied_max_xyz: [u32; 3],
    pub scene_zyx_to_voxel_xyz: [[f32; 4]; 3],
    pub palette_indices: Arc<[u32]>,
    /// Packed little-endian RGBA words (R in the low byte).
    pub palette_rgba: Arc<[u32]>,
    pub default_rgba: u32,
    pub shaded: bool,
    pub surface_only: bool,
    pub exclude_volume_boundary: bool,
}

/// One sphere marker after projection by the exact camera used for the volume frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeProjectedMarker {
    pub center_pixel: [f32; 2],
    pub center_distance: f32,
    pub depth_radius: f32,
    pub radius_pixels: f32,
    pub rgba: [u8; 4],
}

/// Immutable physical graph packet. Each 13-word record stores kind/flags, stable id, packed
/// colour/alpha, screen-space radius, and three raw physical ZYX vertices. `cache_id` changes only
/// when geometry or style changes, allowing Palace to retain the source GPU buffer across every
/// camera pose.
#[derive(Clone, Debug)]
pub struct NativeWorldAnnotationPacket {
    pub cache_id: u64,
    pub primitive_count: u32,
    pub words: Arc<[u32]>,
}

fn composite_native_markers(
    colour: palace_core::operators::tensor::FrameOperator,
    base_colour: palace_core::operators::tensor::FrameOperator,
    raycast: palace_core::operators::tensor::FrameOperator,
    markers: &[NativeProjectedMarker],
    has_masks: bool,
) -> Result<palace_core::operators::tensor::FrameOperator, FrameError> {
    if markers.is_empty() {
        return Ok(colour);
    }
    let mut words = Vec::with_capacity(markers.len() * 6);
    for marker in markers {
        words.extend([
            u32::from_le_bytes(marker.rgba),
            marker.center_pixel[0].to_bits(),
            marker.center_pixel[1].to_bits(),
            marker.center_distance.to_bits(),
            marker.depth_radius.to_bits(),
            marker.radius_pixels.to_bits(),
        ]);
    }
    let word_count = u32::try_from(words.len()).map_err(|_| FrameError::InvalidTransfer)?;
    let records =
        TensorOperator::<D1, StaticElementType<u32>>::from_vec([word_count].into(), words)?;
    Ok(
        palace_core::operators::marker_composite::composite_raycast_markers(
            colour,
            base_colour,
            raycast,
            records,
            u32::try_from(markers.len()).map_err(|_| FrameError::InvalidTransfer)?,
            has_masks,
        )?,
    )
}

fn native_mask_operators(
    mask: &NativeMaskVolume,
) -> Result<
    (
        TensorOperator<D3, StaticElementType<u32>>,
        TensorOperator<D1, StaticElementType<u32>>,
        TensorOperator<D1, StaticElementType<u32>>,
    ),
    FrameError,
> {
    if mask.cache_id == 0
        || mask.dimensions_xyz.contains(&0)
        || mask.palette_indices.len()
            != mask
                .dimensions_xyz
                .iter()
                .try_fold(1_usize, |n, value| n.checked_mul(*value as usize))
                .ok_or(FrameError::InvalidTransfer)?
    {
        return Err(FrameError::InvalidTransfer);
    }
    let params = palace_core::operators::mask_composite::MaskCompositeParams {
        dimensions_xyz: mask.dimensions_xyz,
        occupied_min_xyz: mask.occupied_min_xyz,
        occupied_max_xyz: mask.occupied_max_xyz,
        scene_zyx_to_voxel_xyz: mask.scene_zyx_to_voxel_xyz,
        default_rgba: mask.default_rgba,
        shaded: mask.shaded,
        surface_only: mask.surface_only,
        exclude_volume_boundary: mask.exclude_volume_boundary,
    };
    let indices = TensorOperator::<D3, StaticElementType<u32>>::from_arc_with_id(
        [
            mask.dimensions_xyz[2],
            mask.dimensions_xyz[1],
            mask.dimensions_xyz[0],
        ]
        .into(),
        mask.palette_indices.clone(),
        id::Id::hash(&(mask.cache_id, "indices")),
    )?;
    let palette = TensorOperator::<D1, StaticElementType<u32>>::from_arc_with_id(
        [u32::try_from(mask.palette_rgba.len()).map_err(|_| FrameError::InvalidTransfer)?].into(),
        mask.palette_rgba.clone(),
        id::Id::hash(&(mask.cache_id, "palette")),
    )?;
    let parameter_words: Arc<[u32]> = params.words().to_vec().into();
    let parameter_tensor = TensorOperator::<D1, StaticElementType<u32>>::from_arc_with_id(
        [palace_core::operators::mask_composite::MaskCompositeParams::WORDS as u32].into(),
        parameter_words,
        // Placement and surface display can differ between instances which deliberately share
        // one immutable voxel cache id. These 26 words are cheap to hash and prevent a placed
        // instance from reusing another instance's transform or shading flags.
        id::Id::hash(&params.words()),
    )?;
    Ok((indices, palette, parameter_tensor))
}

fn composite_native_scene_overlays(
    raycast: palace_core::operators::tensor::FrameOperator,
    annotations: &[palace_core::gpu::ProjectedAnnotationPrimitive],
    world_annotations: Option<&NativeWorldAnnotationPacket>,
    masks: &[NativeMaskVolume],
    markers: &[NativeProjectedMarker],
    camera: Option<CameraRayBasis>,
    frame_size: FrameSize,
) -> Result<palace_core::operators::tensor::FrameOperator, FrameError> {
    let world_colour = if let Some(packet) = world_annotations.filter(|p| p.primitive_count > 0) {
        let word_count =
            u32::try_from(packet.words.len()).map_err(|_| FrameError::InvalidTransfer)?;
        let records = TensorOperator::<D1, StaticElementType<u32>>::from_arc_with_id(
            [word_count].into(),
            packet.words.clone(),
            id::Id::hash(&(packet.cache_id, "world-annotations")),
        )?;
        let camera = camera.ok_or(FrameError::InvalidCamera {
            orbit_delta: [0; 2],
            zoom: f32::NAN,
        })?;
        palace_core::operators::world_annotation::composite_raycast_world_annotations(
            raycast.clone(),
            records,
            packet.primitive_count,
            palace_core::operators::world_annotation::WorldAnnotationCamera {
                origin_zyx: camera.origin,
                forward_zyx: camera.forward,
                right_zyx: camera.right,
                up_zyx: camera.up,
                focal_scale: camera.focal_scale,
                frame_size: [frame_size.width, frame_size.height],
            },
        )?
    } else {
        raycast.clone()
    };
    let base_colour = palace_core::operators::annotation_composite::composite_raycast_annotations(
        world_colour,
        annotations,
    )?;
    let mut colour = base_colour.clone();
    if !masks.is_empty() {
        let camera = camera.ok_or(FrameError::InvalidCamera {
            orbit_delta: [0; 2],
            zoom: f32::NAN,
        })?;
        let camera = palace_core::operators::mask_composite::MaskCameraBasis {
            origin_zyx: camera.origin,
            forward_zyx: camera.forward,
            right_zyx: camera.right,
            up_zyx: camera.up,
            focal_scale: camera.focal_scale,
            frame_size: [frame_size.width, frame_size.height],
        };
        for (index, mask) in masks.iter().enumerate() {
            let (indices, palette, params) = native_mask_operators(mask)?;
            colour = palace_core::operators::mask_composite::composite_raycast_mask(
                colour,
                raycast.clone(),
                indices,
                palette,
                params,
                camera,
                index == 0,
            )?;
        }
    }
    composite_native_markers(colour, base_colour, raycast, markers, !masks.is_empty())
}

/// Serializable-by-construction scalar-channel display state for callers which cannot move a
/// Palace operator graph across their render-worker boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarTransfer {
    pub window: [f32; 2],
    pub color_srgb: [u8; 3],
    pub opacity: f32,
    pub inverted: bool,
    /// Multiplier on the reference absorption distance. `1` is Palace's native diagonal/256;
    /// larger values let light travel farther through the volume.
    pub opacity_reference_scale: f32,
    pub render_mode: ScalarRenderMode,
    /// Proper rigid placement from the source physical frame into the scene physical frame.
    /// Rows use Palace's native Z,Y,X coordinate order. Keeping placement beside the immutable
    /// scalar selection lets the native graph move the volume without resampling its chunks.
    pub placement: ScalarPlacement,
    /// Optional B-spline displacement registered with [`register_scalar_displacement`].
    pub displacement: Option<ScalarDisplacementKey>,
}

/// Content key of a registered [`RayDisplacement`]. `ScalarTransfer` stays `Copy` and its
/// equality (the render-graph cache authority) changes exactly when the field content changes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ScalarDisplacementKey(u64);

const MAX_REGISTERED_DISPLACEMENTS: usize = 256;

static DISPLACEMENTS: std::sync::Mutex<
    std::collections::VecDeque<(ScalarDisplacementKey, std::sync::Arc<RayDisplacement>)>,
> = std::sync::Mutex::new(std::collections::VecDeque::new());

/// Register a displacement field for use by native scalar transfers. Registering identical
/// content returns the same key; the most recent fields are retained.
pub fn register_scalar_displacement(field: RayDisplacement) -> ScalarDisplacementKey {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for value in field.physical_offset_xyz.iter().chain(std::iter::once(&field.unit_scale)) {
        value.to_bits().hash(&mut hasher);
    }
    field.levels.len().hash(&mut hasher);
    for level in &field.levels {
        level.axes.hash(&mut hasher);
        level.counts.hash(&mut hasher);
        for value in level.origin.iter().chain(&level.spacing).chain(level.coefficients.iter()) {
            value.to_bits().hash(&mut hasher);
        }
    }
    let key = ScalarDisplacementKey(hasher.finish());
    let mut registry = DISPLACEMENTS.lock().unwrap_or_else(|poison| poison.into_inner());
    if let Some(index) = registry.iter().position(|(existing, _)| *existing == key) {
        let entry = registry.remove(index).expect("indexed entry exists");
        registry.push_back(entry);
    } else {
        registry.push_back((key, std::sync::Arc::new(field)));
        while registry.len() > MAX_REGISTERED_DISPLACEMENTS {
            registry.pop_front();
        }
    }
    key
}

/// Per-axis bound on `|D|` in source physical units, in Palace's z, y, x vector order. The cubic
/// B-spline weights are non-negative and sum to at most one (coefficients outside the grid are
/// zero), so `|D_axis| <= unit_scale * sum_levels max_k |c_axis,k|` everywhere.
fn displacement_bound_zyx(field: &RayDisplacement) -> Vector<D3, f32> {
    let mut bound = [0.0_f32; 3];
    for level in &field.levels {
        for (component, axis) in level.axes.iter().enumerate() {
            let max = level
                .coefficients
                .iter()
                .skip(component)
                .step_by(3)
                .fold(0.0_f32, |acc, value| acc.max(value.abs()));
            // `axes` are x = 0, y = 1, z = 2; `Vector<D3>` stores z, y, x.
            bound[2 - (*axis as usize).min(2)] += max * field.unit_scale.abs();
        }
    }
    Vector::<D3, f32>::from(bound)
}

fn registered_displacement(key: ScalarDisplacementKey) -> Option<RayDisplacement> {
    let registry = DISPLACEMENTS.lock().unwrap_or_else(|poison| poison.into_inner());
    registry
        .iter()
        .find(|(existing, _)| *existing == key)
        .map(|(_, field)| field.as_ref().clone())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarPlacement {
    source_to_scene_zyx: [[f32; 4]; 3],
}

impl ScalarPlacement {
    pub const IDENTITY: Self = Self {
        source_to_scene_zyx: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
    };

    /// Construct a proper rigid placement expressed in Palace Z,Y,X order.
    pub fn new(source_to_scene_zyx: [[f32; 4]; 3]) -> Result<Self, FrameError> {
        if source_to_scene_zyx
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
        {
            return Err(FrameError::InvalidPlacement);
        }
        for row in 0..3 {
            for other in 0..3 {
                let dot = (0..3)
                    .map(|column| {
                        source_to_scene_zyx[row][column] * source_to_scene_zyx[other][column]
                    })
                    .sum::<f32>();
                let expected = if row == other { 1.0 } else { 0.0 };
                if (dot - expected).abs() > 2.0e-4 {
                    return Err(FrameError::InvalidPlacement);
                }
            }
        }
        let rows = source_to_scene_zyx;
        let determinant = rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
            - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
            + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]);
        if (determinant - 1.0).abs() > 2.0e-4 {
            return Err(FrameError::InvalidPlacement);
        }
        Ok(Self {
            source_to_scene_zyx,
        })
    }

    fn matrix(self) -> Matrix<D4, f32> {
        // Palace homogeneous vectors are [w,z,y,x], so translation occupies column zero.
        Matrix::from_fn(|row, column| match (row, column) {
            (0, 0) => 1.0,
            (0, _) => 0.0,
            (_, 0) => self.source_to_scene_zyx[row - 1][3],
            _ => self.source_to_scene_zyx[row - 1][column - 1],
        })
    }
}

impl Default for ScalarPlacement {
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ScalarRenderMode {
    #[default]
    Volume,
    Isosurface {
        value: f32,
    },
}

pub struct PersistentRenderResult {
    pub attachments: palace_png::FrameAttachments,
    pub version: palace_core::storage::DataVersionType,
    pub timings: PersistentRenderTimings,
}

pub struct PersistentRefineResult {
    pub version: palace_core::storage::DataVersionType,
    pub timings: PersistentRenderTimings,
}

impl PersistentRefineResult {
    pub fn is_final(&self) -> bool {
        self.version == palace_core::storage::DataVersionType::Final
    }
}

pub use palace_core::runtime::STALL_ERROR_PREFIX;
pub use palace_core::vulkan::DeviceMemoryReport;

/// GPU memory of one device as seen by a [`PersistentFrameRenderer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMemoryState {
    pub device: DeviceMemoryReport,
    pub cache_budget_bytes: u64,
    pub cache_allocated_bytes: u64,
}

/// Work admitted for one interactive Palace pass. A remote server uses a short budget while the
/// camera moves and a longer, still interruptible budget after it settles. Depth is read back
/// only when a consumer actually needs a paired surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProgressiveFramePolicy {
    pub frame_duration: Duration,
    pub read_depth: bool,
    /// Stop at a complete coarse preview. Full refinement is requested separately after motion.
    pub preview_only: bool,
}

impl Default for ProgressiveFramePolicy {
    fn default() -> Self {
        Self {
            frame_duration: Duration::from_millis(10),
            read_depth: true,
            preview_only: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PersistentRenderTimings {
    pub source_ms: f64,
    pub frame_graph_ms: f64,
    /// CPU time constructing immutable overlay operators and binding persistent buffers.
    pub overlay_prepare_ms: f64,
    /// Timestamp-query result from the preceding world-annotation dispatch on this device.
    /// Keeping it one frame behind avoids a GPU/CPU synchronization point in the render loop.
    pub annotation_project_bin_gpu_ms: f64,
    pub annotation_raster_gpu_ms: f64,
    pub annotation_resolve_gpu_ms: f64,
    pub resolve_readback_ms: f64,
    pub source_cache_hit: bool,
}

impl PersistentRenderResult {
    pub fn is_final(&self) -> bool {
        self.version == palace_core::storage::DataVersionType::Final
    }
}

impl ScalarTransfer {
    fn operator(self) -> Result<TransFuncOperator, FrameError> {
        let [minimum, maximum] = self.window;
        if !minimum.is_finite()
            || !maximum.is_finite()
            || maximum <= minimum
            || !self.opacity.is_finite()
            || !(0.0..=1.0).contains(&self.opacity)
            || !self.opacity_reference_scale.is_finite()
            || self.opacity_reference_scale <= 0.0
            || matches!(self.render_mode, ScalarRenderMode::Isosurface { value } if !value.is_finite())
        {
            return Err(FrameError::InvalidTransfer);
        }
        Ok(TransFuncOperator::gen_normalized(
            minimum,
            maximum,
            256,
            |position| {
                let intensity = if self.inverted {
                    1.0 - position
                } else {
                    position
                };
                // Palace corrects this table alpha by `step / (diagonal / 256)`. Adjusting the
                // table's base alpha this way is algebraically equivalent to changing that
                // reference distance by `opacity_reference_scale`, for every marching step.
                let alpha =
                    1.0 - (1.0 - intensity * self.opacity).powf(1.0 / self.opacity_reference_scale);
                Vector::from([
                    self.color_srgb[0],
                    self.color_srgb[1],
                    self.color_srgb[2],
                    (alpha * 255.0).round() as u8,
                ])
            },
        ))
    }

    fn camera_options(self) -> Result<CameraRenderOptions, FrameError> {
        let (render_mode, isosurface_value) = match self.render_mode {
            ScalarRenderMode::Volume => (RenderMode::Volume, 0.0),
            ScalarRenderMode::Isosurface { value } => (RenderMode::Isosurface, value),
        };
        Ok(CameraRenderOptions {
            preview_only: false,
            shading: if render_mode == RenderMode::Isosurface {
                Shading::Phong
            } else {
                Shading::None
            },
            transfer: self.operator()?,
            lod_coarseness: 1.0,
            render_mode,
            isosurface_value,
            isosurface_opacity: self.opacity,
            placement: self.placement,
        })
    }
}

impl PersistentFrameRenderer {
    /// Cumulative physical CPU-to-GPU copies from the persistent Palace runtime. Callers should
    /// snapshot this around a render and attribute the delta to their immutable scene revision.
    pub fn transfer_stats(&self) -> palace_core::vulkan::memory::TransferStats {
        self.runtime.transfer_stats()
    }

    /// Device memory and GPU cache state of every admitted device: the driver's budget/usage
    /// report, this renderer's cache budget and what the cache currently holds.
    pub fn gpu_memory(&self) -> Vec<GpuMemoryState> {
        self.runtime
            .vulkan
            .device_contexts()
            .values()
            .map(|device| GpuMemoryState {
                device: device.memory_report(),
                cache_budget_bytes: device.storage.capacity(),
                cache_allocated_bytes: device.storage.allocated(),
            })
            .collect()
    }

    /// Create a renderer with Palace-managed CPU and GPU storage budgets.
    pub fn new(storage_size: usize, gpu_storage_size: u64) -> Result<Self, FrameError> {
        Self::with_dataset_capacity(storage_size, gpu_storage_size, 32)
    }

    /// Create a renderer whose retained source graphs are bounded independently of Palace's
    /// byte-bounded CPU/GPU stores. Graph eviction does not discard Palace storage eagerly;
    /// storage remains governed by the runtime budgets and may be reused if the source returns.
    pub fn with_dataset_capacity(
        storage_size: usize,
        gpu_storage_size: u64,
        max_cached_datasets: usize,
    ) -> Result<Self, FrameError> {
        Self::with_runtime_config(
            storage_size,
            gpu_storage_size,
            max_cached_datasets,
            Vec::new(),
        )
    }

    /// Create a persistent renderer on an explicit set of Palace Vulkan device indices.
    ///
    /// An empty list retains Palace's library default (all compatible devices). A headless server
    /// normally supplies one index: the operators are scheduled from CPU storage onto the first
    /// admitted device, so initializing additional devices creates unused per-device allocators
    /// rather than accelerating a single interactive frame.
    pub fn with_runtime_config(
        storage_size: usize,
        gpu_storage_size: u64,
        max_cached_datasets: usize,
        devices: Vec<usize>,
    ) -> Result<Self, FrameError> {
        Ok(Self {
            runtime: RunTime::build()
                .devices(devices)
                .finish(storage_size, gpu_storage_size)?,
            volumes: HashMap::new(),
            raw_scalar_volumes: HashMap::new(),
            volume_lru: VecDeque::new(),
            max_cached_datasets: max_cached_datasets.max(1),
        })
    }

    /// Compile and instantiate the camera-independent native scalar pipelines before the first
    /// dataset request. Raycaster LOD count is a push constant, so this one-level procedural
    /// graph warms the same Vulkan pipeline used by arbitrary image pyramids without reading or
    /// pretending to cache any user data.
    pub fn prewarm_native_scalar_pipelines(&mut self) -> Result<(), FrameError> {
        let metadata = VolumeMetaData {
            dimensions: VoxelPosition::fill(16.into()),
            chunk_size: LocalVoxelPosition::fill(16.into()),
        };
        let volume = operators::procedural::ball(metadata, Default::default());
        let size = FrameSize::new(16, 12)?;
        let transfer = ScalarTransfer {
            window: [0.0, 1.0],
            color_srgb: [255, 255, 255],
            opacity: 1.0,
            inverted: false,
            opacity_reference_scale: 1.0,
            render_mode: ScalarRenderMode::Volume,
            placement: ScalarPlacement::IDENTITY,
            displacement: None,
        };
        let frame = render_volume_with_camera_frame_using(
            volume.clone(),
            size,
            CameraControls::default(),
            transfer.camera_options()?,
        )?;
        prewarm_frame(&mut self.runtime, frame)?;

        let mut isosurface = transfer;
        isosurface.render_mode = ScalarRenderMode::Isosurface { value: 0.5 };
        let frame = render_volume_with_camera_frame_using(
            volume.clone(),
            size,
            CameraControls::default(),
            isosurface.camera_options()?,
        )?;
        prewarm_frame(&mut self.runtime, frame)?;

        let frame = render_volumes_with_camera_frame(
            vec![volume.clone(), volume],
            size,
            CameraControls::default(),
            vec![transfer; 2],
        )?;
        prewarm_frame(&mut self.runtime, frame)?;

        // The mask compositor has one data-independent shader variant. Warm it on the same tiny
        // procedural frame so the first user-selected label does not pay shader compilation;
        // unlike eager source conversions, this does not scale with dtype or chunk shape.
        let volume = operators::procedural::ball(metadata, Default::default());
        let raycast = render_volume_with_camera_frame_using(
            volume.clone(),
            size,
            CameraControls::default(),
            transfer.camera_options()?,
        )?;
        let mask = NativeMaskVolume {
            cache_id: u64::MAX,
            dimensions_xyz: [16; 3],
            occupied_min_xyz: [4; 3],
            occupied_max_xyz: [12; 3],
            scene_zyx_to_voxel_xyz: [[0., 0., 1., 0.], [0., 1., 0., 0.], [1., 0., 0., 0.]],
            palette_indices: vec![1; 16 * 16 * 16].into(),
            palette_rgba: vec![u32::from_le_bytes([255, 255, 255, 200])].into(),
            default_rgba: u32::from_le_bytes([255, 255, 255, 200]),
            shaded: true,
            surface_only: true,
            exclude_volume_boundary: false,
        };
        let basis = camera_ray_basis_for_volume(
            volume.fine_metadata(),
            volume.fine_embedding_data(),
            CameraControls::default(),
        )?;
        let colour =
            composite_native_scene_overlays(raycast, &[], None, &[mask], &[], Some(basis), size)?;
        prewarm_frame(&mut self.runtime, colour)?;

        // Point markers use a separate coverage-scaled raster/resolve pair. Warm its generic
        // shader once so opening an object overlay cannot turn the first interaction into a
        // pipeline-compilation pause.
        let volume = operators::procedural::ball(metadata, Default::default());
        let raycast = render_volume_with_camera_frame_using(
            volume,
            size,
            CameraControls::default(),
            transfer.camera_options()?,
        )?;
        let marker = NativeProjectedMarker {
            center_pixel: [8.0, 6.0],
            center_distance: 10.0,
            depth_radius: 1.0,
            radius_pixels: 3.0,
            rgba: [255, 255, 255, 255],
        };
        let colour =
            composite_native_scene_overlays(raycast, &[], None, &[], &[marker], None, size)?;
        prewarm_frame(&mut self.runtime, colour)?;

        // Physical graph annotations have their own projection/raster pair. The packet is
        // immutable across cameras in production; warming it here also validates the native
        // shader before the server begins accepting requests.
        let volume = operators::procedural::ball(metadata, Default::default());
        let raycast = render_volume_with_camera_frame_using(
            volume.clone(),
            size,
            CameraControls::default(),
            transfer.camera_options()?,
        )?;
        let basis = camera_ray_basis_for_volume(
            volume.fine_metadata(),
            volume.fine_embedding_data(),
            CameraControls::default(),
        )?;
        let a = [8.0_f32, 6.0, 6.0];
        let b = [8.0_f32, 10.0, 10.0];
        let packet = NativeWorldAnnotationPacket {
            cache_id: u64::MAX - 1,
            primitive_count: 1,
            words: vec![
                2,
                1,
                u32::from_be_bytes([0, 255, 255, 255]),
                1.0_f32.to_bits(),
                a[0].to_bits(),
                a[1].to_bits(),
                a[2].to_bits(),
                b[0].to_bits(),
                b[1].to_bits(),
                b[2].to_bits(),
                b[0].to_bits(),
                b[1].to_bits(),
                b[2].to_bits(),
            ]
            .into(),
        };
        let colour = composite_native_scene_overlays(
            raycast,
            &[],
            Some(&packet),
            &[],
            &[],
            Some(basis),
            size,
        )?;
        prewarm_frame(&mut self.runtime, colour)?;

        // Selected NGFF volumes are sampled in their native scalar type. Raycaster shader
        // identity includes that type but not source dimensions or chunk shape, so tiny in-memory
        // tensors compile the useful variants without loading or allocating production bricks.
        // This is intentionally different from prewarming the old integer-to-f32 JIT conversion,
        // whose identity includes the exact brick element count and cannot be covered generally.
        macro_rules! prewarm_native_type {
            ($element:ty, $value:expr) => {{
                let side = 8_u32;
                let volume = TensorOperator::<D3, StaticElementType<$element>>::from_vec(
                    VoxelPosition::fill(side.into()),
                    vec![$value; (side * side * side) as usize],
                )?
                .embedded(Default::default())
                .single_level_lod();
                let frame = render_volume_with_camera_frame_using(
                    volume.clone(),
                    size,
                    CameraControls::default(),
                    transfer.camera_options()?,
                )?;
                prewarm_frame(&mut self.runtime, frame)?;
                let frame = render_volumes_with_camera_frame(
                    vec![volume.clone(), volume],
                    size,
                    CameraControls::default(),
                    vec![transfer; 2],
                )?;
                prewarm_frame(&mut self.runtime, frame)?;
            }};
        }
        prewarm_native_type!(u8, 1_u8);
        prewarm_native_type!(u16, 1_u16);
        prewarm_native_type!(u32, 1_u32);
        Ok(())
    }

    /// Render one local dataset while retaining Palace runtime and source state for later frames.
    pub fn render_local_zarr_with_camera_attachments(
        &mut self,
        root: impl AsRef<Path>,
        frame_size: FrameSize,
        controls: CameraControls,
    ) -> Result<palace_png::FrameAttachments, FrameError> {
        self.render_local_zarr_with_camera_attachments_using(
            root,
            frame_size,
            controls,
            CameraRenderOptions::default(),
        )
    }

    /// The persistent equivalent of
    /// [`render_local_zarr_with_camera_attachments_using`].
    pub fn render_local_zarr_with_camera_attachments_using(
        &mut self,
        root: impl AsRef<Path>,
        frame_size: FrameSize,
        controls: CameraControls,
        options: CameraRenderOptions,
    ) -> Result<palace_png::FrameAttachments, FrameError> {
        Ok(self
            .render_local_zarr_with_camera_attachments_using_versioned(
                root, frame_size, controls, options,
            )?
            .attachments)
    }

    pub fn render_local_zarr_with_camera_attachments_using_versioned(
        &mut self,
        root: impl AsRef<Path>,
        frame_size: FrameSize,
        controls: CameraControls,
        options: CameraRenderOptions,
    ) -> Result<PersistentRenderResult, FrameError> {
        self.render_local_zarr_with_selection_versioned(root, None, frame_size, controls, options)
    }

    fn render_local_zarr_with_selection_versioned(
        &mut self,
        root: impl AsRef<Path>,
        selection: Option<ScalarVolumeSelection>,
        frame_size: FrameSize,
        controls: CameraControls,
        options: CameraRenderOptions,
    ) -> Result<PersistentRenderResult, FrameError> {
        self.render_local_zarr_with_selection_versioned_using(
            root,
            selection,
            frame_size,
            controls,
            options,
            ProgressiveFramePolicy::default(),
        )
    }

    fn render_local_zarr_with_selection_versioned_using(
        &mut self,
        root: impl AsRef<Path>,
        selection: Option<ScalarVolumeSelection>,
        frame_size: FrameSize,
        controls: CameraControls,
        options: CameraRenderOptions,
        policy: ProgressiveFramePolicy,
    ) -> Result<PersistentRenderResult, FrameError> {
        let (frame, timings) = self.local_zarr_frame(
            root,
            selection,
            frame_size,
            controls,
            CameraRenderOptions {
                preview_only: policy.preview_only,
                ..options
            },
        )?;
        let deadline = Deadline::for_frame_duration(Instant::now(), policy.frame_duration);
        let mut rendered = render_frame_attachments_with_runtime_versioned(
            &mut self.runtime,
            frame,
            Some(deadline),
            policy.read_depth,
        )?;
        rendered.timings.source_ms = timings.source_ms;
        rendered.timings.frame_graph_ms = timings.frame_graph_ms;
        rendered.timings.source_cache_hit = timings.source_cache_hit;
        Ok(rendered)
    }

    fn local_zarr_frame(
        &mut self,
        root: impl AsRef<Path>,
        selection: Option<ScalarVolumeSelection>,
        frame_size: FrameSize,
        controls: CameraControls,
        options: CameraRenderOptions,
    ) -> Result<
        (
            palace_core::operators::tensor::FrameOperator,
            PersistentRenderTimings,
        ),
        FrameError,
    > {
        if let Some(selection) = selection {
            let source_started = Instant::now();
            let ((volume, _), hit) = self.cached_raw_scalar_volume(root.as_ref(), selection)?;
            let source_ms = source_started.elapsed().as_secs_f64() * 1_000.0;
            let frame_started = Instant::now();
            let frame = render_dynamic_volume_with_camera_frame_using(
                volume, frame_size, controls, options,
            )?;
            let frame_graph_ms = frame_started.elapsed().as_secs_f64() * 1_000.0;
            return Ok((
                frame,
                PersistentRenderTimings {
                    source_ms,
                    frame_graph_ms,
                    source_cache_hit: hit,
                    ..PersistentRenderTimings::default()
                },
            ));
        }
        let source_started = Instant::now();
        let (volume, source_cache_hit) = self.cached_volume(root.as_ref(), None)?;
        let source_ms = source_started.elapsed().as_secs_f64() * 1_000.0;
        let frame_started = Instant::now();
        let frame = render_volume_with_camera_frame_using(volume, frame_size, controls, options)?;
        let frame_graph_ms = frame_started.elapsed().as_secs_f64() * 1_000.0;
        Ok((
            frame,
            PersistentRenderTimings {
                source_ms,
                frame_graph_ms,
                source_cache_hit,
                ..PersistentRenderTimings::default()
            },
        ))
    }

    fn cached_raw_scalar_volume(
        &mut self,
        root: &Path,
        selection: ScalarVolumeSelection,
    ) -> Result<((LODVolumeOperator<DType>, ConstBrickTable), bool), FrameError> {
        let key = VolumeKey {
            root: root.to_path_buf(),
            selection: Some(selection),
        };
        let source_cache_hit = self.raw_scalar_volumes.contains_key(&key);
        let volume = match self.raw_scalar_volumes.get(&key) {
            Some(volume) => {
                let volume = volume.clone();
                self.touch_volume(&key);
                volume
            }
            None => {
                let selection = key
                    .selection
                    .as_ref()
                    .expect("raw scalar cache keys always carry a selection");
                let volume = load_local_zarr_scalar_volume_raw_with_tables(&key.root, selection)?;
                while self.volumes.len() + self.raw_scalar_volumes.len() >= self.max_cached_datasets
                {
                    let Some(oldest) = self.volume_lru.pop_front() else {
                        break;
                    };
                    self.volumes.remove(&oldest);
                    self.raw_scalar_volumes.remove(&oldest);
                }
                self.raw_scalar_volumes.insert(key.clone(), volume.clone());
                self.volume_lru.push_back(key);
                volume
            }
        };
        Ok((volume, source_cache_hit))
    }

    fn cached_volume(
        &mut self,
        root: &Path,
        selection: Option<ScalarVolumeSelection>,
    ) -> Result<(LODVolumeOperator<StaticElementType<f32>>, bool), FrameError> {
        let key = VolumeKey {
            root: root.to_path_buf(),
            selection,
        };
        let source_cache_hit = self.volumes.contains_key(&key);
        let volume = match self.volumes.get(&key) {
            Some(volume) => {
                let volume = volume.clone();
                self.touch_volume(&key);
                volume
            }
            None => {
                let volume = match key.selection.as_ref() {
                    Some(selection) => load_local_zarr_scalar_volume(&key.root, selection)?,
                    None => load_local_zarr_volume(&key.root)?,
                };
                while self.volumes.len() + self.raw_scalar_volumes.len() >= self.max_cached_datasets
                {
                    let Some(oldest) = self.volume_lru.pop_front() else {
                        break;
                    };
                    self.volumes.remove(&oldest);
                    self.raw_scalar_volumes.remove(&oldest);
                }
                self.volumes.insert(key.clone(), volume.clone());
                self.volume_lru.push_back(key);
                volume
            }
        };
        Ok((volume, source_cache_hit))
    }

    fn local_zarr_multi_channel_frame(
        &mut self,
        sources: Vec<ScalarVolumeSource>,
        frame_size: FrameSize,
        controls: CameraControls,
        transfers: Vec<ScalarTransfer>,
        preview_only: bool,
    ) -> Result<
        (
            palace_core::operators::tensor::FrameOperator,
            PersistentRenderTimings,
        ),
        FrameError,
    > {
        // A single source uses this placed-scene path only when it carries a displacement.
        let displaced_single =
            sources.len() == 1 && transfers.first().is_some_and(|t| t.displacement.is_some());
        if !((2..=palace_core::operators::raycaster::MAX_RAYCAST_CHANNELS).contains(&sources.len())
            || displaced_single)
            || sources.len() != transfers.len()
            || transfers
                .iter()
                .any(|transfer| transfer.render_mode != ScalarRenderMode::Volume)
        {
            return Err(FrameError::InvalidTransfer);
        }
        let source_started = Instant::now();
        // Every source of one frame must stay cached while the frame is built; a smaller
        // dataset bound would reopen (and re-list) sources of the same scene on every frame.
        self.max_cached_datasets = self.max_cached_datasets.max(sources.len());
        let mut volumes = Vec::with_capacity(sources.len());
        let mut tables = Vec::with_capacity(sources.len());
        let mut all_hit = true;
        for source in sources {
            let ((volume, table), hit) =
                self.cached_raw_scalar_volume(&source.root, source.selection)?;
            volumes.push(volume);
            tables.push(table);
            all_hit &= hit;
        }
        let source_ms = source_started.elapsed().as_secs_f64() * 1_000.0;
        let frame_started = Instant::now();
        let frame = render_dynamic_volumes_with_camera_frame(
            volumes,
            tables,
            frame_size,
            controls,
            transfers,
            preview_only,
        )?;
        Ok((
            frame,
            PersistentRenderTimings {
                source_ms,
                frame_graph_ms: frame_started.elapsed().as_secs_f64() * 1_000.0,
                source_cache_hit: all_hit,
                ..PersistentRenderTimings::default()
            },
        ))
    }

    /// Render a scalar volume using the caller's display LUT while preserving Palace's native
    /// progressive LOD and runtime caches. Volume shading is disabled: this is the semantic match
    /// for ROZT's ordinary composited image channels, not its separately shaded label surfaces.
    pub fn render_local_zarr_scalar_channel(
        &mut self,
        root: impl AsRef<Path>,
        frame_size: FrameSize,
        controls: CameraControls,
        transfer: ScalarTransfer,
    ) -> Result<palace_png::FrameAttachments, FrameError> {
        Ok(self
            .render_local_zarr_scalar_channel_versioned(root, frame_size, controls, transfer)?
            .attachments)
    }

    pub fn render_local_zarr_scalar_channel_versioned(
        &mut self,
        root: impl AsRef<Path>,
        frame_size: FrameSize,
        controls: CameraControls,
        transfer: ScalarTransfer,
    ) -> Result<PersistentRenderResult, FrameError> {
        self.render_local_zarr_with_selection_versioned(
            root,
            None,
            frame_size,
            controls,
            transfer.camera_options()?,
        )
    }

    pub fn render_local_zarr_scalar_selection_versioned(
        &mut self,
        root: impl AsRef<Path>,
        selection: ScalarVolumeSelection,
        frame_size: FrameSize,
        controls: CameraControls,
        transfer: ScalarTransfer,
    ) -> Result<PersistentRenderResult, FrameError> {
        self.render_local_zarr_with_selection_versioned(
            root,
            Some(selection),
            frame_size,
            controls,
            transfer.camera_options()?,
        )
    }

    pub fn render_local_zarr_scalar_selection_versioned_using(
        &mut self,
        root: impl AsRef<Path>,
        selection: ScalarVolumeSelection,
        frame_size: FrameSize,
        controls: CameraControls,
        transfer: ScalarTransfer,
        policy: ProgressiveFramePolicy,
    ) -> Result<PersistentRenderResult, FrameError> {
        self.render_local_zarr_with_selection_versioned_using(
            root,
            Some(selection),
            frame_size,
            controls,
            transfer.camera_options()?,
            policy,
        )
    }

    /// Render projected vector annotations in Palace's Vulkan graph before frame rechunk/readback.
    /// The annotation pass consumes the raycaster's private GPU depth buffers directly; callers
    /// need CPU depth only for an explicit sidecar or for overlay kinds not represented here.
    pub fn render_local_zarr_scalar_selection_with_annotations_versioned_using(
        &mut self,
        root: impl AsRef<Path>,
        selection: ScalarVolumeSelection,
        frame_size: FrameSize,
        controls: CameraControls,
        transfer: ScalarTransfer,
        annotations: &[palace_core::gpu::ProjectedAnnotationPrimitive],
        world_annotations: Option<&NativeWorldAnnotationPacket>,
        masks: &[NativeMaskVolume],
        markers: &[NativeProjectedMarker],
        mask_camera: Option<CameraRayBasis>,
        policy: ProgressiveFramePolicy,
    ) -> Result<PersistentRenderResult, FrameError> {
        let (raycast, mut timings) = self.local_zarr_frame(
            root,
            Some(selection),
            frame_size,
            controls,
            CameraRenderOptions {
                preview_only: policy.preview_only,
                ..transfer.camera_options()?
            },
        )?;
        let overlay_started = Instant::now();
        let colour = composite_native_scene_overlays(
            raycast.clone(),
            annotations,
            world_annotations,
            masks,
            markers,
            mask_camera,
            frame_size,
        )?;
        timings.overlay_prepare_ms = overlay_started.elapsed().as_secs_f64() * 1_000.0;
        let deadline = Deadline::for_frame_duration(Instant::now(), policy.frame_duration);
        let mut rendered = render_frame_pair_with_runtime_versioned(
            &mut self.runtime,
            colour,
            raycast,
            Some(deadline),
            policy.read_depth,
        )?;
        rendered.timings.source_ms = timings.source_ms;
        rendered.timings.frame_graph_ms = timings.frame_graph_ms;
        rendered.timings.source_cache_hit = timings.source_cache_hit;
        rendered.timings.overlay_prepare_ms = timings.overlay_prepare_ms;
        if world_annotations.is_some_and(|packet| packet.primitive_count > 0) {
            let gpu = palace_core::operators::world_annotation::latest_gpu_timings();
            rendered.timings.annotation_project_bin_gpu_ms = gpu.project_bin_ms;
            rendered.timings.annotation_raster_gpu_ms = gpu.raster_ms;
            rendered.timings.annotation_resolve_gpu_ms = gpu.resolve_ms;
        }
        Ok(rendered)
    }

    pub fn render_local_zarr_two_scalar_selections_versioned_using(
        &mut self,
        sources: [ScalarVolumeSource; 2],
        frame_size: FrameSize,
        controls: CameraControls,
        transfers: [ScalarTransfer; 2],
        annotations: &[palace_core::gpu::ProjectedAnnotationPrimitive],
        world_annotations: Option<&NativeWorldAnnotationPacket>,
        masks: &[NativeMaskVolume],
        markers: &[NativeProjectedMarker],
        mask_camera: Option<CameraRayBasis>,
        policy: ProgressiveFramePolicy,
    ) -> Result<PersistentRenderResult, FrameError> {
        self.render_local_zarr_multi_scalar_selections_versioned_using(
            sources.into(),
            frame_size,
            controls,
            transfers.into(),
            annotations,
            world_annotations,
            masks,
            markers,
            mask_camera,
            policy,
        )
    }

    pub fn render_local_zarr_multi_scalar_selections_versioned_using(
        &mut self,
        sources: Vec<ScalarVolumeSource>,
        frame_size: FrameSize,
        controls: CameraControls,
        transfers: Vec<ScalarTransfer>,
        annotations: &[palace_core::gpu::ProjectedAnnotationPrimitive],
        world_annotations: Option<&NativeWorldAnnotationPacket>,
        masks: &[NativeMaskVolume],
        markers: &[NativeProjectedMarker],
        mask_camera: Option<CameraRayBasis>,
        policy: ProgressiveFramePolicy,
    ) -> Result<PersistentRenderResult, FrameError> {
        let (raycast, mut timings) = self.local_zarr_multi_channel_frame(
            sources,
            frame_size,
            controls,
            transfers,
            policy.preview_only,
        )?;
        let deadline = Deadline::for_frame_duration(Instant::now(), policy.frame_duration);
        let mut rendered = if annotations.is_empty()
            && world_annotations.is_none_or(|packet| packet.primitive_count == 0)
            && masks.is_empty()
            && markers.is_empty()
        {
            render_frame_attachments_with_runtime_versioned(
                &mut self.runtime,
                raycast,
                Some(deadline),
                policy.read_depth,
            )?
        } else {
            let overlay_started = Instant::now();
            let colour = composite_native_scene_overlays(
                raycast.clone(),
                annotations,
                world_annotations,
                masks,
                markers,
                mask_camera,
                frame_size,
            )?;
            timings.overlay_prepare_ms = overlay_started.elapsed().as_secs_f64() * 1_000.0;
            render_frame_pair_with_runtime_versioned(
                &mut self.runtime,
                colour,
                raycast,
                Some(deadline),
                policy.read_depth,
            )?
        };
        rendered.timings = PersistentRenderTimings {
            resolve_readback_ms: rendered.timings.resolve_readback_ms,
            ..timings
        };
        if world_annotations.is_some_and(|packet| packet.primitive_count > 0) {
            let gpu = palace_core::operators::world_annotation::latest_gpu_timings();
            rendered.timings.annotation_project_bin_gpu_ms = gpu.project_bin_ms;
            rendered.timings.annotation_raster_gpu_ms = gpu.raster_ms;
            rendered.timings.annotation_resolve_gpu_ms = gpu.resolve_ms;
        }
        Ok(rendered)
    }

    pub fn refine_local_zarr_two_scalar_selections_versioned(
        &mut self,
        sources: [ScalarVolumeSource; 2],
        frame_size: FrameSize,
        controls: CameraControls,
        transfers: [ScalarTransfer; 2],
        frame_duration: Duration,
    ) -> Result<PersistentRefineResult, FrameError> {
        self.refine_local_zarr_multi_scalar_selections_versioned(
            sources.into(),
            frame_size,
            controls,
            transfers.into(),
            frame_duration,
        )
    }

    pub fn refine_local_zarr_multi_scalar_selections_versioned(
        &mut self,
        sources: Vec<ScalarVolumeSource>,
        frame_size: FrameSize,
        controls: CameraControls,
        transfers: Vec<ScalarTransfer>,
        frame_duration: Duration,
    ) -> Result<PersistentRefineResult, FrameError> {
        let (frame, mut timings) =
            self.local_zarr_multi_channel_frame(sources, frame_size, controls, transfers, false)?;
        let deadline = Deadline::for_frame_duration(Instant::now(), frame_duration);
        let resolve_started = Instant::now();
        let version = resolve_frame_gpu_with_runtime(&mut self.runtime, frame, Some(deadline))?;
        timings.resolve_readback_ms = resolve_started.elapsed().as_secs_f64() * 1_000.0;
        Ok(PersistentRefineResult { version, timings })
    }

    /// Advance one bounded Palace pass without copying colour or depth back to the CPU.
    pub fn refine_local_zarr_scalar_selection_versioned(
        &mut self,
        root: impl AsRef<Path>,
        selection: ScalarVolumeSelection,
        frame_size: FrameSize,
        controls: CameraControls,
        transfer: ScalarTransfer,
        frame_duration: Duration,
    ) -> Result<PersistentRefineResult, FrameError> {
        let (frame, mut timings) = self.local_zarr_frame(
            root,
            Some(selection),
            frame_size,
            controls,
            transfer.camera_options()?,
        )?;
        let deadline = Deadline::for_frame_duration(Instant::now(), frame_duration);
        let resolve_started = Instant::now();
        let version = resolve_frame_gpu_with_runtime(&mut self.runtime, frame, Some(deadline))?;
        timings.resolve_readback_ms = resolve_started.elapsed().as_secs_f64() * 1_000.0;
        Ok(PersistentRefineResult { version, timings })
    }

    /// Forget an operator graph after its backing dataset has changed.
    pub fn invalidate_dataset(&mut self, root: impl AsRef<Path>) -> bool {
        let root = root.as_ref();
        self.volume_lru.retain(|candidate| candidate.root != root);
        let before = self.volumes.len() + self.raw_scalar_volumes.len();
        self.volumes.retain(|key, _| key.root != root);
        self.raw_scalar_volumes.retain(|key, _| key.root != root);
        self.volumes.len() + self.raw_scalar_volumes.len() != before
    }

    pub fn cached_dataset_count(&self) -> usize {
        self.volumes.len() + self.raw_scalar_volumes.len()
    }

    fn touch_volume(&mut self, key: &VolumeKey) {
        self.volume_lru.retain(|candidate| candidate != key);
        self.volume_lru.push_back(key.clone());
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FrameSize {
    pub width: u32,
    pub height: u32,
}

impl FrameSize {
    pub fn new(width: u32, height: u32) -> Result<Self, FrameError> {
        if width == 0 || height == 0 {
            return Err(FrameError::InvalidSize { width, height });
        }
        Ok(Self { width, height })
    }
}

/// Bound of `CameraControls::focus_xyz`, in reference-volume extents.
pub const MAX_NORMALIZED_FOCUS: f32 = 1000.0;

/// User-controlled orientation and zoom applied to Palace's fitted volume camera.
///
/// The 3D pane sends a unit quaternion in physical XYZ so each drag can rotate around the
/// current screen axes. Older clients may still send cumulative integer turntable drags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraControls {
    pub orbit_delta: [i32; 2],
    pub zoom: f32,
    /// Orbit target as normalized physical XYZ coordinates of the reference volume (0..1 spans
    /// it). Placed layers can lie well outside the reference volume, so any finite value within
    /// `MAX_NORMALIZED_FOCUS` extents is accepted. Omitted controls retain the fitted volume centre.
    pub focus_xyz: Option<[f32; 3]>,
    /// A unit XYZW quaternion rotating the fitted camera in physical XYZ. When present it
    /// supersedes the legacy turntable drag and allows camera-local rotations at every angle.
    pub orientation: Option<[f32; 4]>,
}

/// A normalized Palace-local camera ray for one top-left image pixel.
///
/// Coordinates are in Palace's raw array-axis order (for example `[z, y, x]` for a conventional
/// OME-Zarr volume), not reordered display coordinates. Callers that persist annotations in a
/// different physical coordinate system must apply their dataset transform before comparing this
/// ray against annotation geometry or the paired first-opacity distance attachment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraRay {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
}

/// The fitted perspective camera before per-pixel directions are expanded. All vectors use the
/// volume's raw axis order; a client can send these few words instead of a ray for every pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraRayBasis {
    pub origin: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub focal_scale: f32,
}

/// A Palace-local point projected by the same fitted perspective camera used for a frame.
/// `ray_distance` is the distance along the unit camera ray, directly comparable with the
/// raycaster's first-opacity attachment. Points behind the camera return `None` instead of
/// being clamped onto an unrelated screen edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraProjection {
    pub pixel: [f32; 2],
    pub ray_distance: f32,
}

impl Default for CameraControls {
    fn default() -> Self {
        Self {
            orbit_delta: [0, 0],
            zoom: 1.0,
            focus_xyz: None,
            orientation: None,
        }
    }
}

impl CameraControls {
    /// Validates untrusted UI or network controls before they are admitted to a render queue.
    ///
    /// Keeping this public lets frame servers reject malformed requests as client errors instead
    /// of discovering them only after a non-cancellable Palace job has started.
    pub fn validate(self) -> Result<Self, FrameError> {
        const MAX_ORBIT_DELTA: i32 = 10_000;
        const MIN_ZOOM: f32 = 0.02;
        if !self.zoom.is_finite()
            || self.zoom < MIN_ZOOM
            || self
                .orbit_delta
                .iter()
                .any(|delta| delta.unsigned_abs() > MAX_ORBIT_DELTA as u32)
            || self.orientation.is_some_and(|quaternion| {
                let length_squared: f32 = quaternion.iter().map(|value| value * value).sum();
                quaternion.iter().any(|value| !value.is_finite())
                    || !length_squared.is_finite()
                    || !(0.99..=1.01).contains(&length_squared)
            })
            || self.focus_xyz.is_some_and(|focus| {
                focus.iter().any(|value| {
                    !value.is_finite()
                        || !(-MAX_NORMALIZED_FOCUS..=MAX_NORMALIZED_FOCUS).contains(value)
                })
            })
        {
            return Err(FrameError::InvalidCamera {
                orbit_delta: self.orbit_delta,
                zoom: self.zoom,
            });
        }
        Ok(self)
    }
}

#[derive(Debug)]
pub enum FrameError {
    InvalidSize {
        width: u32,
        height: u32,
    },
    InvalidPixel {
        x: u32,
        y: u32,
        frame_size: FrameSize,
    },
    InvalidCamera {
        orbit_delta: [i32; 2],
        zoom: f32,
    },
    InvalidTransfer,
    InvalidPlacement,
    InvalidSelection(String),
    Palace(palace_core::Error),
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSize { width, height } => {
                write!(
                    formatter,
                    "frame size must be non-zero, got {width}×{height}"
                )
            }
            Self::InvalidPixel { x, y, frame_size } => write!(
                formatter,
                "pixel {x},{y} is outside the {}×{} frame",
                frame_size.width, frame_size.height
            ),
            Self::InvalidCamera { orbit_delta, zoom } => write!(
                formatter,
                "camera controls must use a finite zoom of at least 0.02 and orbit deltas within ±10000, got orbit={orbit_delta:?}, zoom={zoom}"
            ),
            Self::InvalidTransfer => write!(
                formatter,
                "scalar transfer requires a finite increasing window and opacity in 0..=1"
            ),
            Self::InvalidPlacement => write!(
                formatter,
                "scalar placement must be a finite proper rigid transform"
            ),
            Self::InvalidSelection(message) => {
                write!(formatter, "invalid scalar volume selection: {message}")
            }
            Self::Palace(error) => write!(formatter, "Palace frame rendering failed: {error}"),
        }
    }
}

impl std::error::Error for FrameError {}

impl From<palace_core::Error> for FrameError {
    fn from(value: palace_core::Error) -> Self {
        Self::Palace(value)
    }
}

/// Render a deterministic in-memory ball. This is a transport smoke input, not a data source.
pub fn render_synthetic_png(
    volume_size: u32,
    frame_size: FrameSize,
) -> Result<Vec<u8>, FrameError> {
    let metadata = VolumeMetaData {
        dimensions: VoxelPosition::fill(volume_size.into()),
        chunk_size: LocalVoxelPosition::fill(32.into()),
    };
    render_volume_png(
        operators::procedural::ball(metadata, Default::default()),
        frame_size,
    )
}

/// Render the deterministic smoke volume through the same CPU readback path, before PNG
/// encoding. This gives frame transports a colour payload they can encode or stream themselves.
pub fn render_synthetic_rgba(
    volume_size: u32,
    frame_size: FrameSize,
) -> Result<palace_png::RgbaFrame, FrameError> {
    Ok(render_synthetic_attachments(volume_size, frame_size)?
        .into_parts()
        .0)
}

/// Render the deterministic smoke volume through the complete frame-attachment boundary.
///
/// Palace emits a ray-distance surface only when its progressive paired cache is complete and
/// validates at readback. Returning an explicit optional transport value keeps downstream
/// callers ready without inventing depth from colour pixels or incomplete renderer state.
pub fn render_synthetic_attachments(
    volume_size: u32,
    frame_size: FrameSize,
) -> Result<palace_png::FrameAttachments, FrameError> {
    let metadata = VolumeMetaData {
        dimensions: VoxelPosition::fill(volume_size.into()),
        chunk_size: LocalVoxelPosition::fill(32.into()),
    };
    render_volume_attachments(
        operators::procedural::ball(metadata, Default::default()),
        frame_size,
    )
}

/// Render the three anatomical planes of the deterministic smoke volume through Palace's
/// sliceviewer. Their order is XY, XZ, then YZ.
pub fn render_synthetic_orthogonal_png(
    volume_size: u32,
    frame_size: FrameSize,
) -> Result<[Vec<u8>; 3], FrameError> {
    render_synthetic_orthogonal_at_png(volume_size, frame_size, [volume_size / 2; 3])
}

/// Render the three anatomical planes of the deterministic smoke volume as CPU-resident RGBA.
pub fn render_synthetic_orthogonal_rgba(
    volume_size: u32,
    frame_size: FrameSize,
) -> Result<[palace_png::RgbaFrame; 3], FrameError> {
    render_synthetic_orthogonal_at_rgba(volume_size, frame_size, [volume_size / 2; 3])
}

/// As [`render_synthetic_orthogonal_png`], but at a caller-selected voxel crosshair.
pub fn render_synthetic_orthogonal_at_png(
    volume_size: u32,
    frame_size: FrameSize,
    crosshair: [u32; 3],
) -> Result<[Vec<u8>; 3], FrameError> {
    let metadata = VolumeMetaData {
        dimensions: VoxelPosition::fill(volume_size.into()),
        chunk_size: LocalVoxelPosition::fill(32.into()),
    };
    render_orthogonal_png(
        operators::procedural::ball(metadata, Default::default()),
        frame_size,
        crosshair,
    )
}

/// As [`render_synthetic_orthogonal_rgba`], but at a caller-selected voxel crosshair.
pub fn render_synthetic_orthogonal_at_rgba(
    volume_size: u32,
    frame_size: FrameSize,
    crosshair: [u32; 3],
) -> Result<[palace_png::RgbaFrame; 3], FrameError> {
    let metadata = VolumeMetaData {
        dimensions: VoxelPosition::fill(volume_size.into()),
        chunk_size: LocalVoxelPosition::fill(32.into()),
    };
    render_orthogonal_rgba(
        operators::procedural::ball(metadata, Default::default()),
        frame_size,
        crosshair,
    )
}

/// Deterministic linked-pane fixture using Palace's red ramp. This is intentionally exposed for
/// portable-renderer comparison tests: unlike the grey fixture it proves colour and opacity
/// transfer semantics as well as coordinate order.
pub fn render_synthetic_orthogonal_red_ramp_at_rgba(
    volume_size: u32,
    frame_size: FrameSize,
    crosshair: [u32; 3],
) -> Result<[palace_png::RgbaFrame; 3], FrameError> {
    let metadata = VolumeMetaData {
        dimensions: VoxelPosition::fill(volume_size.into()),
        chunk_size: LocalVoxelPosition::fill(32.into()),
    };
    render_orthogonal_rgba_with_transfer(
        operators::procedural::ball(metadata, Default::default()),
        frame_size,
        crosshair,
        TransFuncOperator::red_ramp(0.0, 1.0),
    )
}

/// Render three centre planes of an authorized local Palace Zarr source.
pub fn render_local_zarr_orthogonal_png(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
) -> Result<[Vec<u8>; 3], FrameError> {
    let volume = load_local_zarr_volume(root)?;
    let crosshair = std::array::from_fn(|dim| volume.fine_metadata().dimensions[dim].raw / 2);
    render_orthogonal_png(volume, frame_size, crosshair)
}

/// Render three centre planes of an authorized local Palace Zarr source as CPU-resident RGBA.
pub fn render_local_zarr_orthogonal_rgba(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
) -> Result<[palace_png::RgbaFrame; 3], FrameError> {
    let volume = load_local_zarr_volume(root)?;
    let crosshair = std::array::from_fn(|dim| volume.fine_metadata().dimensions[dim].raw / 2);
    render_orthogonal_rgba(volume, frame_size, crosshair)
}

/// Render three planes of an authorized local Zarr source at a caller-selected voxel crosshair.
pub fn render_local_zarr_orthogonal_at_png(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
    crosshair: [u32; 3],
) -> Result<[Vec<u8>; 3], FrameError> {
    render_orthogonal_png(load_local_zarr_volume(root)?, frame_size, crosshair)
}

/// Render three local Zarr planes at a caller-selected voxel crosshair as CPU-resident RGBA.
pub fn render_local_zarr_orthogonal_at_rgba(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
    crosshair: [u32; 3],
) -> Result<[palace_png::RgbaFrame; 3], FrameError> {
    render_orthogonal_rgba(load_local_zarr_volume(root)?, frame_size, crosshair)
}

fn render_orthogonal_png(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
    crosshair: [u32; 3],
) -> Result<[Vec<u8>; 3], FrameError> {
    Ok(render_orthogonal_rgba(volume, frame_size, crosshair)?
        .map(|frame| palace_png::encode_rgba(&frame)))
}

fn render_orthogonal_rgba(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
    crosshair: [u32; 3],
) -> Result<[palace_png::RgbaFrame; 3], FrameError> {
    render_orthogonal_rgba_with_transfer(
        volume,
        frame_size,
        crosshair,
        TransFuncOperator::grey_ramp(0.0, 1.0),
    )
}

fn render_orthogonal_rgba_with_transfer(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
    crosshair: [u32; 3],
    transfer: TransFuncOperator,
) -> Result<[palace_png::RgbaFrame; 3], FrameError> {
    let image_metadata = ImageMetaData {
        dimensions: [frame_size.height, frame_size.width].into(),
        chunk_size: Vector::fill(512.into()),
    };
    let mut frames = Vec::with_capacity(3);
    for dim in 0..3 {
        let selected_slice = crosshair[dim]
            .min(volume.fine_metadata().dimensions[dim].raw - 1)
            .into();
        let projection = slice_projection_mat(
            dim,
            volume.fine_metadata(),
            volume.fine_embedding_data(),
            image_metadata.dimensions,
            selected_slice,
            Vector::fill(0.0),
            1.0,
        );
        let frame = render_slice(
            volume.clone(),
            image_metadata.into(),
            projection,
            None,
            transfer.clone(),
            RenderConfig2D::default(),
        )?;
        frames.push(render_frame_rgba(frame)?);
    }
    frames
        .try_into()
        .map_err(|_| FrameError::Palace("orthogonal slice count was not three".into()))
}

/// Render a local Palace-supported Zarr source. The caller must authorize `root` before calling
/// this function; this crate deliberately has no path or remote-source policy.
pub fn render_local_zarr_png(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
) -> Result<Vec<u8>, FrameError> {
    render_volume_png(load_local_zarr_volume(root)?, frame_size)
}

/// Render an authorized local Zarr source to CPU-resident RGBA instead of encoding PNG.
pub fn render_local_zarr_rgba(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
) -> Result<palace_png::RgbaFrame, FrameError> {
    Ok(render_local_zarr_attachments(root, frame_size)?
        .into_parts()
        .0)
}

/// Render an authorized local Zarr source through the complete frame-attachment boundary.
///
/// This does not grant filesystem access; callers must still apply their source policy before
/// passing a root. Palace's raycaster returns its paired first-opacity surface with the colour
/// frame.
pub fn render_local_zarr_attachments(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
) -> Result<palace_png::FrameAttachments, FrameError> {
    render_volume_attachments(load_local_zarr_volume(root)?, frame_size)
}

/// Render a local Zarr source from its fitted camera after a bounded user orbit/zoom.
pub fn render_local_zarr_with_camera_png(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
    controls: CameraControls,
) -> Result<Vec<u8>, FrameError> {
    Ok(
        palace_png::encode_attachments(&render_local_zarr_with_camera_attachments(
            root, frame_size, controls,
        )?)
        .into_parts()
        .0,
    )
}

/// Render an authorized local Zarr source after a bounded camera update through the complete
/// attachment boundary. The public API preserves the raycaster's paired first-opacity surface
/// with the corresponding colour frame.
pub fn render_local_zarr_with_camera_attachments(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
    controls: CameraControls,
) -> Result<palace_png::FrameAttachments, FrameError> {
    render_volume_with_camera_attachments(load_local_zarr_volume(root)?, frame_size, controls)
}

/// Reconstruct the exact fitted Palace camera ray used for an authorized local-Zarr frame.
///
/// `pixel` is top-left image coordinates, matching the webview canvas and the PFM reader after
/// its required bottom-to-top row conversion. The same controls and frame extent must be used
/// for rendering and picking.
pub fn camera_ray_for_local_zarr(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
    controls: CameraControls,
    pixel: [u32; 2],
) -> Result<CameraRay, FrameError> {
    let volume = load_local_zarr_volume(root)?;
    camera_ray_for_volume(
        volume.fine_metadata(),
        volume.fine_embedding_data(),
        frame_size,
        controls,
        pixel,
    )
}

/// Project a Palace-local raw-array point with the exact camera fitted for a local-Zarr frame.
/// The caller owns any axis/physical-coordinate conversion before crossing this API boundary.
pub fn project_point_for_local_zarr(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
    controls: CameraControls,
    point: [f32; 3],
) -> Result<Option<CameraProjection>, FrameError> {
    let volume = load_local_zarr_volume(root)?;
    project_point_for_volume(
        volume.fine_metadata(),
        volume.fine_embedding_data(),
        frame_size,
        controls,
        point,
    )
}

/// Project a raw-array point with a camera basis fitted once for the whole frame.
/// Annotation overlays call this for many vertices; reopening a Zarr source per vertex is
/// unnecessary once the caller has the reference volume's dimensions and spacing.
pub fn project_point_with_basis(
    basis: CameraRayBasis,
    frame_size: FrameSize,
    point: [f32; 3],
) -> Option<CameraProjection> {
    if point.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let origin: Vector<D3, f32> = basis.origin.into();
    let forward: Vector<D3, f32> = basis.forward.into();
    let right: Vector<D3, f32> = basis.right.into();
    let up: Vector<D3, f32> = basis.up.into();
    let relative = Vector::<D3, f32>::from(point) - origin;
    let forward_distance: f32 = relative.dot(&forward);
    if !forward_distance.is_finite() || forward_distance <= f32::EPSILON {
        return None;
    }
    let aspect = frame_size.width as f32 / frame_size.height as f32;
    let horizontal = relative.dot(&right) / (forward_distance * aspect * basis.focal_scale);
    let vertical = relative.dot(&up) / (forward_distance * basis.focal_scale);
    let ray_distance = relative.length();
    if !horizontal.is_finite() || !vertical.is_finite() || !ray_distance.is_finite() {
        return None;
    }
    Some(CameraProjection {
        pixel: [
            ((horizontal + 1.0) * 0.5 * frame_size.width as f32) - 0.5,
            ((1.0 - vertical) * 0.5 * frame_size.height as f32) - 0.5,
        ],
        ray_distance,
    })
}

fn load_local_zarr_volume(
    root: impl AsRef<Path>,
) -> Result<LODVolumeOperator<StaticElementType<f32>>, FrameError> {
    let chunk_size = LocalVoxelPosition::fill(128.into());
    let chunk_size_hint = chunk_size.map(ChunkSize::Fixed).into_dyn();
    let volume = palace_io::open_or_create_lod(
        root.as_ref().to_path_buf(),
        palace_io::Hints::new().chunk_size(chunk_size_hint),
    )?
    .0
    .map(|level| {
        level.map_inner(|tensor| {
            jit(tensor.into())
                .cast(ScalarType::F32.into())
                .unwrap()
                .compile()
                .unwrap()
        })
    })
    .try_into_static()
    .unwrap()
    .try_into()
    .map_err(|error| FrameError::Palace(Box::new(error)))?;
    Ok(volume)
}

fn load_local_zarr_scalar_volume_raw(
    root: impl AsRef<Path>,
    selection: &ScalarVolumeSelection,
) -> Result<LODVolumeOperator<DType>, FrameError> {
    Ok(load_local_zarr_scalar_volume_raw_with_tables(root, selection)?.0)
}

/// Slice a source's per-chunk constant table like its data: a scalar (channel/time) index
/// selects the chunk holding it, full spatial axes keep the chunk grid. Returns `None` if the
/// result does not describe exactly the sliced level's bricks.
fn slice_const_chunk_table(
    table: palace_core::operators::tensor::TensorOperator<DDyn, StaticElementType<f32>>,
    level_chunk_size: &[u32],
    ranges: &[Range],
    sliced_dim_in_chunks: &[u32],
) -> Option<palace_core::operators::tensor::VolumeOperator<StaticElementType<f32>>> {
    let table_ranges = ranges
        .iter()
        .zip(level_chunk_size)
        .map(|(range, chunk)| match range {
            Range::Scalar(index) => Some(Range::Scalar(index / (*chunk).max(1))),
            Range::Full => Some(Range::Full),
            Range::FromTo(..) => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let sliced = palace_core::operators::slice::slice_and_squash(
        table,
        palace_core::vec::Vector::new(table_ranges),
    )
    .ok()?
    .try_into_static::<D3>()?;
    (sliced.metadata.dimensions.raw().iter().eq(sliced_dim_in_chunks.iter())).then_some(sliced)
}

fn load_local_zarr_scalar_volume_raw_with_tables(
    root: impl AsRef<Path>,
    selection: &ScalarVolumeSelection,
) -> Result<(LODVolumeOperator<DType>, ConstBrickTable), FrameError> {
    if selection.channel_axis.is_none() && selection.source_index != 0 {
        return Err(FrameError::InvalidSelection(
            "a source without a channel axis only has channel zero".into(),
        ));
    }
    if selection.time_axis.is_none() && selection.timepoint != 0 {
        return Err(FrameError::InvalidSelection(
            "a source without a time axis only has timepoint zero".into(),
        ));
    }
    if selection.channel_axis.is_some() && selection.channel_axis == selection.time_axis {
        return Err(FrameError::InvalidSelection(
            "channel and time axes must differ".into(),
        ));
    }

    let chunk_size_hint = palace_core::vec::Vector::fill_with_len(ChunkSize::Fixed(128.into()), 3);
    let (dynamic, _, chunk_tables) = palace_io::open_or_create_lod_with_const_chunk_tables(
        root.as_ref().to_path_buf(),
        palace_io::Hints::new().chunk_size(chunk_size_hint),
    )?;
    let mut sliced = Vec::with_capacity(dynamic.levels.len());
    let mut sliced_tables = Vec::with_capacity(dynamic.levels.len());
    for (level, chunk_table) in dynamic.levels.into_iter().zip(chunk_tables) {
        let dimension_count = level.inner.metadata.dimensions.len();
        let scalar_axes = [selection.channel_axis, selection.time_axis]
            .into_iter()
            .flatten()
            .map(|axis| axis as usize)
            .collect::<Vec<_>>();
        if scalar_axes.iter().any(|&axis| axis >= dimension_count) {
            return Err(FrameError::InvalidSelection(format!(
                "axis lies outside {dimension_count}-dimensional source"
            )));
        }
        let remaining = (0..dimension_count)
            .filter(|axis| !scalar_axes.contains(axis))
            .map(|axis| axis as u32)
            .collect::<Vec<_>>();
        let expected = [
            selection.spatial_axes_xyz[2],
            selection.spatial_axes_xyz[1],
            selection.spatial_axes_xyz[0],
        ];
        if remaining.as_slice() != expected {
            return Err(FrameError::InvalidSelection(format!(
                "remaining source axes {remaining:?} are not raw Z,Y,X {expected:?}"
            )));
        }
        let ranges = (0..dimension_count)
            .map(|axis| {
                if selection.channel_axis == Some(axis as u32) {
                    Range::Scalar(selection.source_index)
                } else if selection.time_axis == Some(axis as u32) {
                    Range::Scalar(selection.timepoint)
                } else {
                    Range::Full
                }
            })
            .collect::<Vec<_>>();
        let level_chunk_size = level.inner.metadata.chunk_size.raw().iter().copied().collect::<Vec<u32>>();
        let level = slice_and_squash_embedded(level, palace_core::vec::Vector::new(ranges.clone()))?;
        let sliced_dim_in_chunks = level
            .inner
            .metadata
            .dimension_in_chunks()
            .raw()
            .iter()
            .copied()
            .collect::<Vec<u32>>();
        sliced_tables.push(chunk_table.and_then(|table| {
            slice_const_chunk_table(
                table,
                &level_chunk_size,
                &ranges,
                &sliced_dim_in_chunks,
            )
        }));
        sliced.push(level);
    }
    let volume = LODTensorOperator { levels: sliced }
        .try_into_static()
        .ok_or_else(|| FrameError::InvalidSelection("selection did not produce XYZ".into()))?;
    Ok((volume, sliced_tables))
}

fn load_local_zarr_scalar_volume(
    root: impl AsRef<Path>,
    selection: &ScalarVolumeSelection,
) -> Result<LODVolumeOperator<StaticElementType<f32>>, FrameError> {
    load_local_zarr_scalar_volume_raw(root, selection)?
        .map(|level| {
            level.map_inner(|tensor| {
                jit(tensor)
                    .cast(ScalarType::F32.into())
                    .expect("supported scalar sources cast to f32")
                    .compile()
                    .expect("scalar source conversion compiles")
            })
        })
        .try_into()
        .map_err(|error| FrameError::Palace(Box::new(error)))
}

fn render_volume_png(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
) -> Result<Vec<u8>, FrameError> {
    render_volume_with_camera_png(volume, frame_size, CameraControls::default())
}

fn render_volume_attachments(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
) -> Result<palace_png::FrameAttachments, FrameError> {
    render_volume_with_camera_attachments(volume, frame_size, CameraControls::default())
}

fn render_volume_with_camera_png(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
    controls: CameraControls,
) -> Result<Vec<u8>, FrameError> {
    render_frame_png(render_volume_with_camera_frame(
        volume, frame_size, controls,
    )?)
}

fn render_volume_with_camera_attachments(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
    controls: CameraControls,
) -> Result<palace_png::FrameAttachments, FrameError> {
    render_frame_attachments(render_volume_with_camera_frame(
        volume, frame_size, controls,
    )?)
}

/// The rendering choices [`render_local_zarr_with_camera_attachments`] fixes.
///
/// The server path renders one thing — Phong-shaded, `red_ramp(0, 1)`, Palace's own level
/// selection — and that is what its callers rely on. A comparison against another renderer needs
/// each of those under control: shading off, the same transfer table on both sides, and the finest
/// level forced (`lod_coarseness == 0.0` makes the raycaster's per-sample level walk stop at level
/// zero). The default reproduces the server path exactly.
#[derive(Clone)]
pub struct CameraRenderOptions {
    pub preview_only: bool,
    pub shading: Shading,
    pub transfer: TransFuncOperator,
    pub lod_coarseness: f32,
    pub render_mode: RenderMode,
    pub isosurface_value: f32,
    pub isosurface_opacity: f32,
    pub placement: ScalarPlacement,
}

impl Default for CameraRenderOptions {
    fn default() -> Self {
        Self {
            preview_only: false,
            shading: Shading::Phong,
            transfer: TransFuncOperator::red_ramp(0.0, 1.0),
            lod_coarseness: 1.0,
            render_mode: RenderMode::Volume,
            isosurface_value: 0.0,
            isosurface_opacity: 1.0,
            placement: ScalarPlacement::IDENTITY,
        }
    }
}

/// [`render_local_zarr_with_camera_attachments`] with explicit [`CameraRenderOptions`].
pub fn render_local_zarr_with_camera_attachments_using(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
    controls: CameraControls,
    options: CameraRenderOptions,
) -> Result<palace_png::FrameAttachments, FrameError> {
    render_frame_attachments(render_volume_with_camera_frame_using(
        load_local_zarr_volume(root)?,
        frame_size,
        controls,
        options,
    )?)
}

fn render_volume_with_camera_frame(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
    controls: CameraControls,
) -> Result<palace_core::operators::tensor::FrameOperator, FrameError> {
    render_volume_with_camera_frame_using(volume, frame_size, controls, Default::default())
}

fn render_dynamic_volume_with_camera_frame_using(
    volume: LODVolumeOperator<DType>,
    frame_size: FrameSize,
    controls: CameraControls,
    options: CameraRenderOptions,
) -> Result<palace_core::operators::tensor::FrameOperator, FrameError> {
    let dtype = volume
        .levels
        .first()
        .ok_or_else(|| FrameError::InvalidSelection("scalar pyramid has no levels".into()))?
        .inner
        .dtype();
    if dtype.size != 1 {
        return Err(FrameError::InvalidSelection(format!(
            "native raycasting requires a scalar dtype, got {dtype}"
        )));
    }
    macro_rules! render_typed {
        ($element:ty) => {{
            let typed: LODVolumeOperator<StaticElementType<$element>> = volume
                .try_into()
                .map_err(|error| FrameError::Palace(Box::new(error)))?;
            render_volume_with_camera_frame_using(typed, frame_size, controls, options)
        }};
    }
    match dtype.scalar {
        ScalarType::U8 => render_typed!(u8),
        ScalarType::U16 => render_typed!(u16),
        ScalarType::U32 => render_typed!(u32),
        ScalarType::F32 => render_typed!(f32),
        other => Err(FrameError::InvalidSelection(format!(
            "native raycasting supports uint8, uint16, uint32, and float32, not {}",
            other.pretty_type()
        ))),
    }
}

fn render_volume_with_camera_frame_using<E: ElementType>(
    volume: LODVolumeOperator<E>,
    frame_size: FrameSize,
    controls: CameraControls,
    options: CameraRenderOptions,
) -> Result<palace_core::operators::tensor::FrameOperator, FrameError> {
    let camera = camera_for_volume(
        volume.fine_metadata(),
        volume.fine_embedding_data(),
        controls,
    )?;
    let image_metadata = ImageMetaData {
        dimensions: [frame_size.height, frame_size.width].into(),
        chunk_size: Vector::fill(512.into()),
    };
    let source_to_scene = options.placement.matrix();
    let entry_exit = entry_exit_points(
        volume.fine_metadata(),
        volume.fine_embedding_data(),
        image_metadata.into(),
        camera.projection_mat(image_metadata.dimensions) * &source_to_scene,
    );
    let mut config = RaycasterConfig::default();
    config.compositing_mode = CompositingMode::DVR;
    config.quality = if options.preview_only {
        RaycastQuality::PreviewOnly
    } else {
        RaycastQuality::Progressive
    };
    config.shading = options.shading;
    config.lod_coarseness = options.lod_coarseness;
    config.render_mode = options.render_mode;
    config.isosurface_value = options.isosurface_value;
    config.isosurface_opacity = options.isosurface_opacity;
    let frame = raycast(volume, entry_exit, None, options.transfer, config)?;
    Ok(frame)
}

fn cast_dynamic_volume_to_f32(
    volume: LODVolumeOperator<DType>,
) -> Result<LODVolumeOperator<StaticElementType<f32>>, FrameError> {
    volume
        .map(|level| {
            level.map_inner(|tensor| {
                jit(tensor)
                    .cast(ScalarType::F32.into())
                    .expect("supported scalar sources cast to f32")
                    .compile()
                    .expect("scalar source conversion compiles")
            })
        })
        .try_into()
        .map_err(|error| FrameError::Palace(Box::new(error)))
}

fn render_dynamic_volumes_with_camera_frame(
    volumes: Vec<LODVolumeOperator<DType>>,
    const_tables: Vec<ConstBrickTable>,
    frame_size: FrameSize,
    controls: CameraControls,
    transfers: Vec<ScalarTransfer>,
    preview_only: bool,
) -> Result<palace_core::operators::tensor::FrameOperator, FrameError> {
    let dtypes = volumes
        .iter()
        .map(|volume| {
            volume
                .levels
                .first()
                .map(|level| level.inner.dtype())
                .ok_or_else(|| FrameError::InvalidSelection("scalar pyramid has no levels".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let first_dtype = dtypes[0];
    macro_rules! render_same_type {
        ($element:ty) => {{
            let typed = volumes
                .into_iter()
                .map(|volume| {
                    volume
                        .try_into()
                        .map_err(|error| FrameError::Palace(Box::new(error)))
                })
                .collect::<Result<Vec<LODVolumeOperator<StaticElementType<$element>>>, _>>()?;
            render_volumes_with_camera_frame_using(
                typed,
                frame_size,
                controls,
                transfers,
                preview_only,
                const_tables,
            )
        }};
    }
    if dtypes.iter().all(|dtype| *dtype == first_dtype) && first_dtype.size == 1 {
        return match first_dtype.scalar {
            ScalarType::U8 => render_same_type!(u8),
            ScalarType::U16 => render_same_type!(u16),
            ScalarType::U32 => render_same_type!(u32),
            ScalarType::F32 => render_same_type!(f32),
            _ => render_volumes_with_camera_frame_using(
                volumes
                    .into_iter()
                    .map(cast_dynamic_volume_to_f32)
                    .collect::<Result<Vec<_>, _>>()?,
                frame_size,
                controls,
                transfers,
                preview_only,
                const_tables,
            ),
        };
    }
    render_volumes_with_camera_frame_using(
        volumes
            .into_iter()
            .map(cast_dynamic_volume_to_f32)
            .collect::<Result<Vec<_>, _>>()?,
        frame_size,
        controls,
        transfers,
        preview_only,
        const_tables,
    )
}

fn render_volumes_with_camera_frame<E: ElementType>(
    volumes: Vec<LODVolumeOperator<E>>,
    frame_size: FrameSize,
    controls: CameraControls,
    transfers: Vec<ScalarTransfer>,
) -> Result<palace_core::operators::tensor::FrameOperator, FrameError> {
    render_volumes_with_camera_frame_using(
        volumes,
        frame_size,
        controls,
        transfers,
        false,
        Vec::new(),
    )
}

/// `const_tables` is empty or holds one constant-brick table per source (see
/// [`ConstBrickTable`]); bricks known to be uniform are then never loaded.
fn render_volumes_with_camera_frame_using<E: ElementType>(
    volumes: Vec<LODVolumeOperator<E>>,
    frame_size: FrameSize,
    controls: CameraControls,
    transfers: Vec<ScalarTransfer>,
    preview_only: bool,
    const_tables: Vec<ConstBrickTable>,
) -> Result<palace_core::operators::tensor::FrameOperator, FrameError> {
    if volumes.len() != transfers.len() || volumes.is_empty() {
        return Err(FrameError::InvalidTransfer);
    }
    let levels = volumes[0].levels.len();
    if levels == 0 || volumes.iter().any(|volume| volume.levels.len() != levels) {
        return Err(FrameError::InvalidSelection(
            "native scene pyramids require equal nonzero level counts".into(),
        ));
    }
    let camera = camera_for_volume(
        volumes[0].fine_metadata(),
        volumes[0].fine_embedding_data(),
        controls,
    )?;
    let image_metadata = ImageMetaData {
        dimensions: [frame_size.height, frame_size.width].into(),
        chunk_size: Vector::fill(512.into()),
    };
    let same_geometry = volumes.iter().skip(1).all(|volume| {
        volume.levels.len() == volumes[0].levels.len()
            && volume
                .levels
                .iter()
                .zip(&volumes[0].levels)
                .all(|(a, b)| a.metadata == b.metadata && a.embedding_data == b.embedding_data)
    });
    if same_geometry
        && transfers
            .iter()
            .skip(1)
            .all(|transfer| transfer.placement == transfers[0].placement)
        && transfers.iter().all(|transfer| transfer.displacement.is_none())
    {
        let entry_exit = entry_exit_points(
            volumes[0].fine_metadata(),
            volumes[0].fine_embedding_data(),
            image_metadata.into(),
            camera.projection_mat(image_metadata.dimensions) * &transfers[0].placement.matrix(),
        );
        let config = RaycasterConfig {
            quality: if preview_only {
                RaycastQuality::PreviewOnly
            } else {
                RaycastQuality::Progressive
            },
            compositing_mode: CompositingMode::DVR,
            shading: Shading::None,
            lod_coarseness: 1.0,
            render_mode: RenderMode::Volume,
            ..RaycasterConfig::default()
        };
        let transfer_operators = transfers
            .into_iter()
            .map(ScalarTransfer::operator)
            .collect::<Result<Vec<_>, _>>()?;
        let source_from_ray = vec![Matrix::<D4, f32>::identity(D4::new()); volumes.len()];
        let displacements = vec![None; volumes.len()];
        return Ok(raycast_multi_sources(
            volumes,
            entry_exit,
            transfer_operators,
            source_from_ray,
            Vector::<D3, f32>::fill(0.0),
            config,
            displacements,
            const_tables,
        )?);
    }
    // Build one physical ray box around every placed source while retaining the reference
    // volume's camera. Each source is sampled by the inverse of its rigid placement inside the
    // shared ray march; no completed 2-D frames are blended.
    let displacements = transfers
        .iter()
        .map(|transfer| {
            transfer
                .displacement
                .map(|key| registered_displacement(key).ok_or(FrameError::InvalidTransfer))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut scene_min = Vector::<D3, f32>::fill(f32::INFINITY);
    let mut scene_max = Vector::<D3, f32>::fill(f32::NEG_INFINITY);
    for ((volume, transfer), displacement) in volumes.iter().zip(&transfers).zip(&displacements) {
        let spacing = volume.fine_embedding_data().spacing;
        let extent = volume.fine_metadata().dimensions.raw().f32() * spacing;
        // A displaced source shows content from up to |D| outside its undisplaced box (the scene
        // point x samples P^-1 x + D), so march a box dilated by the field's bound.
        let margin = displacement
            .as_ref()
            .map(displacement_bound_zyx)
            .unwrap_or_else(|| Vector::<D3, f32>::fill(0.0));
        let low = spacing.scale(-0.5) - margin;
        let high = extent - spacing.scale(0.5) + margin;
        let source_to_scene = transfer.placement.matrix();
        for corner in 0..8 {
            let source = Vector::<D3, f32>::from(std::array::from_fn(|axis| {
                if corner & (1 << axis) == 0 {
                    low[axis]
                } else {
                    high[axis]
                }
            }));
            let placed = source_to_scene.transform(&source);
            scene_min = scene_min.zip(&placed, f32::min);
            scene_max = scene_max.zip(&placed, f32::max);
        }
    }
    let ray_box_extent = scene_max - scene_min;
    if ray_box_extent
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(FrameError::InvalidPlacement);
    }
    let ray_to_scene = Matrix::<D4, f32>::from_translation(scene_min);
    let source_from_ray = transfers
        .iter()
        .map(|transfer| {
            transfer
                .placement
                .matrix()
                .invert()
                .map(|scene_to_source| scene_to_source * &ray_to_scene)
                .ok_or(FrameError::InvalidPlacement)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let ray_box_metadata = VolumeMetaData {
        dimensions: VoxelPosition::fill(1.into()),
        chunk_size: LocalVoxelPosition::fill(1.into()),
    };
    let ray_box_embedding = palace_core::array::VolumeEmbeddingData {
        spacing: ray_box_extent,
    };
    let entry_exit = entry_exit_points(
        ray_box_metadata,
        ray_box_embedding,
        image_metadata.into(),
        camera.projection_mat(image_metadata.dimensions) * &ray_to_scene,
    );
    let config = RaycasterConfig {
        quality: if preview_only {
            RaycastQuality::PreviewOnly
        } else {
            RaycastQuality::Progressive
        },
        compositing_mode: CompositingMode::DVR,
        shading: Shading::None,
        lod_coarseness: 1.0,
        render_mode: RenderMode::Volume,
        ..RaycasterConfig::default()
    };
    let transfer_operators = transfers
        .into_iter()
        .map(ScalarTransfer::operator)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(raycast_multi_sources(
        volumes,
        entry_exit,
        transfer_operators,
        source_from_ray,
        ray_box_extent,
        config,
        displacements,
        const_tables,
    )?)
}

/// Reconstruct the fitted Palace camera ray from a volume's geometry alone.
///
/// [`camera_ray_for_local_zarr`] opens the file to obtain this geometry, and that open is
/// three-dimensional: a dataset carrying a channel axis fails its `try_into_static` conversion and
/// cannot be opened that way at all. The camera itself only needs the volume's ZYX dimensions and
/// physical spacing, so a caller that already knows them — the portable route derives both from
/// its own admitted layer — can bypass the open entirely and work for multi-channel sources.
///
/// Chunk size does not influence the fitted camera; it is set to the whole volume here, and the
/// equivalence test pins that by comparing against the file-opening path on a chunked fixture.
pub fn camera_ray_for_geometry(
    dimensions_zyx: [u32; 3],
    spacing_zyx: [f32; 3],
    frame_size: FrameSize,
    controls: CameraControls,
    pixel: [u32; 2],
) -> Result<CameraRay, FrameError> {
    let metadata = volume_metadata_for_geometry(dimensions_zyx);
    let embedding = palace_core::array::VolumeEmbeddingData {
        spacing: spacing_zyx.into(),
    };
    camera_ray_for_volume(metadata, embedding, frame_size, controls, pixel)
}

/// Every pixel's fitted camera ray for one frame, in row-major top-left order.
///
/// [`camera_ray_for_geometry`] refits the whole camera per call, which is fine for a pick but is
/// the dominant cost of a frame: measured at 256x192 it was 344 ms of a 552 ms portable frame,
/// about 7 microseconds per pixel, purely re-deriving the same camera 49 152 times. The camera
/// depends only on the volume geometry, the frame extent and the controls, so it is fitted once
/// here and each pixel costs a few vector operations.
///
/// The per-pixel arithmetic is identical to the single-ray path, and an equivalence test requires
/// both to agree exactly.
pub fn camera_rays_for_geometry(
    dimensions_zyx: [u32; 3],
    spacing_zyx: [f32; 3],
    frame_size: FrameSize,
    controls: CameraControls,
) -> Result<Vec<CameraRay>, FrameError> {
    camera_rays_for_volume(
        volume_metadata_for_geometry(dimensions_zyx),
        palace_core::array::VolumeEmbeddingData {
            spacing: spacing_zyx.into(),
        },
        frame_size,
        controls,
    )
}

pub fn camera_ray_basis_for_geometry(
    dimensions_zyx: [u32; 3],
    spacing_zyx: [f32; 3],
    controls: CameraControls,
) -> Result<CameraRayBasis, FrameError> {
    camera_ray_basis_for_volume(
        volume_metadata_for_geometry(dimensions_zyx),
        palace_core::array::VolumeEmbeddingData {
            spacing: spacing_zyx.into(),
        },
        controls,
    )
}

/// Every pixel's fitted camera ray for an authorized local Zarr source, opening it **once**.
///
/// [`camera_ray_for_local_zarr`] opens the dataset on every call, so building a frame's ray table
/// with it opens the same Zarr once per pixel. That is the correct shape for a single pick and a
/// pathological one for a frame.
pub fn camera_rays_for_local_zarr(
    root: impl AsRef<Path>,
    frame_size: FrameSize,
    controls: CameraControls,
) -> Result<Vec<CameraRay>, FrameError> {
    let volume = load_local_zarr_volume(root)?;
    camera_rays_for_volume(
        volume.fine_metadata(),
        volume.fine_embedding_data(),
        frame_size,
        controls,
    )
}

fn camera_rays_for_volume(
    metadata: VolumeMetaData,
    embedding: palace_core::array::VolumeEmbeddingData,
    frame_size: FrameSize,
    controls: CameraControls,
) -> Result<Vec<CameraRay>, FrameError> {
    let basis = camera_ray_basis_for_volume(metadata, embedding, controls)?;
    let forward: Vector<D3, f32> = basis.forward.into();
    let right: Vector<D3, f32> = basis.right.into();
    let up: Vector<D3, f32> = basis.up.into();
    let focal_scale = basis.focal_scale;
    let aspect = frame_size.width as f32 / frame_size.height as f32;
    let count = (frame_size.width as usize) * (frame_size.height as usize);
    let mut rays = Vec::with_capacity(count);
    for y in 0..frame_size.height {
        let vertical = 1.0 - (2.0 * (y as f32 + 0.5) / frame_size.height as f32);
        for x in 0..frame_size.width {
            let horizontal = (2.0 * (x as f32 + 0.5) / frame_size.width as f32) - 1.0;
            let direction = (forward
                + right.scale(horizontal * aspect * focal_scale)
                + up.scale(vertical * focal_scale))
            .normalized();
            rays.push(CameraRay {
                origin: basis.origin,
                direction: [direction[0], direction[1], direction[2]],
            });
        }
    }
    Ok(rays)
}

fn camera_ray_basis_for_volume(
    metadata: VolumeMetaData,
    embedding: palace_core::array::VolumeEmbeddingData,
    controls: CameraControls,
) -> Result<CameraRayBasis, FrameError> {
    let camera = camera_for_volume(metadata, embedding, controls)?;
    let origin = camera.trackball.eye + camera.trackball.center;
    let forward = (-camera.trackball.eye).normalized();
    let right = forward.cross(camera.trackball.up).normalized();
    // Palace uses a positive-height Vulkan viewport. Clip-space +Y therefore lands at a larger
    // framebuffer row, unlike the conventional top-left image formula where camera +Y lands at
    // a smaller row. `CameraRayBasis` is consumed in top-left row order by the mask compositor,
    // portable renderer, marker projector, and depth sidecar. Reflect the camera's physical up
    // vector here once so all of those consumers generate the exact rays rasterized by Palace.
    // Keeping an unreflected basis made a mask appear to counter-rotate against its image volume.
    let up = forward.cross(right).normalized();
    Ok(CameraRayBasis {
        origin: [origin[0], origin[1], origin[2]],
        forward: [forward[0], forward[1], forward[2]],
        right: [right[0], right[1], right[2]],
        up: [up[0], up[1], up[2]],
        focal_scale: (camera.fov.to_radians() * 0.5).tan(),
    })
}

fn volume_metadata_for_geometry(dimensions_zyx: [u32; 3]) -> VolumeMetaData {
    let dimensions = dimensions_zyx.map(palace_core::coordinate::GlobalCoordinate::from);
    let chunk = dimensions_zyx.map(palace_core::coordinate::LocalCoordinate::from);
    VolumeMetaData {
        dimensions: VoxelPosition::from(dimensions),
        chunk_size: LocalVoxelPosition::from(chunk),
    }
}

/// One drag pixel of orbit, in radians: a 314-pixel drag is a half turn.
pub const ORBIT_RADIANS_PER_PIXEL: f32 = 0.01;
/// The tilt stops short of the poles so the turntable's `up` never lies along the view.
pub const MAX_PITCH_RADIANS: f32 = 89.0 * std::f32::consts::PI / 180.0;

fn rotate_xyz(quaternion: [f32; 4], vector: [f32; 3]) -> [f32; 3] {
    let [x, y, z, w] = quaternion;
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let first = cross([x, y, z], vector);
    let second = cross([x, y, z], first);
    std::array::from_fn(|axis| vector[axis] + 2.0 * (w * first[axis] + second[axis]))
}

fn camera_for_volume(
    metadata: VolumeMetaData,
    embedding: palace_core::array::VolumeEmbeddingData,
    controls: CameraControls,
) -> Result<CameraState, FrameError> {
    let controls = controls.validate()?;
    let mut camera = CameraState::for_volume(metadata, embedding, 30.0);
    if let Some(focus_xyz) = controls.focus_xyz {
        let shape = metadata.dimensions.raw().f32();
        let physical_size = embedding.spacing * shape;
        camera.trackball.center = [
            physical_size[0] * focus_xyz[2],
            physical_size[1] * focus_xyz[1],
            physical_size[2] * focus_xyz[0],
        ]
        .into();
    }
    if let Some(mut orientation) = controls.orientation {
        let norm = orientation
            .iter()
            .map(|component| component * component)
            .sum::<f32>()
            .sqrt();
        orientation
            .iter_mut()
            .for_each(|component| *component /= norm);
        let distance = camera.trackball.eye.length();
        let eye = rotate_xyz(orientation, [0.0, 0.0, distance]);
        let up = rotate_xyz(orientation, [0.0, 1.0, 0.0]);
        camera.trackball.eye = [eye[2], eye[1], eye[0]].into();
        camera.trackball.up = [up[2], up[1], up[0]].into();
    } else {
        // A turntable: `orbit_delta` is the total screen drag, `[dx, dy]` in pixels; `dx` spins the
        // camera about the volume's vertical axis (image y) and `dy` tilts it above or below the
        // equator, clamped short of the poles so `up` stays defined. Both are true rotations of the
        // fitted eye about the centre, so any drag length composes as a rotation. (Palace's own
        // `pan_around` nudges the look vector additively — fine for one mouse event, but applied
        // once with a whole drag it saturates at 90° and turns about a drifting axis; and its 2-D
        // vectors are `(y, x)`, which had swapped the axes outright. Found by the user on
        // 2026-09-20; `horizontal_orbit_yaws_and_vertical_orbit_pitches` pins the semantics: the
        // near face follows the pointer.)
        let [dx, dy] = controls.orbit_delta;
        let yaw = dx as f32 * ORBIT_RADIANS_PER_PIXEL;
        let pitch =
            (dy as f32 * ORBIT_RADIANS_PER_PIXEL).clamp(-MAX_PITCH_RADIANS, MAX_PITCH_RADIANS);
        let distance = camera.trackball.eye.length();
        let (sin_yaw, cos_yaw) = yaw.sin_cos();
        let (sin_pitch, cos_pitch) = pitch.sin_cos();
        // Palace stores (z, y, x); the fitted eye sits on +z with y up.
        camera.trackball.eye = [
            distance * cos_pitch * cos_yaw,
            distance * sin_pitch,
            -distance * cos_pitch * sin_yaw,
        ]
        .into();
        camera.trackball.up = [0.0_f32, 1.0, 0.0].into();
    }
    // `move_inout` uses a delta where zero preserves distance. Convert the safer
    // multiplicative control into that representation.
    // Retain existing dolly semantics through0.25. Closer inspection narrows
    // the lens instead of moving the eye into tissue/through triangle planes.
    // Rays, projection and picking all derive from this same camera.
    const MIN_DOLLY: f32 = 0.25;
    camera.trackball.move_inout(10.0 * (1.0 - controls.zoom.max(MIN_DOLLY)));
    // The fitted far plane (20 fitted distances) would cut a zoomed-out view of a scene whose
    // placed layers extend beyond the reference volume; keep it 20 eye distances out.
    camera.far_plane = camera.far_plane.max(20.0 * camera.trackball.eye.length());
    if controls.zoom < MIN_DOLLY {
        let tangent=(camera.fov.to_radians()*0.5).tan()*(controls.zoom/MIN_DOLLY);
        camera.fov=(2.0*tangent.atan()).to_degrees();
    }
    Ok(camera)
}

fn camera_ray_for_volume(
    metadata: VolumeMetaData,
    embedding: palace_core::array::VolumeEmbeddingData,
    frame_size: FrameSize,
    controls: CameraControls,
    pixel: [u32; 2],
) -> Result<CameraRay, FrameError> {
    if pixel[0] >= frame_size.width || pixel[1] >= frame_size.height {
        return Err(FrameError::InvalidPixel {
            x: pixel[0],
            y: pixel[1],
            frame_size,
        });
    }
    let camera = camera_for_volume(metadata, embedding, controls)?;
    let origin = camera.trackball.eye + camera.trackball.center;
    let forward = (-camera.trackball.eye).normalized();
    let right = forward.cross(camera.trackball.up).normalized();
    // Match Palace's positive-height Vulkan viewport; see `camera_ray_basis_for_volume`.
    let up = forward.cross(right).normalized();
    let horizontal = (2.0 * (pixel[0] as f32 + 0.5) / frame_size.width as f32) - 1.0;
    // Browser and PFM coordinates are top-left. `up` already includes Palace's framebuffer-Y
    // reflection, so this conventional top-row-positive coordinate now follows the native frame.
    let vertical = 1.0 - (2.0 * (pixel[1] as f32 + 0.5) / frame_size.height as f32);
    let focal_scale = (camera.fov.to_radians() * 0.5).tan();
    let aspect = frame_size.width as f32 / frame_size.height as f32;
    let direction = (forward
        + right.scale(horizontal * aspect * focal_scale)
        + up.scale(vertical * focal_scale))
    .normalized();
    Ok(CameraRay {
        origin: [origin[0], origin[1], origin[2]],
        direction: [direction[0], direction[1], direction[2]],
    })
}

fn project_point_for_volume(
    metadata: VolumeMetaData,
    embedding: palace_core::array::VolumeEmbeddingData,
    frame_size: FrameSize,
    controls: CameraControls,
    point: [f32; 3],
) -> Result<Option<CameraProjection>, FrameError> {
    let basis = camera_ray_basis_for_volume(metadata, embedding, controls)?;
    Ok(project_point_with_basis(basis, frame_size, point))
}

fn render_frame_png(
    frame: palace_core::operators::tensor::FrameOperator,
) -> Result<Vec<u8>, FrameError> {
    Ok(palace_png::encode_rgba(&render_frame_rgba(frame)?))
}

fn render_frame_rgba(
    frame: palace_core::operators::tensor::FrameOperator,
) -> Result<palace_png::RgbaFrame, FrameError> {
    Ok(render_frame_attachments(frame)?.into_parts().0)
}

fn render_frame_attachments(
    frame: palace_core::operators::tensor::FrameOperator,
) -> Result<palace_png::FrameAttachments, FrameError> {
    let mut runtime = RunTime::build().finish(512 * 1024 * 1024, 512 * 1024 * 1024)?;
    render_frame_attachments_with_runtime(&mut runtime, frame)
}

fn render_frame_attachments_with_runtime(
    runtime: &mut RunTime,
    frame: palace_core::operators::tensor::FrameOperator,
) -> Result<palace_png::FrameAttachments, FrameError> {
    Ok(render_frame_attachments_with_runtime_versioned(runtime, frame, None, true)?.attachments)
}

fn prewarm_frame(
    runtime: &mut RunTime,
    frame: palace_core::operators::tensor::FrameOperator,
) -> Result<(), FrameError> {
    for _ in 0..8 {
        let result = render_frame_attachments_with_runtime_versioned(
            runtime,
            frame.clone(),
            Some(Deadline::for_frame_duration(
                Instant::now(),
                Duration::from_millis(100),
            )),
            false,
        )?;
        if result.is_final() {
            return Ok(());
        }
    }
    Err(FrameError::Palace(
        "native scalar pipeline prewarm did not converge".into(),
    ))
}

fn render_frame_attachments_with_runtime_versioned(
    runtime: &mut RunTime,
    frame: palace_core::operators::tensor::FrameOperator,
    deadline: Option<Deadline>,
    read_depth: bool,
) -> Result<PersistentRenderResult, FrameError> {
    render_frame_pair_with_runtime_versioned(runtime, frame.clone(), frame, deadline, read_depth)
}

fn render_frame_pair_with_runtime_versioned(
    runtime: &mut RunTime,
    colour_frame: palace_core::operators::tensor::FrameOperator,
    raycast_frame: palace_core::operators::tensor::FrameOperator,
    deadline: Option<Deadline>,
    read_depth: bool,
) -> Result<PersistentRenderResult, FrameError> {
    let frame = rechunk(colour_frame, Vector::fill(ChunkSize::Full));
    let frame_ref = &frame;
    let raycast_ref = &raycast_frame;

    let resolve_started = Instant::now();
    let versioned = if read_depth {
        runtime
            .resolve(deadline, false, |ctx, _| {
                async move {
                    palace_png::read_raycast_attachments_versioned(ctx, frame_ref, raycast_ref)
                        .await
                }
                .into()
            })
            .map_err(FrameError::from)?
    } else {
        runtime
            .resolve(deadline, false, |ctx, _| {
                async move { palace_png::read_colour_attachments_versioned(ctx, frame_ref).await }
                    .into()
            })
            .map_err(FrameError::from)?
    };
    Ok(PersistentRenderResult {
        attachments: versioned.attachments,
        version: versioned.version,
        timings: PersistentRenderTimings {
            resolve_readback_ms: resolve_started.elapsed().as_secs_f64() * 1_000.0,
            ..PersistentRenderTimings::default()
        },
    })
}

fn resolve_frame_gpu_with_runtime(
    runtime: &mut RunTime,
    frame: palace_core::operators::tensor::FrameOperator,
    deadline: Option<Deadline>,
) -> Result<palace_core::storage::DataVersionType, FrameError> {
    let frame = rechunk(frame, Vector::fill(ChunkSize::Full));
    let frame_ref = &frame;
    runtime
        .resolve(deadline, false, |ctx, _| {
            async move { palace_png::resolve_gpu_version(ctx, frame_ref).await }.into()
        })
        .map_err(FrameError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn displacement_bound_is_per_axis_max_coefficient_in_zyx_order() {
        let level = RayDisplacementLevel {
            axes: vec![0, 1],
            origin: vec![0.0, 0.0],
            spacing: vec![1.0, 1.0],
            counts: [2, 1, 1],
            // [d_x, d_y, 0] per knot.
            coefficients: std::sync::Arc::from(vec![3.0_f32, -1.0, 0.0, -8.0, 2.0, 0.0]),
        };
        let field = RayDisplacement { physical_offset_xyz: [0.0; 3], unit_scale: 0.5, levels: vec![level.clone()] };
        let bound = displacement_bound_zyx(&field);
        assert_eq!((bound.z(), bound.y(), bound.x()), (0.0, 1.0, 4.0));
        let swapped = RayDisplacement {
            levels: vec![RayDisplacementLevel { axes: vec![2, 0], ..level.clone() }],
            ..field.clone()
        };
        let bound = displacement_bound_zyx(&swapped);
        assert_eq!((bound.z(), bound.y(), bound.x()), (4.0, 0.0, 1.0));
        // Three axes and two summed levels: the bound adds up per axis.
        let deep = RayDisplacementLevel {
            axes: vec![0, 1, 2],
            origin: vec![0.0; 3],
            spacing: vec![1.0; 3],
            counts: [1, 1, 2],
            coefficients: std::sync::Arc::from(vec![1.0_f32, 0.0, -6.0, 0.0, 2.0, 1.0]),
        };
        let both = RayDisplacement { physical_offset_xyz: [0.0; 3], unit_scale: 1.0, levels: vec![deep.clone(), deep] };
        let bound = displacement_bound_zyx(&both);
        assert_eq!((bound.z(), bound.y(), bound.x()), (12.0, 4.0, 2.0));
    }

    #[test]
    fn scalar_placement_maps_palace_zyx_as_a_proper_rigid_transform() {
        // XYZ: rotate +90 degrees about Z, then translate by (10,20,30).
        let placement = ScalarPlacement::new([
            [1.0, 0.0, 0.0, 30.0],
            [0.0, 0.0, 1.0, 20.0],
            [0.0, -1.0, 0.0, 10.0],
        ])
        .unwrap();
        let transformed = placement
            .matrix()
            .transform(&Vector::<D3, f32>::from([3.0_f32, 2.0, 1.0]));
        assert_eq!(
            [transformed[0], transformed[1], transformed[2]],
            [33.0, 21.0, 8.0]
        );
        assert!(ScalarPlacement::new([
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ])
        .is_err());
    }

    #[test]
    fn scalar_placement_moves_the_native_volume_without_resampling_it() {
        let metadata = VolumeMetaData {
            dimensions: VoxelPosition::fill(16.into()),
            chunk_size: LocalVoxelPosition::fill(16.into()),
        };
        let size = FrameSize::new(48, 36).unwrap();
        let render = |placement| {
            let volume = operators::procedural::ball(metadata, Default::default());
            render_frame_attachments(
                render_volume_with_camera_frame_using(
                    volume,
                    size,
                    CameraControls::default(),
                    CameraRenderOptions {
                        placement,
                        ..Default::default()
                    },
                )
                .unwrap(),
            )
            .unwrap()
        };
        let identity = render(ScalarPlacement::IDENTITY);
        let translated = render(
            ScalarPlacement::new([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 4.0],
            ])
            .unwrap(),
        );
        let centroid_x = |frame: &palace_png::FrameAttachments| {
            let (sum, count) = frame
                .color()
                .pixels()
                .chunks_exact(4)
                .enumerate()
                .filter(|(_, pixel)| pixel[3] != 0)
                .fold((0_usize, 0_usize), |(sum, count), (index, _)| {
                    (sum + index % size.width as usize, count + 1)
                });
            (sum as f32 / count as f32, count)
        };
        let (identity_x, identity_hits) = centroid_x(&identity);
        let (translated_x, translated_hits) = centroid_x(&translated);
        assert!(identity_hits > 0 && translated_hits > 0);
        assert!(
            (translated_x - identity_x).abs() > 1.0,
            "placement did not move the rendered volume: {identity_x} -> {translated_x}"
        );
    }

    #[test]
    fn placed_multi_volume_accepts_different_geometry_even_with_identical_placements() {
        let make_volume = |dimensions: [u32; 3], spacing: [f32; 3]| {
            operators::procedural::ball(
                VolumeMetaData {
                    dimensions: dimensions.into(),
                    chunk_size: if dimensions == [16; 3] {
                        LocalVoxelPosition::fill(8.into())
                    } else {
                        [12_u32, 16, 16].into()
                    },
                },
                palace_core::array::VolumeEmbeddingData {
                    spacing: spacing.into(),
                },
            )
        };
        let size = FrameSize::new(96, 72).unwrap();
        let mut renderer = RunTime::build()
            .devices(vec![0])
            .finish(64 << 20, 64 << 20)
            .unwrap();
        let render = |runtime: &mut RunTime, offset: f32| {
            let sources = vec![
                make_volume([16, 16, 16], [1.; 3]),
                make_volume([12, 24, 28], [1.2, 0.8, 1.]),
            ];
            let transfers = [[255, 0, 0], [0, 255, 255]]
                .into_iter()
                .enumerate()
                .map(|(index, color)| ScalarTransfer {
                    window: [0., 1.],
                    color_srgb: color,
                    opacity: 0.15,
                    inverted: false,
                    opacity_reference_scale: 1.,
                    render_mode: ScalarRenderMode::Volume,
                    placement: if index == 0 {
                        ScalarPlacement::IDENTITY
                    } else {
                        ScalarPlacement::new([
                            [1., 0., 0., 0.],
                            [0., 1., 0., 0.],
                            [0., 0., 1., offset],
                        ])
                        .unwrap()
                    },
                    displacement: None,
                })
                .collect();
            let frame = render_volumes_with_camera_frame(
                sources,
                size,
                CameraControls::default(),
                transfers,
            )
            .unwrap();
            for _ in 0..32 {
                let result = render_frame_pair_with_runtime_versioned(
                    runtime,
                    frame.clone(),
                    frame.clone(),
                    None,
                    true,
                )
                .unwrap();
                if result.is_final() {
                    return result;
                }
            }
            panic!("heterogeneous native frame failed to converge");
        };
        let unshifted = render(&mut renderer, 0.);
        let shifted = render(&mut renderer, -6.);
        for result in [&unshifted, &shifted] {
            assert!(result.is_final());
            let pixels = result.attachments.color().pixels();
            assert!(
                pixels.chunks_exact(4).filter(|p| p[0] > 5).count() > 20,
                "red reference source missing"
            );
            assert!(
                pixels
                    .chunks_exact(4)
                    .filter(|p| p[1] > 5 && p[2] > 5)
                    .count()
                    > 20,
                "cyan source missing"
            );
        }
        assert_ne!(
            unshifted.attachments.color().pixels(),
            shifted.attachments.color().pixels()
        );
    }

    /// A whole-organ scene places about a hundred pieces side by side. Every source beyond the
    /// former 64-channel bound must still be sampled (removing it changes the frame), while the
    /// per-ray state stays bounded (the shader keeps one bit per channel).
    #[test]
    fn placed_scene_of_ninety_sources_samples_every_source() {
        const SOURCES: usize = 90;
        let metadata = VolumeMetaData {
            dimensions: [16_u32; 3].into(),
            chunk_size: LocalVoxelPosition::fill(8.into()),
        };
        let render = |runtime: &mut RunTime, skip: Option<usize>| {
            let mut sources = Vec::new();
            let mut transfers = Vec::new();
            for index in 0..SOURCES {
                if Some(index) == skip {
                    continue;
                }
                // Source 0 is a transparent 160-unit reference box the camera is fitted to; the
                // others are 16-unit balls on a 5x5x4 grid inside it.
                let spacing = if index == 0 { 10. } else { 1. };
                sources.push(operators::procedural::ball(
                    metadata,
                    palace_core::array::VolumeEmbeddingData {
                        spacing: [spacing; 3].into(),
                    },
                ));
                let cell = index.saturating_sub(1);
                let offset = |axis: usize| 5. + 30. * [cell % 5, (cell / 5) % 5, cell / 25][axis] as f32;
                transfers.push(ScalarTransfer {
                    window: if index == 0 { [2., 3.] } else { [0., 1.] },
                    color_srgb: [255, 128 + (index % 100) as u8, 64],
                    opacity: 0.3,
                    inverted: false,
                    opacity_reference_scale: 1.,
                    render_mode: ScalarRenderMode::Volume,
                    placement: if index == 0 {
                        ScalarPlacement::IDENTITY
                    } else {
                        ScalarPlacement::new([
                            [1., 0., 0., offset(0)],
                            [0., 1., 0., offset(1)],
                            [0., 0., 1., offset(2)],
                        ])
                        .unwrap()
                    },
                    displacement: None,
                });
            }
            let frame = render_volumes_with_camera_frame(
                sources,
                FrameSize::new(128, 96).unwrap(),
                CameraControls::default(),
                transfers,
            )
            .unwrap();
            for _ in 0..64 {
                let result = render_frame_pair_with_runtime_versioned(
                    runtime,
                    frame.clone(),
                    frame.clone(),
                    None,
                    true,
                )
                .unwrap();
                if result.is_final() {
                    return result.attachments.color().pixels().to_vec();
                }
            }
            panic!("ninety-source native frame failed to converge");
        };
        let mut runtime = RunTime::build()
            .devices(vec![0])
            .finish(256 << 20, 256 << 20)
            .unwrap();
        let all = render(&mut runtime, None);
        assert!(
            all.chunks_exact(4).filter(|p| p[0] > 5).count() > 500,
            "the placed balls are missing"
        );
        assert_eq!(all, render(&mut runtime, None), "repeat frames must be identical");
        for skip in [10, 64, 70, SOURCES - 1] {
            assert_ne!(
                all,
                render(&mut runtime, Some(skip)),
                "source {skip} of {SOURCES} does not contribute"
            );
        }
    }

    #[test]
    fn expired_deadline_still_produces_a_complete_stable_volume_preview() {
        let make_frame = |preview_only| {
            let sources = [[16_u32, 16, 16], [12, 24, 28]]
                .into_iter()
                .map(|dimensions| {
                    operators::procedural::full(
                        VolumeMetaData {
                            dimensions: dimensions.into(),
                            chunk_size: LocalVoxelPosition::fill(8.into()),
                        },
                        Default::default(),
                    )
                })
                .collect();
            // Sources have different extents and multiple source bricks.
            let transfers = [[255, 0, 0], [0, 255, 255]]
                .into_iter()
                .map(|color| ScalarTransfer {
                    window: [0., 1.],
                    color_srgb: color,
                    opacity: 0.25,
                    inverted: false,
                    opacity_reference_scale: 1.,
                    render_mode: ScalarRenderMode::Volume,
                    placement: ScalarPlacement::IDENTITY,
                    displacement: None,
                })
                .collect();
            // Normalize the first source's level count without changing its finest data.
            let mut sources: Vec<LODVolumeOperator<StaticElementType<f32>>> = sources;
            let levels = sources[0].levels.len();
            sources[1].levels.truncate(levels);
            render_volumes_with_camera_frame_using(
                sources,
                FrameSize::new(96, 72).unwrap(),
                CameraControls::default(),
                transfers,
                preview_only,
                Vec::new(),
            )
            .unwrap()
        };
        let mut reference_runtime = RunTime::build()
            .devices(vec![0])
            .finish(64 << 20, 64 << 20)
            .unwrap();
        let reference = make_frame(true);
        let expected = render_frame_pair_with_runtime_versioned(
            &mut reference_runtime,
            reference.clone(),
            reference,
            None,
            true,
        )
        .unwrap();
        assert!(
            expected
                .attachments
                .color()
                .pixels()
                .chunks_exact(4)
                .filter(|p| p[3] > 0)
                .count()
                > 500
        );
        let mut runtime = RunTime::build()
            .devices(vec![0])
            .finish(64 << 20, 64 << 20)
            .unwrap();
        let preview = make_frame(true);
        for _ in 0..4 {
            let actual = render_frame_pair_with_runtime_versioned(
                &mut runtime,
                preview.clone(),
                preview.clone(),
                Some(Deadline::for_frame_duration(Instant::now(), Duration::ZERO)),
                true,
            )
            .unwrap();
            assert_eq!(
                actual.attachments, expected.attachments,
                "time budget may not publish an incomplete volume or degrade a repeated preview"
            );
            assert!(
                !actual.is_final(),
                "a complete coarse preview is not a final-quality image"
            );
        }
        // Settled rendering remains capable of reaching the full-quality frame.
        let full = make_frame(false);
        for _ in 0..32 {
            let result = render_frame_pair_with_runtime_versioned(
                &mut runtime,
                full.clone(),
                full.clone(),
                None,
                true,
            )
            .unwrap();
            if result.is_final() {
                return;
            }
        }
        panic!("settled refinement failed to converge");
    }

    #[test]
    fn close_zoom_keeps_eye_outside_and_scales_same_camera_lens() {
        let metadata=volume_metadata_for_geometry([32,64,64]);
        let controls=CameraControls {zoom:0.25,..Default::default()};
        let old=camera_for_volume(metadata,Default::default(),controls).unwrap();
        let close=camera_for_volume(metadata,Default::default(),CameraControls {zoom:0.05,..controls}).unwrap();
        assert_eq!(old.trackball.eye,close.trackball.eye);
        assert_eq!(old.trackball.center,close.trackball.center);
        let ratio=(close.fov.to_radians()*0.5).tan()/(old.fov.to_radians()*0.5).tan();
        assert!((ratio-0.2).abs()<1e-6);
        assert!(CameraControls {zoom:0.02,..controls}.validate().is_ok());
        assert!(CameraControls {zoom:0.019,..controls}.validate().is_err());
    }

    #[test]
    fn far_zoom_keeps_the_scene_inside_the_far_plane() {
        let metadata = volume_metadata_for_geometry([32, 64, 64]);
        let fitted = camera_for_volume(metadata, Default::default(), CameraControls::default()).unwrap();
        let far = camera_for_volume(
            metadata,
            Default::default(),
            CameraControls { zoom: 50.0, ..Default::default() },
        )
        .unwrap();
        let distance = far.trackball.eye.length();
        assert!(distance > 40.0 * fitted.far_plane / 20.0 * 0.99);
        assert!(far.far_plane >= 20.0 * distance * 0.999);
    }

    #[test]
    fn camera_controls_reject_nonfinite_or_unbounded_input() {
        assert!(CameraControls::default().validate().is_ok());
        assert!(CameraControls {
            focus_xyz: None,
            orientation: None,
            orbit_delta: [10_001, 0],
            zoom: 1.0,
        }
        .validate()
        .is_err());
        assert!(CameraControls {
            focus_xyz: None,
            orientation: None,
            orbit_delta: [0, 0],
            zoom: f32::NAN,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn reconstructed_center_ray_uses_the_same_fitted_camera_as_rendering() {
        let metadata = VolumeMetaData {
            dimensions: VoxelPosition::fill(16.into()),
            chunk_size: LocalVoxelPosition::fill(8.into()),
        };
        let ray = camera_ray_for_volume(
            metadata,
            Default::default(),
            FrameSize::new(9, 9).unwrap(),
            CameraControls::default(),
            [4, 4],
        )
        .unwrap();
        assert_eq!(ray.direction, [-1.0, 0.0, 0.0]);
        assert!((ray.origin[0] - (8.0 + (16.0_f32 * 3.0_f32.sqrt() * 1.5))).abs() < 1e-5);
        assert_eq!(&ray.origin[1..], &[8.0, 8.0]);
    }

    #[test]
    fn normalized_focus_moves_the_orbit_target_to_the_slice_point() {
        let dimensions = [10, 20, 30]; // ZYX
        let spacing = [2.0, 3.0, 4.0];
        let focus = [0.75, 0.25, 0.6]; // XYZ
        let controls = CameraControls {
            orbit_delta: [0, 0],
            zoom: 1.0,
            focus_xyz: Some(focus),
            orientation: Some([0.0, -0.24740396, 0.0, 0.9689124]),
        };
        let basis = camera_ray_basis_for_geometry(dimensions, spacing, controls).unwrap();
        let target = [12.0, 15.0, 90.0]; // physical ZYX
        let from_eye: [f32; 3] = std::array::from_fn(|axis| target[axis] - basis.origin[axis]);
        let distance = from_eye
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        for axis in 0..3 {
            assert!((from_eye[axis] / distance - basis.forward[axis]).abs() < 1e-5);
        }
        // A target on a layer placed beside the reference volume is valid; an unbounded one not.
        assert!(CameraControls {
            focus_xyz: Some([2.5, -0.5, 0.5]),
            ..controls
        }
        .validate()
        .is_ok());
        assert!(CameraControls {
            focus_xyz: Some([1.0e6, 0.5, 0.5]),
            ..controls
        }
        .validate()
        .is_err());
        assert!(CameraControls {
            focus_xyz: Some([f32::NAN, 0.5, 0.5]),
            ..controls
        }
        .validate()
        .is_err());
    }

    #[test]
    fn reconstructed_camera_ray_rejects_pixels_outside_the_attachment_extent() {
        let metadata = VolumeMetaData {
            dimensions: VoxelPosition::fill(16.into()),
            chunk_size: LocalVoxelPosition::fill(8.into()),
        };
        assert!(matches!(
            camera_ray_for_volume(
                metadata,
                Default::default(),
                FrameSize::new(9, 9).unwrap(),
                CameraControls::default(),
                [9, 0],
            ),
            Err(FrameError::InvalidPixel { .. })
        ));
    }

    #[test]
    fn reconstructed_ray_matches_the_vulkan_framebuffer_projection_inverse() {
        use palace_core::cgmath::{InnerSpace, SquareMatrix, Vector4};
        use palace_core::dim::D3;

        let metadata = VolumeMetaData {
            dimensions: VoxelPosition::from([11, 13, 17]),
            chunk_size: LocalVoxelPosition::fill(8.into()),
        };
        let frame_size = FrameSize::new(11, 7).unwrap();
        let controls = CameraControls {
            focus_xyz: None,
            orientation: None,
            orbit_delta: [37, -19],
            zoom: 1.2,
        };
        let pixel = [8, 1];
        let reconstructed =
            camera_ray_for_volume(metadata, Default::default(), frame_size, controls, pixel)
                .unwrap();
        let camera = camera_for_volume(metadata, Default::default(), controls).unwrap();
        let image_dimensions: Vector<palace_core::dim::D2, u32> =
            Vector::from([frame_size.height, frame_size.width]);
        let projection: palace_core::cgmath::Matrix4<f32> =
            camera.projection_mat(image_dimensions.global()).into();
        let inverse = projection.invert().unwrap();
        let horizontal = (2.0 * (pixel[0] as f32 + 0.5) / frame_size.width as f32) - 1.0;
        // Palace deliberately uses a positive-height Vulkan viewport: framebuffer rows increase
        // with clip-space Y. This sign is the contract that label and marker rays must follow.
        let vertical = (2.0 * (pixel[1] as f32 + 0.5) / frame_size.height as f32) - 1.0;
        let unproject = |depth| {
            let point = inverse * Vector4::new(horizontal, vertical, depth, 1.0);
            point.truncate() / point.w
        };
        let expected_direction = (unproject(1.0) - unproject(-1.0)).normalize();
        let expected: [f32; 3] =
            palace_core::data::Vector::<D3, f32>::from(expected_direction).into();
        for (actual, expected) in reconstructed.direction.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn projected_point_round_trips_a_fitted_camera_ray() {
        let metadata = VolumeMetaData {
            dimensions: VoxelPosition::from([11, 13, 17]),
            chunk_size: LocalVoxelPosition::fill(8.into()),
        };
        let frame_size = FrameSize::new(11, 7).unwrap();
        let controls = CameraControls {
            focus_xyz: None,
            orientation: None,
            orbit_delta: [37, -19],
            zoom: 1.2,
        };
        let pixel = [8, 1];
        let ray = camera_ray_for_volume(metadata, Default::default(), frame_size, controls, pixel)
            .unwrap();
        let point = std::array::from_fn(|axis| ray.origin[axis] + ray.direction[axis] * 5.0);
        let projection =
            project_point_for_volume(metadata, Default::default(), frame_size, controls, point)
                .unwrap()
                .unwrap();
        assert!((projection.pixel[0] - pixel[0] as f32).abs() < 1e-4);
        assert!((projection.pixel[1] - pixel[1] as f32).abs() < 1e-4);
        assert!((projection.ray_distance - 5.0).abs() < 1e-4);
    }

    /// Entry and exit distances of a camera ray through the axis-aligned box `[0, size]` in the
    /// camera's own frame — the frame [`camera_rays_for_geometry`] reports in, and the one the
    /// entry/exit pass measures the eye distance in.
    fn box_crossing(ray: &CameraRay, size_zyx: [f32; 3]) -> Option<(f32, f32)> {
        let mut near = 0.0_f32;
        let mut far = f32::INFINITY;
        for axis in 0..3 {
            let direction = ray.direction[axis];
            if direction.abs() < 1e-12 {
                if ray.origin[axis] < 0.0 || ray.origin[axis] > size_zyx[axis] {
                    return None;
                }
                continue;
            }
            let first = (0.0 - ray.origin[axis]) / direction;
            let second = (size_zyx[axis] - ray.origin[axis]) / direction;
            near = near.max(first.min(second));
            far = far.min(first.max(second));
        }
        (far >= near).then_some((near, far))
    }

    /// The first-opacity attachment is a distance **from the camera**, which is what
    /// `newvolim-render`'s `RayDistanceF32` contract and [`project_point_for_volume`] assume.
    ///
    /// The raycaster marches from the volume's entry point with `t == 0` there, and until the
    /// entry/exit pass started recording each entry point's camera distance it reported that
    /// entry-relative `t` unchanged: on the fixture the centre pixel read `0.58` where the camera
    /// sits `67.3` from the front face. Every finite distance must lie within its own ray's
    /// crossing of the volume box, which an entry-relative value never does.
    #[test]
    fn local_zarr_first_opacity_distance_is_measured_from_the_camera() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../rozt/test-data/cells3d-anisotropic.ome.zarr");
        if !root.is_dir() {
            return;
        }
        let size = FrameSize::new(32, 24).unwrap();
        let controls = CameraControls::default();
        let rays = camera_rays_for_local_zarr(&root, size, controls).unwrap();
        let attachments = render_local_zarr_with_camera_attachments(&root, size, controls).unwrap();
        let depth = attachments.ray_distance().unwrap();
        let box_zyx = [32.0 * 0.29, 128.0 * 0.26, 128.0 * 0.26];
        let mut finite = 0_usize;
        let mut closest_behind_entry = f32::INFINITY;
        for (pixel, &distance) in depth.distances().iter().enumerate() {
            if !distance.is_finite() {
                continue;
            }
            finite += 1;
            let (near, far) = box_crossing(&rays[pixel], box_zyx)
                .expect("a finite first-opacity distance implies the ray crosses the volume");
            assert!(
                distance >= near - 1e-3 && distance <= far + 1e-3,
                "pixel {pixel}: first-opacity distance {distance} lies outside its ray's \
                 [{near}, {far}] crossing of the volume"
            );
            closest_behind_entry = closest_behind_entry.min(distance - near);
        }
        assert!(finite > 0, "the fixture paints volume");
        // Foreground begins right behind the front face on at least one ray; a systematic offset
        // (the wrong frame, a double-counted entry distance) would push every value away from it.
        assert!(
            closest_behind_entry < 4.0 * 0.29,
            "the nearest first-opacity sample sits {closest_behind_entry} behind its entry face"
        );
    }

    /// Same contract on the procedural ball, whose geometry is known: it touches the box faces at
    /// their centres, so the centre ray's first contributing sample is at (or a voxel or two
    /// behind) the front face, at the camera's distance to that face.
    #[test]
    fn synthetic_first_opacity_distance_is_measured_from_the_camera() {
        let size = FrameSize::new(16, 12).unwrap();
        let attachments = render_synthetic_attachments(16, size).unwrap();
        let depth = attachments.ray_distance().unwrap();
        let rays =
            camera_rays_for_geometry([16, 16, 16], [1.0; 3], size, CameraControls::default())
                .unwrap();
        let pixel = 6 * 16 + 8;
        let distance = depth.distances()[pixel];
        assert!(distance.is_finite(), "the centre ray meets the ball");
        let (near, _) = box_crossing(&rays[pixel], [16.0; 3]).unwrap();
        assert!(
            distance >= near - 1e-3 && distance <= near + 3.0,
            "centre pixel: first-opacity distance {distance} against a front face {near} from \
             the camera"
        );
    }

    #[test]
    fn synthetic_rgba_readback_has_a_complete_frame() {
        let frame = render_synthetic_rgba(16, FrameSize::new(16, 12).unwrap()).unwrap();
        assert_eq!((frame.width(), frame.height()), (16, 12));
        assert_eq!(frame.pixels().len(), 16 * 12 * 4);
        assert!(frame.pixels().iter().any(|&value| value != 0));
    }

    /// Physical graph geometry stays immutable while the camera changes. This exercises the
    /// production GPU projection/compositing path with both a small point (the direct lane) and
    /// a long segment (the tiled lane), and guards against an optimization producing a fast but
    /// empty overlay.
    #[test]
    fn world_annotations_remain_visible_across_camera_changes() {
        let metadata = VolumeMetaData {
            dimensions: VoxelPosition::fill(32.into()),
            chunk_size: LocalVoxelPosition::fill(32.into()),
        };
        let size = FrameSize::new(96, 72).unwrap();
        let packet = NativeWorldAnnotationPacket {
            cache_id: 0x77_6f_72_6c_64,
            primitive_count: 2,
            words: vec![
                // A point in front of the volume, followed by a long diagonal segment. Alpha is
                // stored inverted in the annotation record and zero therefore means opaque.
                1,
                11,
                0x00ff0000,
                3.0_f32.to_bits(),
                34.0_f32.to_bits(),
                16.0_f32.to_bits(),
                16.0_f32.to_bits(),
                34.0_f32.to_bits(),
                16.0_f32.to_bits(),
                16.0_f32.to_bits(),
                34.0_f32.to_bits(),
                16.0_f32.to_bits(),
                16.0_f32.to_bits(),
                2,
                12,
                0x0000ff00,
                2.0_f32.to_bits(),
                34.0_f32.to_bits(),
                2.0_f32.to_bits(),
                2.0_f32.to_bits(),
                34.0_f32.to_bits(),
                30.0_f32.to_bits(),
                30.0_f32.to_bits(),
                34.0_f32.to_bits(),
                30.0_f32.to_bits(),
                30.0_f32.to_bits(),
            ]
            .into(),
        };
        let render = |controls| {
            let volume = operators::procedural::ball(metadata, Default::default());
            let raycast = render_volume_with_camera_frame_using(
                volume.clone(),
                size,
                controls,
                CameraRenderOptions::default(),
            )
            .unwrap();
            let basis = camera_ray_basis_for_volume(
                volume.fine_metadata(),
                volume.fine_embedding_data(),
                controls,
            )
            .unwrap();
            let composited = composite_native_scene_overlays(
                raycast,
                &[],
                Some(&packet),
                &[],
                &[],
                Some(basis),
                size,
            )
            .unwrap();
            render_frame_attachments(composited).unwrap()
        };
        let count_overlay_pixels = |frame: &palace_png::FrameAttachments| {
            frame
                .color()
                .pixels()
                .chunks_exact(4)
                .filter(|pixel| {
                    (pixel[0] > 180 && pixel[1] < 80 && pixel[2] < 80)
                        || (pixel[1] > 180 && pixel[0] < 80 && pixel[2] < 80)
                })
                .count()
        };
        let front = render(CameraControls::default());
        let rotated = render(CameraControls {
            orbit_delta: [13, -7],
            ..CameraControls::default()
        });
        assert!(
            count_overlay_pixels(&front) > 20,
            "front graph overlay is empty"
        );
        assert!(
            count_overlay_pixels(&rotated) > 20,
            "rotated graph overlay is empty"
        );
        assert_ne!(
            front.color().pixels(),
            rotated.color().pixels(),
            "camera-only changes must reproject the persistent world geometry"
        );
    }

    #[test]
    fn synthetic_attachment_readback_has_paired_ray_distance() {
        let attachments =
            render_synthetic_attachments(16, FrameSize::new(16, 12).unwrap()).unwrap();
        assert_eq!(
            (attachments.color().width(), attachments.color().height()),
            (16, 12)
        );
        let depth = attachments
            .ray_distance()
            .expect("raycaster must provide the paired distance surface");
        assert_eq!((depth.width(), depth.height()), (16, 12));
        assert!(depth
            .distances()
            .iter()
            .all(
                |distance| (distance.is_finite() && *distance >= 0.0) || *distance == f32::INFINITY
            ));
        assert!(
            depth
                .distances()
                .iter()
                .any(|distance| distance.is_finite()),
            "the opaque synthetic ball must produce at least one first-opacity distance"
        );
    }

    #[test]
    fn attachment_readback_stitches_multiple_raycaster_chunks() {
        // The raycaster uses 512×512 output chunks. A pane just wider than one chunk exercises
        // the edge chunk without making this Vulkan regression expensive.
        let size = FrameSize::new(520, 8).unwrap();
        let attachments = render_synthetic_attachments(16, size).unwrap();
        assert_eq!(
            (attachments.color().width(), attachments.color().height()),
            (520, 8)
        );
        let depth = attachments.ray_distance().expect("paired depth");
        assert_eq!((depth.width(), depth.height()), (520, 8));
        assert_eq!(depth.distances().len(), 520 * 8);
    }

    /// The geometry-only camera must be the *same* camera the file-opening path fits, or the
    /// portable route's rays would silently disagree with every ray-dependent contract built on
    /// it — picking, depth, and annotation projection.
    ///
    /// The fixture is chunked 8x32x32 while the geometry path declares a single whole-volume
    /// chunk, so passing this also pins that chunk size does not influence the fitted camera.
    #[test]
    fn geometry_camera_rays_match_the_file_opening_path() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../rozt/test-data/cells3d-anisotropic.ome.zarr");
        if !root.is_dir() {
            return;
        }
        let frame_size = FrameSize::new(21, 13).unwrap();
        // Level zero is 32x128x128 ZYX at 0.29x0.26x0.26 micrometre spacing.
        let dimensions = [32, 128, 128];
        let spacing = [0.29, 0.26, 0.26];
        for controls in [
            CameraControls::default(),
            CameraControls {
                focus_xyz: None,
                orientation: None,
                orbit_delta: [7, -3],
                zoom: 1.0,
            },
            CameraControls {
                focus_xyz: None,
                orientation: None,
                orbit_delta: [0, 0],
                zoom: 1.4,
            },
        ] {
            for pixel in [[0, 0], [20, 12], [10, 6], [3, 11]] {
                let opened = camera_ray_for_local_zarr(&root, frame_size, controls, pixel).unwrap();
                let derived =
                    camera_ray_for_geometry(dimensions, spacing, frame_size, controls, pixel)
                        .unwrap();
                assert_eq!(
                    opened.origin, derived.origin,
                    "origin diverged at {pixel:?} for {controls:?}"
                );
                assert_eq!(
                    opened.direction, derived.direction,
                    "direction diverged at {pixel:?} for {controls:?}"
                );
            }
        }
        // The pixel bound is still enforced without opening anything.
        assert!(camera_ray_for_geometry(
            dimensions,
            spacing,
            frame_size,
            CameraControls::default(),
            [21, 0]
        )
        .is_err());
    }

    /// Fitting the camera once per frame must not change a single ray.
    #[test]
    fn batched_camera_rays_match_the_per_pixel_path_exactly() {
        let frame_size = FrameSize::new(23, 11).unwrap();
        let dimensions = [32, 128, 128];
        let spacing = [0.29, 0.26, 0.26];
        for controls in [
            CameraControls::default(),
            CameraControls {
                focus_xyz: None,
                orientation: None,
                orbit_delta: [5, -9],
                zoom: 1.0,
            },
            CameraControls {
                focus_xyz: None,
                orientation: None,
                orbit_delta: [0, 0],
                zoom: 0.7,
            },
        ] {
            let batched =
                camera_rays_for_geometry(dimensions, spacing, frame_size, controls).unwrap();
            assert_eq!(batched.len(), 23 * 11);
            for y in 0..frame_size.height {
                for x in 0..frame_size.width {
                    let single =
                        camera_ray_for_geometry(dimensions, spacing, frame_size, controls, [x, y])
                            .unwrap();
                    let index = (y as usize) * frame_size.width as usize + x as usize;
                    assert_eq!(batched[index].origin, single.origin, "origin at {x},{y}");
                    assert_eq!(
                        batched[index].direction, single.direction,
                        "direction at {x},{y}"
                    );
                }
            }
        }
    }

    /// Opening the dataset once per frame must not change a single ray.
    #[test]
    fn batched_local_zarr_rays_match_the_per_pixel_path_exactly() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../rozt/test-data/cells3d-anisotropic.ome.zarr");
        if !root.is_dir() {
            return;
        }
        let frame_size = FrameSize::new(17, 9).unwrap();
        for controls in [
            CameraControls::default(),
            CameraControls {
                focus_xyz: None,
                orientation: None,
                orbit_delta: [-4, 6],
                zoom: 1.0,
            },
            CameraControls {
                focus_xyz: None,
                orientation: None,
                orbit_delta: [0, 0],
                zoom: 1.3,
            },
        ] {
            let batched = camera_rays_for_local_zarr(&root, frame_size, controls).unwrap();
            assert_eq!(batched.len(), 17 * 9);
            for y in 0..frame_size.height {
                for x in 0..frame_size.width {
                    let single =
                        camera_ray_for_local_zarr(&root, frame_size, controls, [x, y]).unwrap();
                    let index = (y as usize) * frame_size.width as usize + x as usize;
                    assert_eq!(batched[index].origin, single.origin, "origin at {x},{y}");
                    assert_eq!(
                        batched[index].direction, single.direction,
                        "direction at {x},{y}"
                    );
                }
            }
        }
    }

    /// The paired first-opacity attachment must carry real distances for a real dataset.
    ///
    /// This was empty — every distance `+infinity` while colour rendered — for every local
    /// OME-Zarr, and only the procedural ball worked. The cause was in `raycaster.glsl`:
    /// `update_state` takes `t` by reference and sets it to `T_DONE`, a NaN bit pattern, when a
    /// sample saturates the ray, and it ran *before* `ray_distance = t` in the same `&&`
    /// expression. Any transfer function that reaches full opacity saturates on the first
    /// contributing sample, so the recorded distance was NaN and the write guarded it to
    /// `+infinity`; the ball's partial-opacity samples never saturated first, which is why it
    /// alone passed. The fix captures the sample distance before the call, as the
    /// constant-chunk path already did.
    ///
    /// It hid because the two tests that could have caught it each missed from a different side:
    /// `synthetic_attachment_readback_has_paired_ray_distance` asserts a finite distance but only
    /// for the ball, and the server's fixture test used a real dataset but only checked the PFM
    /// header. This test closes that gap from the palace-frame side.
    #[test]
    fn local_zarr_render_carries_a_real_first_opacity_surface() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../rozt/test-data/cells3d-anisotropic.ome.zarr");
        if !root.is_dir() {
            return;
        }
        let size = FrameSize::new(32, 24).unwrap();
        let attachments =
            render_local_zarr_with_camera_attachments(&root, size, CameraControls::default())
                .unwrap();
        let painted = attachments
            .color()
            .pixels()
            .chunks_exact(4)
            .filter(|pixel| pixel[3] > 0)
            .count();
        assert!(painted > 0, "the fixture must render some colour");
        let depth = attachments
            .ray_distance()
            .expect("the transport contract carries a paired distance surface");
        assert!(
            depth
                .distances()
                .iter()
                .any(|distance| distance.is_finite()),
            "{painted} pixels were painted but every first-opacity distance is +infinity"
        );
    }
}
