//! Window-independent Palace frame rendering.
//!
//! The renderer produces PNG bytes through Palace's normal CPU storage path. It deliberately
//! has no webview, HTTP, or OME-NGFF policy knowledge; callers own those boundaries.

use std::path::Path;

use palace_core::{
    array::{ImageMetaData, VolumeMetaData},
    data::{LocalVoxelPosition, Vector, VoxelPosition},
    dim::D3,
    dtypes::{ScalarType, StaticElementType},
    jit::jit,
    operators::{
        self,
        raycaster::{
            entry_exit_points, raycast, CameraState, CompositingMode, RaycasterConfig, Shading,
        },
        rechunk::{rechunk, ChunkSize},
        sliceviewer::{render_slice, slice_projection_mat, RenderConfig2D},
        tensor::LODVolumeOperator,
    },
    runtime::RunTime,
    transfunc::TransFuncOperator,
};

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

/// User-controlled offset applied to Palace's camera fitted to a volume.
///
/// Orbit is expressed in the integral drag units accepted by Palace's trackball, and zoom is a
/// multiplicative distance factor. This avoids exposing Palace matrices or device state across
/// the desktop/UI boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraControls {
    pub orbit_delta: [i32; 2],
    pub zoom: f32,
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
        const MIN_ZOOM: f32 = 0.25;
        const MAX_ZOOM: f32 = 4.0;
        if !self.zoom.is_finite()
            || !(MIN_ZOOM..=MAX_ZOOM).contains(&self.zoom)
            || self
                .orbit_delta
                .iter()
                .any(|delta| delta.unsigned_abs() > MAX_ORBIT_DELTA as u32)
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
                "camera controls must use a finite zoom in 0.25..=4.0 and orbit deltas within ±10000, got orbit={orbit_delta:?}, zoom={zoom}"
            ),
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
            TransFuncOperator::grey_ramp(0.0, 1.0),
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

fn render_volume_with_camera_frame(
    volume: LODVolumeOperator<StaticElementType<f32>>,
    frame_size: FrameSize,
    controls: CameraControls,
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
    let entry_exit = entry_exit_points(
        volume.fine_metadata(),
        volume.fine_embedding_data(),
        image_metadata.into(),
        camera.projection_mat(image_metadata.dimensions).into(),
    );
    let mut config = RaycasterConfig::default();
    config.compositing_mode = CompositingMode::DVR;
    config.shading = Shading::Phong;
    let frame = raycast(
        volume,
        entry_exit,
        None,
        TransFuncOperator::red_ramp(0.0, 1.0),
        config,
    )?;
    Ok(frame)
}

fn camera_for_volume(
    metadata: VolumeMetaData,
    embedding: palace_core::array::VolumeEmbeddingData,
    controls: CameraControls,
) -> Result<CameraState, FrameError> {
    let controls = controls.validate()?;
    let mut camera = CameraState::for_volume(metadata, embedding, 30.0);
    camera.trackball.pan_around(controls.orbit_delta.into());
    // `move_inout` uses a delta where zero preserves distance. Convert the safer
    // multiplicative control into that representation.
    camera.trackball.move_inout(10.0 * (1.0 - controls.zoom));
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
    let up = right.cross(forward).normalized();
    let horizontal = (2.0 * (pixel[0] as f32 + 0.5) / frame_size.width as f32) - 1.0;
    // Browser and PFM coordinates are top-left, while the perspective camera's positive local
    // Y is up. PFM encoding reverses rows explicitly, so this is the only Y conversion.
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
    if point.iter().any(|value| !value.is_finite()) {
        return Ok(None);
    }
    let camera = camera_for_volume(metadata, embedding, controls)?;
    let origin = camera.trackball.eye + camera.trackball.center;
    let forward = (-camera.trackball.eye).normalized();
    let right = forward.cross(camera.trackball.up).normalized();
    let up = right.cross(forward).normalized();
    let relative = Vector::<D3, f32>::from(point) - origin;
    let forward_distance: f32 = relative.dot(&forward);
    if !forward_distance.is_finite() || forward_distance <= f32::EPSILON {
        return Ok(None);
    }
    let focal_scale = (camera.fov.to_radians() * 0.5).tan();
    let aspect = frame_size.width as f32 / frame_size.height as f32;
    let horizontal = relative.dot(&right) / (forward_distance * aspect * focal_scale);
    let vertical = relative.dot(&up) / (forward_distance * focal_scale);
    let ray_distance = relative.length();
    if !horizontal.is_finite() || !vertical.is_finite() || !ray_distance.is_finite() {
        return Ok(None);
    }
    Ok(Some(CameraProjection {
        pixel: [
            ((horizontal + 1.0) * 0.5 * frame_size.width as f32) - 0.5,
            ((1.0 - vertical) * 0.5 * frame_size.height as f32) - 0.5,
        ],
        ray_distance,
    }))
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
    let raycast_frame = frame;
    let frame = rechunk(raycast_frame.clone(), Vector::fill(ChunkSize::Full));
    let frame_ref = &frame;
    let raycast_ref = &raycast_frame;

    runtime
        .resolve(None, false, |ctx, _| {
            async move { palace_png::read_raycast_attachments(ctx, frame_ref, raycast_ref).await }
                .into()
        })
        .map_err(FrameError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_controls_reject_nonfinite_or_unbounded_input() {
        assert!(CameraControls::default().validate().is_ok());
        assert!(CameraControls {
            orbit_delta: [10_001, 0],
            zoom: 1.0,
        }
        .validate()
        .is_err());
        assert!(CameraControls {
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
    fn reconstructed_ray_matches_the_fitted_camera_projection_inverse() {
        use palace_core::cgmath::{InnerSpace, SquareMatrix, Vector4};
        use palace_core::dim::D3;

        let metadata = VolumeMetaData {
            dimensions: VoxelPosition::from([11, 13, 17]),
            chunk_size: LocalVoxelPosition::fill(8.into()),
        };
        let frame_size = FrameSize::new(11, 7).unwrap();
        let controls = CameraControls {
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
        let vertical = 1.0 - (2.0 * (pixel[1] as f32 + 0.5) / frame_size.height as f32);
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

    #[test]
    fn synthetic_rgba_readback_has_a_complete_frame() {
        let frame = render_synthetic_rgba(16, FrameSize::new(16, 12).unwrap()).unwrap();
        assert_eq!((frame.width(), frame.height()), (16, 12));
        assert_eq!(frame.pixels().len(), 16 * 12 * 4);
        assert!(frame.pixels().iter().any(|&value| value != 0));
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
}
