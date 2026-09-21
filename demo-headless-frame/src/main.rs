//! Headless Palace frame-rendering smoke executable.

use std::{fs, path::PathBuf};

use clap::Parser;
use palace_frame::{
    render_local_zarr_png, render_local_zarr_with_camera_png, render_synthetic_orthogonal_png,
    render_synthetic_png, CameraControls, FrameSize,
};

#[derive(Parser)]
struct Args {
    /// Destination PNG. Parent directories must exist.
    #[arg(long)]
    output: PathBuf,

    #[arg(long, default_value_t = 64)]
    volume_size: u32,

    /// Local Zarr array/group. Omit to render the synthetic ball smoke volume.
    #[arg(long)]
    zarr: Option<PathBuf>,

    /// Render the synthetic volume's XY/XZ/YZ Palace sliceviewer frames. `--output` is used as
    /// a filename prefix and three PNGs are written beside it.
    #[arg(long)]
    orthogonal: bool,

    #[arg(long, default_value_t = 256)]
    width: u32,

    #[arg(long, default_value_t = 256)]
    height: u32,

    /// Cumulative horizontal trackball drag for a local Zarr render.
    #[arg(long, default_value_t = 0)]
    orbit_x: i32,

    /// Cumulative vertical trackball drag for a local Zarr render.
    #[arg(long, default_value_t = 0)]
    orbit_y: i32,

    /// Multiplicative camera distance for a local Zarr render (0.25 through 4.0).
    #[arg(long, default_value_t = 1.0)]
    zoom: f32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let frame_size = FrameSize::new(args.width, args.height)?;
    if args.orthogonal {
        if args.zarr.is_some() {
            return Err("--orthogonal currently uses the deterministic smoke volume only".into());
        }
        let [xy, xz, yz] = render_synthetic_orthogonal_png(args.volume_size, frame_size)?;
        for (suffix, png) in [("xy", xy), ("xz", xz), ("yz", yz)] {
            fs::write(args.output.with_extension(format!("{suffix}.png")), png)?;
        }
        return Ok(());
    }
    let png = match args.zarr {
        Some(root) if args.orbit_x != 0 || args.orbit_y != 0 || args.zoom != 1.0 => {
            render_local_zarr_with_camera_png(
                root,
                frame_size,
                CameraControls {
                    focus_xyz: None,
                    orientation: None,
                    orbit_delta: [args.orbit_x, args.orbit_y],
                    zoom: args.zoom,
                },
            )?
        }
        Some(root) => render_local_zarr_png(root, frame_size)?,
        None if args.orbit_x != 0 || args.orbit_y != 0 || args.zoom != 1.0 => {
            return Err("--orbit-x, --orbit-y, and --zoom require --zarr".into())
        }
        None => render_synthetic_png(args.volume_size, frame_size)?,
    };
    fs::write(args.output, png)?;
    Ok(())
}
