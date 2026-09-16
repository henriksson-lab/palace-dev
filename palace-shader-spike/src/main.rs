//! Stage-0 shader-retargeting spike using Palace's actual ray entry/exit shaders.

use naga::{
    back::{msl, wgsl},
    front::spv,
    valid::{Capabilities, ValidationFlags, Validator},
    ShaderStage,
};
use palace_core::vulkan::shader::Shader;

// Palace's `Matrix<D4, f32>` is emitted by crevice as a row-major scalar array;
// `mat.glsl` supplies `to_glsl(Mat(4))` to make that representation usable.
const PUSH_CONSTANTS: &str = "layout(scalar, push_constant) uniform PushConstants { float norm_to_projection[4][4]; uint out_mem_dim[2]; } consts";

fn main() -> Result<(), String> {
    let vertex = Shader::new(include_str!(
        "../../palace-core/src/operators/raycaster/entryexitpoints.vert"
    ))
    .define("declare_push_consts(__name)", PUSH_CONSTANTS)
    .build_without_debug_info(shaderc::ShaderKind::Vertex)
    .map_err(|error| error.to_string())?;
    let fragment = Shader::new(include_str!(
        "../../palace-core/src/operators/raycaster/entryexitpoints.frag"
    ))
    .define("declare_push_consts(__name)", PUSH_CONSTANTS)
    .build_without_debug_info(shaderc::ShaderKind::Fragment)
    .map_err(|error| error.to_string())?;

    for (name, stage, spirv) in [
        ("entryexitpoints.vert", ShaderStage::Vertex, vertex),
        ("entryexitpoints.frag", ShaderStage::Fragment, fragment),
    ] {
        let bytes: Vec<u8> = spirv.into_iter().flat_map(u32::to_le_bytes).collect();
        let module = spv::parse_u8_slice(&bytes, &spv::Options::default())
            .map_err(|error| format!("{name}: SPIR-V import failed: {error}"))?;
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .map_err(|error| format!("{name}: Naga validation failed: {error}"))?;
        let wgsl = wgsl::write_string(&module, &info, wgsl::WriterFlags::EXPLICIT_TYPES)
            .map_err(|error| format!("{name}: WGSL output failed: {error}"))?;
        let msl_options = msl::Options {
            // Palace's fragment output is a writable storage buffer, supported from MSL 1.2.
            lang_version: (1, 2),
            ..Default::default()
        };
        let (msl, _) = msl::write_string(
            &module,
            &info,
            &msl_options,
            &msl::PipelineOptions {
                entry_point: Some((stage, "main".to_owned())),
                ..Default::default()
            },
        )
        .map_err(|error| format!("{name}: MSL output failed: {error}"))?;

        println!(
            "{name}: SPIR-V {} words → WGSL {} bytes, MSL {} bytes",
            bytes.len() / 4,
            wgsl.len(),
            msl.len()
        );
    }
    Ok(())
}
