#extension GL_EXT_scalar_block_layout : require

#include <util.glsl>
#include <vec.glsl>
#include <mat.glsl>

layout(scalar, binding = 0) buffer OutputBuffer{
    vec4[2] values[];
} eep;

declare_push_consts(consts);

void main() {
    uvec2 pos = gl_GlobalInvocationID.xy;

    uvec2 out_mem_dim = to_glsl(consts.out_mem_dim);
    if(pos.x < out_mem_dim.x && pos.y < out_mem_dim.y) {
        uint linear_pos = to_linear(pos, out_mem_dim);
        // The output buffer is zero-filled before the box is rasterized, and a rasterized
        // entry carries its camera distance (strictly positive) in `w`, so only a zero marks
        // a pixel whose front face was clipped away by the camera being inside the volume.
        if(eep.values[linear_pos][0].w <= 0.0) {
            vec2 pos_norm = vec2(pos)/vec2(out_mem_dim);
            vec4 ndc_near_plane = vec4(2.0 * pos_norm - 1.0, -1.0, 1.0);

            vec4 normalized_pos = to_glsl(consts.projection_to_norm) * ndc_near_plane;
            normalized_pos /= normalized_pos.w;

            // Same convention as the rasterized entry: `w` is the distance from the camera to
            // this near-plane entry point, or 1.0 when there is no camera position.
            if(consts.eye_valid != 0) {
                vec3 world = (to_glsl(consts.norm_to_world) * vec4(normalized_pos.xyz, 1.0)).xyz;
                normalized_pos.w = max(distance(world, to_glsl(consts.eye_world)), 1e-6);
            }

            eep.values[linear_pos][0] = normalized_pos;
        }
    }
}
