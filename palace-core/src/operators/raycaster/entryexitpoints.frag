#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include <util.glsl>
#include <vec.glsl>
#include <mat.glsl>

layout(scalar, binding = 0) buffer OutputBuffer{
    vec4[2] values[];
} outputData;

layout(location = 0) in vec3 norm_pos;

declare_push_consts(consts);

void main() {
    uvec2 pos = uvec2(gl_FragCoord.xy);
    uint linear_pos = to_linear(pos, to_glsl(consts.out_mem_dim));

    vec4 color = vec4(norm_pos, 1.0);
    if(gl_FrontFacing) {
        // The entry record's fourth component is both the validity flag (strictly positive)
        // and the physical distance from the camera position to this entry point. The
        // raycaster starts its march at the entry point, so it adds this to its own march
        // distance to report a first-opacity distance measured from the camera. Without a
        // camera position (orthographic projection) the flag stays 1.0 and the attachment is
        // entry-relative.
        if(consts.eye_valid != 0) {
            vec3 world = (to_glsl(consts.norm_to_world) * vec4(norm_pos, 1.0)).xyz;
            color.a = max(distance(world, to_glsl(consts.eye_world)), 1e-6);
        }
        outputData.values[linear_pos][0] = color;
    } else {
        outputData.values[linear_pos][1] = color;
    }
}
