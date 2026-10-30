#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(std430, binding = 0) readonly buffer Colour { uint rgba[]; } colour;
layout(std430, binding = 1) readonly buffer Depth { float values[]; } depth;
layout(std430, binding = 2) readonly buffer Records { uint words[]; } records;
layout(std430, binding = 3) readonly buffer Keys { uint64_t values[]; } keys;
layout(std430, binding = 4) writeonly buffer Output { uint rgba[]; } output_image;
declare_push_consts(consts);

void main() {
    uint index = gl_GlobalInvocationID.x;
    uint x = index % consts.memory_width;
    uint y = index / consts.memory_width;
    uint destination = colour.rgba[index];
    if (x >= consts.chunk_width || y >= consts.chunk_height) {
        output_image.rgba[index] = destination; return;
    }
    uint64_t key = keys.values[x + y * consts.chunk_width];
    if (key == uint64_t(0xfffffffffffffffful)) {
        output_image.rgba[index] = destination; return;
    }
    float hit_distance = uintBitsToFloat(uint(key >> 32));
    if (hit_distance > depth.values[index]) {
        output_image.rgba[index] = destination; return;
    }
    uint primitive = uint(key & uint64_t(0xfffffffful));
    uint source = records.words[primitive * 13u + 2u];
    float alpha = 1.0 - float(source >> 24u) / 255.0;
    if (alpha <= 0.0) { output_image.rgba[index] = destination; return; }
    vec3 src = vec3(float((source >> 16u) & 255u), float((source >> 8u) & 255u), float(source & 255u));
    vec3 dst = vec3(float(destination & 255u), float((destination >> 8u) & 255u), float((destination >> 16u) & 255u));
    float dst_alpha = float((destination >> 24u) & 255u) / 255.0;
    float out_alpha = alpha + dst_alpha * (1.0 - alpha);
    vec3 rgb = out_alpha > 0.0 ? (src * alpha + dst * dst_alpha * (1.0 - alpha)) / out_alpha : vec3(0.0);
    uvec3 bytes = uvec3(round(clamp(rgb, 0.0, 255.0)));
    output_image.rgba[index] = bytes.r | (bytes.g << 8u) | (bytes.b << 16u)
        | (uint(round(out_alpha * 255.0)) << 24u);
}
