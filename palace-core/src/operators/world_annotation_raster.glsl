#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(std430, binding = 0) readonly buffer Records { uint words[]; } records;
layout(std430, binding = 1) readonly buffer Heads { uint values[]; } heads;
layout(std430, binding = 2) readonly buffer Links { uint words[]; } links;
layout(std430, binding = 3) readonly buffer Projected { uint words[]; } projected;
layout(std430, binding = 4) buffer Keys { uint64_t values[]; } keys;
layout(std430, binding = 5) readonly buffer Counter { uint value; } counter;
declare_push_consts(consts);

void consider_primitive(uint primitive, vec2 pixel, inout uint64_t best) {
    uint projected_base = primitive * 8u;
    if (projected.words[projected_base] == 0u) return;
    vec2 a = vec2(uintBitsToFloat(projected.words[projected_base + 1u]),
                  uintBitsToFloat(projected.words[projected_base + 2u]));
    float ad = uintBitsToFloat(projected.words[projected_base + 3u]);
    vec2 b = vec2(uintBitsToFloat(projected.words[projected_base + 4u]),
                  uintBitsToFloat(projected.words[projected_base + 5u]));
    float bd = uintBitsToFloat(projected.words[projected_base + 6u]);
    float radius = uintBitsToFloat(projected.words[projected_base + 7u]);
    vec2 along = b - a;
    float length_squared = dot(along, along);
    float t = length_squared == 0.0 ? 0.0
        : clamp(dot(pixel - a, along) / length_squared, 0.0, 1.0);
    if (distance(pixel, mix(a, b, t)) > radius) return;
    uint flags = records.words[primitive * 13u];
    float hit_distance = (flags & 0x80000000u) != 0u ? 0.0 : mix(ad, bd, t);
    uint64_t key = (uint64_t(floatBitsToUint(hit_distance)) << 32) | uint64_t(primitive);
    best = min(best, key);
}

void main() {
    uint index = gl_GlobalInvocationID.x;
    if (index >= consts.chunk_width * consts.chunk_height) return;
    uint x = index % consts.chunk_width;
    uint y = index / consts.chunk_width;
    uint tile = (y / consts.tile_edge) * consts.tiles_x + x / consts.tile_edge;
    uint64_t best = keys.values[index];
    vec2 pixel = vec2(x, y);
    // Overflow is never a correctness failure. It is deliberately rare, but if a pathological
    // collection fills the bounded tile index, fall back to an exact per-pixel scan for this
    // chunk instead of dropping paths.
    if (counter.value > consts.link_capacity) {
        for (uint primitive = 0u; primitive < consts.primitive_count; ++primitive) {
            consider_primitive(primitive, pixel, best);
        }
        keys.values[index] = best;
        return;
    }
    uint link = heads.values[tile];
    while (link != 0xffffffffu) {
        uint primitive = links.words[link * 2u];
        link = links.words[link * 2u + 1u];
        consider_primitive(primitive, pixel, best);
    }
    keys.values[index] = best;
}
