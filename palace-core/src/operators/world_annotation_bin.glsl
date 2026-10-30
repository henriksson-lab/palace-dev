#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_atomic_int64 : require
layout(std430, binding = 0) readonly buffer Records { uint words[]; } records;
layout(std430, binding = 1) buffer Heads { uint values[]; } heads;
layout(std430, binding = 2) buffer Links { uint words[]; } links;
layout(std430, binding = 3) buffer Projected { uint words[]; } projected;
layout(std430, binding = 4) buffer Counter { uint value; } counter;
layout(std430, binding = 5) buffer Keys { uint64_t values[]; } keys;
declare_push_consts(consts);

bool project_world(vec3 point, out vec2 pixel, out float distance_from_eye) {
    vec3 origin = vec3(consts.camera_origin[0], consts.camera_origin[1], consts.camera_origin[2]);
    vec3 forward = vec3(consts.camera_forward[0], consts.camera_forward[1], consts.camera_forward[2]);
    vec3 right = vec3(consts.camera_right[0], consts.camera_right[1], consts.camera_right[2]);
    vec3 up = vec3(consts.camera_up[0], consts.camera_up[1], consts.camera_up[2]);
    vec3 relative = point - origin;
    float forward_distance = dot(relative, forward);
    if (!(forward_distance > 0.000001)) return false;
    float aspect = float(consts.frame_width) / float(consts.frame_height);
    float horizontal = dot(relative, right) / (forward_distance * aspect * consts.focal_scale);
    float vertical = dot(relative, up) / (forward_distance * consts.focal_scale);
    pixel = vec2((horizontal + 1.0) * 0.5 * float(consts.frame_width) - 0.5,
                 (1.0 - vertical) * 0.5 * float(consts.frame_height) - 0.5);
    distance_from_eye = length(relative);
    return !any(isnan(pixel)) && !any(isinf(pixel))
        && !isnan(distance_from_eye) && !isinf(distance_from_eye);
}

void main() {
    uint primitive = gl_GlobalInvocationID.x;
    if (primitive >= consts.primitive_count) return;
    uint source = primitive * 13u;
    uint flags = records.words[source];
    uint kind = flags & 255u;
    float radius = uintBitsToFloat(records.words[source + 3u]);
    vec3 world_a = vec3(uintBitsToFloat(records.words[source + 4u]),
                        uintBitsToFloat(records.words[source + 5u]),
                        uintBitsToFloat(records.words[source + 6u]));
    vec3 world_b = vec3(uintBitsToFloat(records.words[source + 7u]),
                        uintBitsToFloat(records.words[source + 8u]),
                        uintBitsToFloat(records.words[source + 9u]));
    vec2 a, b;
    float ad, bd;
    uint destination = primitive * 8u;
    projected.words[destination] = 0u;
    if (!project_world(world_a, a, ad)) return;
    if (kind == 1u) { b = a; bd = ad; }
    else if (!project_world(world_b, b, bd)) return;

    vec2 lo = min(a, b) - radius - vec2(float(consts.begin_x), float(consts.begin_y));
    vec2 hi = max(a, b) + radius - vec2(float(consts.begin_x), float(consts.begin_y));
    int x0 = max(int(floor(lo.x)), 0);
    int y0 = max(int(floor(lo.y)), 0);
    int x1 = min(int(ceil(hi.x)), int(consts.chunk_width) - 1);
    int y1 = min(int(ceil(hi.y)), int(consts.chunk_height) - 1);
    if (x0 > x1 || y0 > y1) return;

    projected.words[destination] = 1u;
    projected.words[destination + 1u] = floatBitsToUint(a.x - float(consts.begin_x));
    projected.words[destination + 2u] = floatBitsToUint(a.y - float(consts.begin_y));
    projected.words[destination + 3u] = floatBitsToUint(ad);
    projected.words[destination + 4u] = floatBitsToUint(b.x - float(consts.begin_x));
    projected.words[destination + 5u] = floatBitsToUint(b.y - float(consts.begin_y));
    projected.words[destination + 6u] = floatBitsToUint(bd);
    projected.words[destination + 7u] = floatBitsToUint(radius);

    // Small projected bounds are cheaper in the direct primitive lane. Large bounds continue
    // into the tile index, avoiding the quadratic screen-box work of long diagonals.
    uint bound_width = uint(x1 - x0 + 1);
    uint bound_height = uint(y1 - y0 + 1);
    if (bound_width * bound_height <= 1024u) {
        vec2 local_a = a - vec2(float(consts.begin_x), float(consts.begin_y));
        vec2 local_b = b - vec2(float(consts.begin_x), float(consts.begin_y));
        vec2 along = local_b - local_a;
        float length_squared = dot(along, along);
        for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
            vec2 pixel = vec2(x, y);
            float t = length_squared == 0.0 ? 0.0
                : clamp(dot(pixel - local_a, along) / length_squared, 0.0, 1.0);
            if (distance(pixel, mix(local_a, local_b, t)) > radius) continue;
            float hit_distance = (flags & 0x80000000u) != 0u ? 0.0 : mix(ad, bd, t);
            uint index = uint(x) + uint(y) * consts.chunk_width;
            uint64_t key = (uint64_t(floatBitsToUint(hit_distance)) << 32) | uint64_t(primitive);
            atomicMin(keys.values[index], key);
        }
        return;
    }

    uint tx0 = uint(x0) / consts.tile_edge;
    uint ty0 = uint(y0) / consts.tile_edge;
    uint tx1 = uint(x1) / consts.tile_edge;
    uint ty1 = uint(y1) / consts.tile_edge;
    for (uint ty = ty0; ty <= ty1; ++ty) for (uint tx = tx0; tx <= tx1; ++tx) {
        uint slot = atomicAdd(counter.value, 1u);
        if (slot >= consts.link_capacity) continue;
        uint tile = ty * consts.tiles_x + tx;
        uint previous = atomicExchange(heads.values[tile], slot);
        links.words[slot * 2u] = primitive;
        links.words[slot * 2u + 1u] = previous;
    }
}
