layout(std430, binding = 0) readonly buffer Colour { uint rgba[]; } colour;
layout(std430, binding = 1) readonly buffer Depth { float values[]; } depth;
layout(std430, binding = 2) readonly buffer Records { uint words[]; } records;
layout(std430, binding = 3) readonly buffer BinOffsets { uint values[]; } bin_offsets;
layout(std430, binding = 4) readonly buffer BinIndices { uint values[]; } bin_indices;
layout(std430, binding = 5) writeonly buffer Output { uint rgba[]; } output_image;

declare_push_consts(consts);

float cross2(vec2 from_point, vec2 to_point, vec2 at) {
    return (at.x-from_point.x)*(to_point.y-from_point.y)
         - (at.y-from_point.y)*(to_point.x-from_point.x);
}

void main() {
    uint index = gl_GlobalInvocationID.x;
    uint local_x = index % consts.memory_width;
    uint local_y = index / consts.memory_width;
    if (local_x >= consts.chunk_width || local_y >= consts.chunk_height) {
        output_image.rgba[index] = colour.rgba[index];
        return;
    }
    uint memory_index = index;
    vec2 pixel = vec2(local_x + consts.begin_x, local_y + consts.begin_y);
    float limit = depth.values[memory_index];
    bool has_best = false;
    float best = 0.0;
    uint best_colour = 0u;

    uint tile_x = uint(pixel.x) / consts.tile_edge;
    uint tile_y = uint(pixel.y) / consts.tile_edge;
    uint tile = tile_y * consts.tile_grid_width + tile_x;
    uint first = bin_offsets.values[tile];
    uint end = bin_offsets.values[tile + 1u];
    for (uint slot = first; slot < end; ++slot) {
        uint primitive = bin_indices.values[slot];
        uint base = primitive * 13u;
        uint kind = records.words[base];
        uint annotation_colour = records.words[base + 2u];
        float radius = uintBitsToFloat(records.words[base + 3u]);
        vec2 a = vec2(uintBitsToFloat(records.words[base + 4u]),
                      uintBitsToFloat(records.words[base + 5u]));
        float ad = uintBitsToFloat(records.words[base + 6u]);
        bool covered = false;
        float hit_distance = ad;
        if (kind == 1u) {
            covered = distance(pixel, a) <= radius;
        } else {
            vec2 b = vec2(uintBitsToFloat(records.words[base + 7u]),
                          uintBitsToFloat(records.words[base + 8u]));
            float bd = uintBitsToFloat(records.words[base + 9u]);
            if (kind == 2u) {
                vec2 along = b - a;
                float length_squared = dot(along, along);
                float t = length_squared == 0.0 ? 0.0
                    : clamp(dot(pixel-a, along) / length_squared, 0.0, 1.0);
                covered = distance(pixel, a + t * along) <= radius;
                hit_distance = mix(ad, bd, t);
            } else if (kind == 3u) {
                vec2 c = vec2(uintBitsToFloat(records.words[base + 10u]),
                              uintBitsToFloat(records.words[base + 11u]));
                float cd = uintBitsToFloat(records.words[base + 12u]);
                float ab = cross2(a, b, pixel);
                float bc = cross2(b, c, pixel);
                float ca = cross2(c, a, pixel);
                covered = (ab >= 0.0 && bc >= 0.0 && ca >= 0.0)
                       || (ab <= 0.0 && bc <= 0.0 && ca <= 0.0);
                float denominator = cross2(a, b, c);
                if (covered && abs(denominator) > 0.000001) {
                    float b_weight = cross2(a, c, pixel) / (-denominator);
                    float c_weight = ab / denominator;
                    hit_distance = ad + b_weight * (bd-ad) + c_weight * (cd-ad);
                } else {
                    covered = false;
                }
            }
        }
        if (covered && hit_distance <= limit && (annotation_colour >> 24u) < 255u
            && (!has_best || hit_distance < best)) {
            has_best = true;
            best = hit_distance;
            best_colour = annotation_colour;
        }
    }

    uint word = colour.rgba[memory_index];
    if (has_best) {
        vec3 src = vec3(float((best_colour >> 16u) & 255u),
                        float((best_colour >> 8u) & 255u),
                        float(best_colour & 255u));
        float alpha = 1.0 - float(best_colour >> 24u) / 255.0;
        float dst_alpha = float((word >> 24u) & 255u) / 255.0;
        float out_alpha = alpha + dst_alpha * (1.0-alpha);
        vec3 dst = vec3(float(word & 255u), float((word >> 8u) & 255u),
                        float((word >> 16u) & 255u));
        vec3 rgb = (src*alpha + dst*dst_alpha*(1.0-alpha)) / out_alpha;
        word = uint(round(rgb.r)) | (uint(round(rgb.g)) << 8u)
             | (uint(round(rgb.b)) << 16u) | (uint(round(out_alpha*255.0)) << 24u);
    }
    output_image.rgba[memory_index] = word;
}
