#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_atomic_int64 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#ifdef COALESCE_FEEDBACK
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_vote : require
#endif

#include <util.glsl>
#include <hash.glsl>
#include <sample.glsl>
#include <vec.glsl>
#include <color.glsl>

layout(buffer_reference, std430) buffer QueryTableType {
    uint64_t values[REQUEST_TABLE_SIZE];
};

struct LOD {
    PageTablePage page_table_root;
    PageTablePage const_brick_table_page_table_root;
    UVec3 dimensions;
    UVec3 chunk_size;
    UVec3 const_brick_table_chunk_size;
    Vec3 spacing;
    float source_from_ray[12];
    // Feedback tensor index of this level's constant-brick table (if its root is not null).
    uint const_table_index;
    uint _padding;
};

layout(scalar, binding = 0) buffer OutputBuffer{
    u8vec4 values[];
} output_data;

layout(scalar, binding = 1) buffer EntryExitPoints{
    vec4[2] values[];
} entry_exit_points;

layout(scalar, binding = 2) buffer LodBuffer {
    LOD levels[];
} vol;

layout(std430, binding = 3) buffer RayStateBuffer {
    float values[];
} state_cache;

layout(scalar, binding = 4) buffer RayColorBuffer {
    u8vec4 values[];
} state_colors;

layout(std430, binding = 5) buffer RayDistanceBuffer {
    float values[];
} state_depth;

// Transfer functions of every channel: each channel's table is referenced by device address,
// so the channel count is not limited by descriptor bindings.
layout(buffer_reference, std430) buffer TFTableRef {
    u8vec4 values[];
};

struct ChannelTF {
    TFTableRef table;
    float tf_min;
    float tf_max;
    uint tf_len;
    uint _padding;
};

layout(scalar, binding = 6) buffer ChannelTFBuffer {
    ChannelTF channels[];
} channel_tf;

layout(std430, binding = 7) buffer PreviousScalarBuffer {
    float values[];
} state_previous;

#ifdef DISPLACEMENT_BINDING
// Per-channel uniform cubic B-spline displacement (pull-back), summed over up to
// MAX_DISPLACEMENT_LEVELS grids
// (levels) with two or three axes. Header: 16 floats per channel: level count, offset x, y, z
// (added to the source-physical point to obtain the field frame), unit_scale (field units ->
// source physical units), level table offset. Level record: 16 floats: dims, axis 0, 1, 2,
// n 0, 1, 2, origin 0, 1, 2, inverse spacing 0, 1, 2, coefficient offset. The level table offset and
// the coefficient offsets are u32 bit patterns (floatBitsToUint), exact past 2^24 words.
// Coefficients: row-major (n2, n1, n0), three interleaved components per knot.
layout(std430, binding = DISPLACEMENT_BINDING) buffer DisplacementBuffer {
    float values[];
} displacement;

vec4 bspline_weights(float f) {
    float f2 = f * f;
    float f3 = f2 * f;
    return vec4((1.0 - f) * (1.0 - f) * (1.0 - f), 3.0 * f3 - 6.0 * f2 + 4.0,
                -3.0 * f3 + 3.0 * f2 + 3.0 * f + 1.0, f3) / 6.0;
}

vec3 displace_point(uint channel, vec3 p) {
    uint h = channel * 16u;
    int levels = int(displacement.values[h]);
    if(levels <= 0) {
        return p;
    }
    vec3 q = p + vec3(displacement.values[h + 1u], displacement.values[h + 2u],
                      displacement.values[h + 3u]);
    uint table = floatBitsToUint(displacement.values[h + 5u]);
    int dims = int(displacement.values[table]);
    ivec3 axes = ivec3(int(displacement.values[table + 1u]), int(displacement.values[table + 2u]),
                       int(displacement.values[table + 3u]));
    vec3 d = vec3(0.0);
    for(int level = 0; level < MAX_DISPLACEMENT_LEVELS; ++level) {
        if(level >= levels) break;
        uint r = table + 16u * uint(level);
        ivec3 n = ivec3(int(displacement.values[r + 4u]), int(displacement.values[r + 5u]),
                        int(displacement.values[r + 6u]));
        vec3 t = vec3(0.0);
        t.x = (q[axes.x] - displacement.values[r + 7u]) * displacement.values[r + 10u];
        t.y = (q[axes.y] - displacement.values[r + 8u]) * displacement.values[r + 11u];
        if(dims == 3) {
            t.z = (q[axes.z] - displacement.values[r + 9u]) * displacement.values[r + 12u];
        }
        vec3 b = floor(t);
        vec4 wx = bspline_weights(t.x - b.x);
        vec4 wy = bspline_weights(t.y - b.y);
        vec4 wz = dims == 3 ? bspline_weights(t.z - b.z) : vec4(1.0, 0.0, 0.0, 0.0);
        ivec3 base = ivec3(b) - 1;
        if(dims != 3) base.z = 0;
        int z_taps = dims == 3 ? 4 : 1;
        uint coefficients = floatBitsToUint(displacement.values[r + 13u]);
        for(int e = 0; e < 4; ++e) {
            if(e >= z_taps) break;
            int k = base.z + e;
            if(k < 0 || k >= n.z) continue;
            for(int a = 0; a < 4; ++a) {
                int i = base.y + a;
                if(i < 0 || i >= n.y) continue;
                for(int c = 0; c < 4; ++c) {
                    int j = base.x + c;
                    if(j < 0 || j >= n.x) continue;
                    uint at = coefficients + 3u * uint((k * n.y + i) * n.x + j);
                    d += wz[e] * wy[a] * wx[c] * vec3(displacement.values[at],
                        displacement.values[at + 1u], displacement.values[at + 2u]);
                }
            }
        }
    }
    d *= displacement.values[h + 4u];
    p[axes.x] += d.x;
    p[axes.y] += d.y;
    if(dims == 3) {
        p[axes.z] += d.z;
    }
    return p;
}
#else
vec3 displace_point(uint channel, vec3 p) {
    return p;
}
#endif

declare_push_consts(consts);

struct EEPoint {
    vec3 entry;
    vec3 exit;
    // Physical distance from the camera position to `entry`, written by the entry/exit pass.
    // The march below measures `t` from `entry`, so a first-opacity distance reported from the
    // camera is `entry_distance + t`.
    float entry_distance;
};

vec3 norm_to_voxel(vec3 pos, LOD l) {
    return pos * vec3(to_glsl_uvec3(l.dimensions)) - vec3(0.5);
}

vec3 voxel_to_world(vec3 pos, LOD l) {
    return pos * to_glsl_vec3(l.spacing);
}

vec3 world_to_voxel(vec3 pos, LOD l) {
    return pos / to_glsl_vec3(l.spacing);
}

vec3 norm_to_world(vec3 pos, LOD l) {
    return voxel_to_world(norm_to_voxel(pos, l), l);
}

vec3 ray_norm_to_world(vec3 pos, LOD root_level) {
#ifdef PLACED_SCENE
    return pos * to_glsl(consts.ray_box_extent);
#else
    // Preserve the established operation order exactly in ordinary/co-registered frames.
    return norm_to_world(pos, root_level);
#endif
}

float source_from_ray_component(LOD level, uint row, vec3 position, float homogeneous) {
    uint base = row * 4u;
    return level.source_from_ray[base] * homogeneous
        + level.source_from_ray[base + 1u] * position.z
        + level.source_from_ray[base + 2u] * position.y
        + level.source_from_ray[base + 3u] * position.x;
}

vec3 source_from_ray_point(LOD level, vec3 position) {
#ifdef PLACED_SCENE
    return vec3(
        source_from_ray_component(level, 2u, position, 1.0),
        source_from_ray_component(level, 1u, position, 1.0),
        source_from_ray_component(level, 0u, position, 1.0)
    );
#else
    return position;
#endif
}

vec3 source_from_ray_direction(LOD level, vec3 direction) {
#ifdef PLACED_SCENE
    return vec3(
        source_from_ray_component(level, 2u, direction, 0.0),
        source_from_ray_component(level, 1u, direction, 0.0),
        source_from_ray_component(level, 0u, direction, 0.0)
    );
#else
    return direction;
#endif
}

bool sample_ee(uvec2 pos, out EEPoint eep, LOD root_level) {
    uvec2 out_mem_dim = to_glsl(consts.out_mem_dim);

    if(pos.x >= out_mem_dim.x || pos.y >= out_mem_dim.y) {
        return false;
    }

    uint gID = pos.x + pos.y * out_mem_dim.x;

    vec4 entry = entry_exit_points.values[gID][0];
    vec4 exit = entry_exit_points.values[gID][1];

    eep.entry = ray_norm_to_world(entry.xyz, root_level);
    eep.exit = ray_norm_to_world(exit.xyz, root_level);
    eep.entry_distance = entry.a;

    return entry.a > 0.0 && exit.a > 0.0;
}

#define T_DONE (intBitsToFloat(int(0xFFC00000u)))

u8vec4 classify_channel(uint channel, float value) {
    ChannelTF tf = channel_tf.channels[channel];
    u8vec4 result;
    apply_tf(tf.table.values, tf.tf_len, tf.tf_min, tf.tf_max, value, result);
    return result;
}

u8vec4 classify(float val) {
    return classify_channel(0u, val);
}

#ifdef COMPOSITING_MOP
bool update_state(inout float t, inout u8vec4 state_color, u8vec4 color, float step_size) {
    if(state_color.a < color.a) {
        state_color = color;
    }
    return color.a > 0u;
}

#endif

#ifdef COMPOSITING_DVR
bool update_state(inout float t, inout u8vec4 state_color, u8vec4 color, float step_size) {
    const float REFERENCE_STEP_SIZE_INV = 256.0;

    vec4 sample_f = to_uniform(color);
    vec4 state_color_f = to_uniform(state_color);

    float alpha = 1.0 - pow(1.0 - sample_f.a, step_size * REFERENCE_STEP_SIZE_INV);

    state_color_f.rgb = state_color_f.rgb + alpha * (1.0 - state_color_f.a) * sample_f.rgb;
    state_color_f.a   = state_color_f.a   + alpha * (1.0 - state_color_f.a);

    if (state_color_f.a >= 0.95) {
        state_color_f.a = 1.0;
        t = T_DONE;
    }

    state_color = from_uniform(state_color_f);
    return alpha > 0.0;
}

#if NUM_CHANNELS >= 2
// Channel order is part of the scene contract. Every channel is composed at the same physical
// sample, in ascending channel order, into one layer, and the ray accumulator then advances once;
// blending completed 2-D frames would be incorrect. Composition streams channel by channel, so
// per-ray state does not grow with the channel count. A channel the ray is outside of (or whose
// colour is transparent) leaves the layer unchanged.
void compose_channel_sample(inout vec4 layer, u8vec4 sample_color, float step_size) {
    const float REFERENCE_STEP_SIZE_INV = 256.0;
    vec4 sample_value = to_uniform(sample_color);
    sample_value.a = 1.0 - pow(
        1.0 - sample_value.a, step_size * REFERENCE_STEP_SIZE_INV);
    layer.rgb += (1.0 - layer.a) * sample_value.a * sample_value.rgb;
    layer.a += (1.0 - layer.a) * sample_value.a;
}

bool update_multi_channel_state(
    inout float t,
    inout u8vec4 state_color,
    vec4 layer
) {
    vec4 accumulated = to_uniform(state_color);
    accumulated.rgb += (1.0 - accumulated.a) * layer.rgb;
    accumulated.a += (1.0 - accumulated.a) * layer.a;
    if (accumulated.a >= 0.95) {
        accumulated.a = 1.0;
        t = T_DONE;
    }
    state_color = from_uniform(accumulated);
    return layer.a > 0.0;
}
#endif
#endif

#ifdef RENDER_ISOSURFACE
bool update_isosurface_state(
    inout float t,
    inout u8vec4 state_color,
    u8vec4 color,
    float shade
) {
    vec4 surface_sample = to_uniform(color);
    surface_sample.rgb *= shade;
    surface_sample.a = clamp(consts.isosurface_opacity, 0.0, 1.0);
    vec4 accumulated = to_uniform(state_color);
    accumulated.rgb +=
        (1.0 - accumulated.a) * surface_sample.a * surface_sample.rgb;
    accumulated.a += (1.0 - accumulated.a) * surface_sample.a;
    if (accumulated.a >= 0.95) {
        accumulated.a = 1.0;
        t = T_DONE;
    }
    state_color = from_uniform(accumulated);
    return surface_sample.a > 0.0;
}
#endif

u8vec3 apply_phong_shading(u8vec4 sample_u8, vec3 normal, vec3 view, vec3 light) {
    vec4 sample_f = to_uniform(sample_u8);
    // Welp, there appears to be another graphics driver bug. If the following
    // (pretty much nonsensical) lines are removed, rendering is way slower and
    // there are a few dark voxels in the volume.
    //if(sample_u8.a == 255 && sample_f.a != 0.0) {
    //    sample_f.r /= 1.00001;
    //}

    vec3 ambient_light = vec3(0.2);
    vec3 diffuse_light = vec3(0.8);
    vec3 specular_light = vec3(0.5);
    float shininess = 60.0;

    vec3 color = sample_f.xyz;
    vec3 o;
    o  = color * ambient_light;
    o += color * diffuse_light * max(0.0, dot(normal, light));
    o += color * specular_light * pow(max(0.0, dot(normal, normalize(light + view))), shininess);
    o = clamp(o, 0.0, 1.0);

    return from_uniform(o);
}

#if NUM_CHANNELS >= 2 && defined(CHANNEL_CONST_TABLES)
// Look up the constant-brick table of `level` for the brick holding voxel `position`. Returns the
// sample result of the table lookup; `is_const`/`value` are valid when it is SAMPLE_RES_FOUND.
int lookup_const_brick(LOD level, TensorMetaData(3) data_md, float[3] position,
                       UseTableType use_table, inout ChunkSampleState state,
                       out bool is_const, out float value) {
    is_const = false;
    value = 0.0;
    TensorMetaData(3) table_md;
    table_md.dimensions = dim_in_bricks(data_md);
    table_md.chunk_size = level.const_brick_table_chunk_size.vals;
    // Callers pass in-volume (non-negative) positions; try_sample truncates to the brick.
    float[3] brick_position = div(position, to_float(data_md.chunk_size));
    float table_value;
    try_sample(float, 3, brick_position, table_md, level.const_brick_table_page_table_root,
               use_table, USE_TABLE_SIZE, state, table_value);
    if(state.result == SAMPLE_RES_FOUND) {
        is_const = floatBitsToUint(table_value) != MARKER_NOT_CONST_BITS;
        value = table_value;
    }
    return state.result;
}

bool has_const_table(LOD level) {
    return uint64_t(level.const_brick_table_page_table_root) != 0UL;
}

// Ray distance from continuous source voxel position `voxel` (moving by `voxel_dir` per unit
// ray distance) until nearest-neighbour sampling leaves the brick containing `position`.
float distance_to_brick_exit(vec3 voxel, vec3 voxel_dir, float[3] position, TensorMetaData(3) md) {
    float limit = uintBitsToFloat(0x7F800000u);
    for(int d = 0; d < 3; ++d) {
        float chunk = float(md.chunk_size[d]);
        float brick = floor(position[d] / chunk);
        float low = brick * chunk - 0.5;
        float high = min((brick + 1.0) * chunk, float(md.dimensions[d])) - 0.5;
        float c = voxel[2 - d];
        float v = voxel_dir[2 - d];
        if(v > 0.0) {
            limit = min(limit, (high - c) / v);
        } else if(v < 0.0) {
            limit = min(limit, (c - low) / -v);
        }
    }
    return max(limit, 0.0);
}
#endif

#if NUM_CHANNELS >= 2
// Per-ray set of channels the remaining ray segment may still sample, one bit per channel.
#define ACTIVE_WORDS ((NUM_CHANNELS + 31) / 32)
// Chunk-sample states cached per ray, direct-mapped by channel. Only channels the current sample
// lies inside use a slot, and placed pieces rarely overlap, so a few slots serve any scene size.
#define SAMPLE_SLOTS (NUM_CHANNELS < 16 ? NUM_CHANNELS : 16)
#define NO_SLOT_OWNER 0xffffffffu
// Most pyramid levels of a multi-channel raycast (checked on the CPU, MAX_RAYCAST_LEVELS).
#define MAX_RAY_LEVELS 24

// Whether the ray from `p_ray` along `dir` (unit length) may sample `channel` within the next
// `remaining` ray distance at any pyramid level: the level-0 source box, dilated by one
// coarsest-level voxel (coarser levels round their extent up), is tested in level-0 voxels.
// Displaced channels may fold content anywhere and are always reachable.
bool ray_may_reach_channel(uint channel, vec3 p_ray, vec3 dir, float remaining) {
#ifdef DISPLACEMENT_BINDING
    if(displacement.values[channel * 16u] > 0.0) {
        return true;
    }
#endif
    LOD fine = vol.levels[channel * consts.num_levels];
    LOD coarse = vol.levels[channel * consts.num_levels + consts.num_levels - 1u];
    vec3 fine_spacing = to_glsl_vec3(fine.spacing);
    vec3 margin = to_glsl_vec3(coarse.spacing) / fine_spacing + vec3(0.5);
    vec3 voxel = world_to_voxel(source_from_ray_point(fine, p_ray), fine);
    vec3 voxel_dir = source_from_ray_direction(fine, dir) / fine_spacing;
    vec3 dims = vec3(to_glsl_uvec3(fine.dimensions));
    float t_near = 0.0;
    float t_far = max(remaining, 0.0);
    for(int a = 0; a < 3; ++a) {
        float low = -0.5 - margin[a];
        float high = dims[a] - 0.5 + margin[a];
        float c = voxel[a];
        float v = voxel_dir[a];
        if(v == 0.0) {
            if(c < low || c > high) {
                return false;
            }
        } else {
            float x = (low - c) / v;
            float y = (high - c) / v;
            t_near = max(t_near, min(x, y));
            t_far = min(t_far, max(x, y));
        }
    }
    return t_near <= t_far;
}

// Ray distance until a ray currently outside the source box may enter it (infinite if never).
float distance_to_box_entry(vec3 voxel, vec3 voxel_dir, TensorMetaData(3) md) {
    float t_near = 0.0;
    float t_far = uintBitsToFloat(0x7F800000u);
    for(int d = 0; d < 3; ++d) {
        float low = -0.5;
        float high = float(md.dimensions[d]) - 0.5;
        float c = voxel[2 - d];
        float v = voxel_dir[2 - d];
        if(v == 0.0) {
            if(c < low || c >= high) {
                return uintBitsToFloat(0x7F800000u);
            }
        } else {
            float a = (low - c) / v;
            float b = (high - c) / v;
            t_near = max(t_near, min(a, b));
            t_far = min(t_far, max(a, b));
        }
    }
    return t_far < t_near ? uintBitsToFloat(0x7F800000u) : t_near;
}
#endif

// Speculative completion: the finest resident level coarser than `level_num` that holds the
// sample of `channel` at ray point `p_ray` (its index in `found_level`). Nothing is requested.
bool sample_resident_coarser(uint channel, uint level_num, vec3 p_ray, UseTableType use_table,
                             out float value, out uint found_level) {
    // Probing is read-only: recording uses (atomic hash inserts) for every probe made the
    // speculative pass far slower than an ordinary march.
    use_table = UseTableType(0UL);
    value = 0.0;
    found_level = level_num;
    for(uint l = level_num + 1u; l < consts.num_levels; ++l) {
        LOD lv = vol.levels[channel * consts.num_levels + l];
        TensorMetaData(3) md;
        md.dimensions = lv.dimensions.vals;
        md.chunk_size = lv.chunk_size.vals;
        vec3 point = displace_point(channel, source_from_ray_point(lv, p_ray));
        float[3] position = from_glsl(round(world_to_voxel(point, lv)));
#if NUM_CHANNELS >= 2 && defined(CHANNEL_CONST_TABLES)
        if(has_const_table(lv)) {
            ChunkSampleState table_state = init_chunk_sample_state();
            bool is_const;
            float const_value;
            int found = lookup_const_brick(lv, md, position, use_table, table_state, is_const, const_value);
            if(found == SAMPLE_RES_FOUND && is_const) {
                value = const_value;
                found_level = l;
                return true;
            }
        }
#endif
        ChunkSampleState state = init_chunk_sample_state();
        INPUT_DTYPE raw;
        try_sample(INPUT_DTYPE, 3, position, md, lv.page_table_root, use_table, USE_TABLE_SIZE, state, raw);
        if(state.result == SAMPLE_RES_FOUND) {
            value = float(raw);
            found_level = l;
            return true;
        }
        if(state.result == SAMPLE_RES_OUTSIDE) {
            return false;
        }
    }
    return false;
}

// Per-dispatch work bound: `consts.max_samples` ray samples (each iterates over every composed
// source). Constant-brick tables let rays cross empty space without stopping at missing
// bricks; unbounded, one dispatch of a 23-source scene ran for many seconds on a software
// device, longer than the executor's progress timeout. The CPU adapts the bound to the
// measured dispatch time. A ray that reaches it saves its state and posts
// FEEDBACK_CONTINUE_LEVEL so the CPU dispatches again; the best-effort speculative completion
// simply stops there.
#define FEEDBACK_CONTINUE_LEVEL 0xffffu

void main()
{
    uvec2 out_pos = gl_GlobalInvocationID.xy;
    uvec2 out_mem_dim = to_glsl(consts.out_mem_dim);
    uint gID = out_pos.x + out_pos.y * out_mem_dim.x;

    QueryTableType request_table = QueryTableType(consts.request_table);
    UseTableType use_table = UseTableType(consts.use_table);

    EEPoint eep;
    bool speculative = consts.speculative != 0u;

    if(!(out_pos.x >= out_mem_dim.x || out_pos.y >= out_mem_dim.y)) {

        LOD root_level = vol.levels[0];
        bool valid = sample_ee(out_pos, eep, root_level);

        // A frame reset must establish the attachment's no-hit sentinel for every
        // visible pixel, including pixels whose camera ray misses the volume. The
        // latter do not enter the ray-marching block below, so leaving this write
        // solely to that block would expose freshly allocated GPU memory on
        // readback.
        float ray_distance = consts.reset_state != 0
            ? uintBitsToFloat(0x7F800000u)
            : state_depth.values[gID];

        if(valid) {
            float t = consts.reset_state != 0 ? 0.0 : state_cache.values[gID];
            u8vec4 state_color = t == 0.0 ? u8vec4(0) : state_colors.values[gID];
            float previous_intensity = consts.reset_state != 0
                ? 0.0
                : state_previous.values[gID];

            if(t != T_DONE) {

                float diag = length(vec3(to_glsl_uvec3(root_level.dimensions)) * to_glsl_vec3(root_level.spacing));

                uvec2 eep_x_offset = uvec2(1,0);
                uvec2 eep_y_offset = uvec2(0,1);

                EEPoint eep_x;
                if(!sample_ee(out_pos + eep_x_offset, eep_x, root_level)) {
                    if(!sample_ee(out_pos - eep_x_offset, eep_x, root_level)) {
                        eep_x.entry = vec3(0.0);
                        eep_x.exit = vec3(1.0);
                    }
                }
                EEPoint eep_y;
                if(!sample_ee(out_pos + eep_y_offset, eep_y, root_level)) {
                    if(!sample_ee(out_pos - eep_y_offset, eep_y, root_level)) {
                        eep_y.entry = vec3(0.0);
                        eep_y.exit = vec3(1.0);
                    }
                }
                vec3 center = eep.entry;
                vec3 front = eep.exit - eep.entry;

                vec3 rough_dir_x = eep_x.exit - eep.exit;
                vec3 rough_dir_y = eep_y.exit - eep.exit;
                vec3 dir_x = normalize(cross(rough_dir_y, front));
                vec3 dir_y = normalize(cross(rough_dir_x, front));

                vec3 start = eep.entry;
                vec3 end = eep.exit;
                float t_end = distance(start, end);
                vec3 dir = normalize(end - start);

                float start_pixel_dist_x = abs(dot(dir_x, eep_x.entry - eep.entry));
                float end_pixel_dist_x = abs(dot(dir_x, eep_x.exit - eep.exit));
                float start_pixel_dist_y = abs(dot(dir_y, eep_y.exit - eep.exit));
                float end_pixel_dist_y = abs(dot(dir_y, eep_y.exit - eep.exit));


                float lod_coarseness = consts.lod_coarseness;
                float oversampling_factor = consts.oversampling_factor;

                uint level_num = 0;

                // Cache chunk access between try_sample calls
                ChunkSampleState sample_state = init_chunk_sample_state();
#if NUM_CHANNELS >= 2
                // Channels this ray may still sample in this dispatch. Every per-sample loop
                // below visits only these, so a sample costs the channels along the ray, not all
                // channels of the scene; a ray that reaches none is finished.
                uint reach_bits[ACTIVE_WORDS];
                for(uint w = 0u; w < ACTIVE_WORDS; ++w) {
                    reach_bits[w] = 0u;
                }
                bool any_active = false;
                {
                    vec3 p_now = start + t * dir;
                    for(uint channel = 0u; channel < NUM_CHANNELS; ++channel) {
                        if(ray_may_reach_channel(channel, p_now, dir, t_end - t)) {
                            reach_bits[channel >> 5u] |= 1u << (channel & 31u);
                            any_active = true;
                        }
                    }
                }
                if(!any_active) {
                    t = t_end + 1.0;
                }
                // Per level, the largest pixel footprint and the smallest step over all channels:
                // the LOD choice and step of every sample then cost O(1) instead of a pass over
                // the channels, and stay exactly what they were (the same over every channel,
                // whichever the ray reaches, so they do not depend on where a dispatch resumes).
                float level_footprint_x[MAX_RAY_LEVELS];
                float level_footprint_y[MAX_RAY_LEVELS];
                float level_step[MAX_RAY_LEVELS];
                for(uint l = 0u; l < consts.num_levels && l < MAX_RAY_LEVELS; ++l) {
                    level_footprint_x[l] = 0.0;
                    level_footprint_y[l] = 0.0;
                    level_step[l] = uintBitsToFloat(0x7F800000u);
                    for(uint channel = 0u; channel < NUM_CHANNELS; ++channel) {
                        LOD channel_level = vol.levels[channel * consts.num_levels + l];
                        vec3 spacing = to_glsl_vec3(channel_level.spacing);
                        level_footprint_x[l] = max(level_footprint_x[l],
                            length(abs(source_from_ray_direction(channel_level, dir_x)) * spacing));
                        level_footprint_y[l] = max(level_footprint_y[l],
                            length(abs(source_from_ray_direction(channel_level, dir_y)) * spacing));
                        level_step[l] = min(level_step[l],
                            length(abs(source_from_ray_direction(channel_level, dir)) * spacing)
                                / oversampling_factor);
                    }
                }
                ChunkSampleState channel_sample_states[SAMPLE_SLOTS];
                uint slot_owner[SAMPLE_SLOTS];
#ifdef CHANNEL_CONST_TABLES
                ChunkSampleState channel_table_states[SAMPLE_SLOTS];
#endif
                for(uint slot = 0u; slot < SAMPLE_SLOTS; ++slot) {
                    channel_sample_states[slot] = init_chunk_sample_state();
                    slot_owner[slot] = NO_SLOT_OWNER;
#ifdef CHANNEL_CONST_TABLES
                    channel_table_states[slot] = init_chunk_sample_state();
#endif
                }
#endif
                ChunkSampleState cbt_sample_state = init_chunk_sample_state();
                uint speculative_samples = 0u; // samples marched by this dispatch
                // Speculative completion continues at the coarsest level it had to fall back
                // to (levels only coarsen along a ray), so it marches with that level's step.
                uint speculative_level = 0u;

                while(t <= t_end) {
                    if(speculative) {
                        // Fallback probes make speculative samples several times dearer.
                        if(speculative_samples >= max(consts.max_samples / 4u, 4u)) {
                            break;
                        }
                        level_num = max(level_num, speculative_level);
                    } else if(speculative_samples >= consts.max_samples) {
                        try_insert_into_hash_table(request_table.values, REQUEST_TABLE_SIZE,
                            pack_tensor_query_value(0UL, FEEDBACK_CONTINUE_LEVEL));
                        break;
                    }
                    ++speculative_samples;
                    float alpha = t/t_end;
                    float pixel_dist_x = start_pixel_dist_x * (1.0-alpha) + end_pixel_dist_x * alpha;
                    float pixel_dist_y = start_pixel_dist_y * (1.0-alpha) + end_pixel_dist_y * alpha;

                    while(level_num < consts.num_levels - 1) {
                        uint next = level_num+1;
                        bool any_channel_needs_finer = false;
#if NUM_CHANNELS >= 2
                        any_channel_needs_finer =
                            level_footprint_x[next] >= pixel_dist_x * lod_coarseness
                            || level_footprint_y[next] >= pixel_dist_y * lod_coarseness;
#else
                        {
                            uint channel = 0u;
                            LOD next_level = vol.levels[channel * consts.num_levels + next];
                            vec3 next_spacing = to_glsl_vec3(next_level.spacing);
                            vec3 channel_dir_x = source_from_ray_direction(next_level, dir_x);
                            vec3 channel_dir_y = source_from_ray_direction(next_level, dir_y);
                            float left_spacing_dist = length(abs(channel_dir_x) * next_spacing);
                            float top_spacing_dist = length(abs(channel_dir_y) * next_spacing);
                            any_channel_needs_finer = any_channel_needs_finer
                                || left_spacing_dist >= pixel_dist_x * lod_coarseness
                                || top_spacing_dist >= pixel_dist_y * lod_coarseness;
                        }
#endif
                        if(any_channel_needs_finer) {
                            break;
                        }
                        level_num = next;
                    }
                    LOD level = vol.levels[level_num];

                    TensorMetaData(3) m_in;
                    m_in.dimensions = level.dimensions.vals;
                    m_in.chunk_size = level.chunk_size.vals;

                    vec3 p_ray = start + t*dir;
                    vec3 p = displace_point(0u, source_from_ray_point(level, p_ray));
                    vec3 source_dir = source_from_ray_direction(level, dir);

                    vec3 pos_voxel_g = round(world_to_voxel(p, level));
                    float[3] pos_voxel = from_glsl(pos_voxel_g);

                    float step = length(abs(source_dir) * to_glsl_vec3(level.spacing)) / oversampling_factor;
#if NUM_CHANNELS >= 2
                    step = level_step[level_num];
#endif

                    #if defined(CONST_TABLE_DTYPE) && NUM_CHANNELS == 1
                    TensorMetaData(3) const_table_m_in;
                    float[3] sample_chunk_pos = div(pos_voxel, to_float(m_in.chunk_size));
                    const_table_m_in.dimensions = dim_in_bricks(m_in);
                    const_table_m_in.chunk_size = level.const_brick_table_chunk_size.vals;

                    CONST_TABLE_DTYPE sampled_chunk_value;
                    try_sample(CONST_TABLE_DTYPE, 3, sample_chunk_pos, const_table_m_in, level.const_brick_table_page_table_root, use_table, USE_TABLE_SIZE, cbt_sample_state, sampled_chunk_value);

                    if(cbt_sample_state.result == SAMPLE_RES_FOUND) {
                        if (floatBitsToUint(sampled_chunk_value) != MARKER_NOT_CONST_BITS) {
                            float[3] bbsize = to_float(m_in.chunk_size);
                            float[3] in_bb_pos = mod(pos_voxel, bbsize);
                            float[3] space_minus = neg(in_bb_pos);
                            float[3] space_plus = sub(bbsize, in_bb_pos);
                            float[3] p_dir = from_glsl(dir);
                            float[3] steps_minus = div(space_minus, p_dir);
                            float[3] steps_plus = div(space_plus, p_dir);
                            float[3] min_per_dim = max(steps_minus, steps_plus);
                            float[3] spacing = level.spacing.vals;
                            float[3] min_per_dim_rw = mul(min_per_dim, spacing);
                            float skip_step = hmin(min_per_dim_rw);
                            float final_step = floor(skip_step/step) * step + step; //Go back onto step grid

                            float sample_t = t;
                            t += final_step;

                            u8vec4 sample_col = classify(sampled_chunk_value);
                            #ifdef RENDER_ISOSURFACE
                            bool crossing =
                                (previous_intensity < consts.isosurface_value &&
                                 sampled_chunk_value >= consts.isosurface_value) ||
                                (previous_intensity >= consts.isosurface_value &&
                                 sampled_chunk_value < consts.isosurface_value);
                            previous_intensity = sampled_chunk_value;
                            bool contributed = crossing && update_isosurface_state(
                                t, state_color, sample_col, 1.0
                            );
                            #else
                            float norm_step = final_step / diag;
                            // Composite unconditionally: guarding the call behind the
                            // first-opacity test short-circuited it away after the first
                            // contribution, so every ray composited exactly one sample.
                            bool contributed = update_state(t, state_color, sample_col, norm_step);
                            #endif
                            if(contributed && ray_distance == uintBitsToFloat(0x7F800000u)) {
                                ray_distance = eep.entry_distance + sample_t;
                            }

                            continue;
                        }
                    } else if(cbt_sample_state.result == SAMPLE_RES_NOT_PRESENT) {
                        // A speculative pass falls through to the (possibly resident) data.
                        if(!speculative) {
                            uint64_t query_value = pack_tensor_query_value(cbt_sample_state.chunk_pos_linear, level_num + consts.num_levels);
                            try_insert_into_hash_table(request_table.values, REQUEST_TABLE_SIZE, query_value);
                            break;
                        }
                    } else /*cbt_sample_state.result == SAMPLE_RES_OUTSIDE*/ {
                        // Should only happen at the border of the volume due to rounding errors
                    }
                    #endif

                    #if NUM_CHANNELS >= 2
                    {
                        // The channels at this sample, composed in channel order as they are
                        // sampled (see compose_channel_sample) with the base step.
                        vec4 layer = vec4(0.0);
                        float norm_step = step / diag;
                        bool missing = false;
                        bool any_found = false;
#ifdef CHANNEL_CONST_TABLES
                        // Every channel is constant (from its table) or outside its source at
                        // this sample: the composition is then constant until the nearest brick
                        // exit / box entry, so the ray may leap there in one step.
                        bool all_uniform = true;
                        float uniform_distance = uintBitsToFloat(0x7F800000u);
#endif
                        for(uint w = 0u; w < ACTIVE_WORDS; ++w) {
                        uint sample_bits = reach_bits[w];
                        while(sample_bits != 0u) {
                            uint channel = w * 32u + uint(findLSB(sample_bits));
                            sample_bits &= sample_bits - 1u;
                            uint tensor_level = channel * consts.num_levels + level_num;
                            LOD channel_level = vol.levels[tensor_level];
                            TensorMetaData(3) channel_metadata;
                            channel_metadata.dimensions = channel_level.dimensions.vals;
                            channel_metadata.chunk_size = channel_level.chunk_size.vals;
                            vec3 channel_point = displace_point(
                                channel, source_from_ray_point(channel_level, p_ray));
                            vec3 channel_voxel_f = world_to_voxel(channel_point, channel_level);
                            float[3] channel_position = from_glsl(round(channel_voxel_f));
                            bool inside_source = all(less_than_equal(fill(to_int(channel_position), 0), to_int(channel_position)))
                                && all(less_than(to_int(channel_position), to_int(channel_metadata.dimensions)));
#ifdef DISPLACEMENT_BINDING
                            // A displaced source may fold content across brick and box borders.
                            bool may_leap = displacement.values[channel * 16u] <= 0.0;
#else
                            bool may_leap = true;
#endif
                            vec3 channel_voxel_dir = source_from_ray_direction(channel_level, dir)
                                / to_glsl_vec3(channel_level.spacing);
                            if(!inside_source) {
                                // Outside: transparent. Once the ray has passed the source for
                                // good, later samples skip the channel.
                                float entry = may_leap
                                    ? distance_to_box_entry(channel_voxel_f, channel_voxel_dir, channel_metadata)
                                    : 0.0;
                                if(isinf(entry) && !ray_may_reach_channel(channel, p_ray, dir, t_end - t)) {
                                    reach_bits[w] &= ~(1u << (channel & 31u));
                                }
#ifdef CHANNEL_CONST_TABLES
                                if(may_leap) {
                                    uniform_distance = min(uniform_distance, entry);
                                } else {
                                    all_uniform = false;
                                }
#endif
                                continue;
                            }
                            uint slot = channel % SAMPLE_SLOTS;
                            if(slot_owner[slot] != channel) {
                                slot_owner[slot] = channel;
                                channel_sample_states[slot] = init_chunk_sample_state();
#ifdef CHANNEL_CONST_TABLES
                                channel_table_states[slot] = init_chunk_sample_state();
#endif
                            }
#ifdef CHANNEL_CONST_TABLES
                            if(has_const_table(channel_level)) {
                                bool is_const;
                                float const_value;
                                int table_result = lookup_const_brick(
                                    channel_level, channel_metadata, channel_position, use_table,
                                    channel_table_states[slot], is_const, const_value);
                                if(table_result == SAMPLE_RES_FOUND && is_const) {
                                    // The brick is uniform: classify the table value and never
                                    // request (or upload) the brick itself.
                                    compose_channel_sample(
                                        layer, classify_channel(channel, const_value), norm_step);
                                    any_found = true;
                                    if(may_leap) {
                                        uniform_distance = min(uniform_distance, distance_to_brick_exit(
                                            channel_voxel_f, channel_voxel_dir, channel_position,
                                            channel_metadata));
                                    } else {
                                        all_uniform = false;
                                    }
                                    continue;
                                }
                                if(table_result == SAMPLE_RES_NOT_PRESENT && !speculative) {
                                    // Learn whether the brick is constant before loading it.
                                    uint64_t query_value = pack_tensor_query_value(
                                        channel_table_states[slot].chunk_pos_linear,
                                        channel_level.const_table_index);
                                    try_insert_into_hash_table(
                                        request_table.values, REQUEST_TABLE_SIZE, query_value);
                                    missing = true;
                                    all_uniform = false;
                                    continue;
                                }
                            }
                            all_uniform = false;
#endif
                            INPUT_DTYPE channel_intensity_raw;
                            try_sample(
                                INPUT_DTYPE,
                                3,
                                channel_position,
                                channel_metadata,
                                channel_level.page_table_root,
                                use_table,
                                USE_TABLE_SIZE,
                                channel_sample_states[slot],
                                channel_intensity_raw
                            );
                            if(channel_sample_states[slot].result == SAMPLE_RES_NOT_PRESENT) {
                                if(speculative) {
                                    // Speculative completion: the finest resident coarser level
                                    // stands in; nothing is requested.
                                    float coarse_intensity;
                                    uint coarse_level;
                                    if(sample_resident_coarser(channel, level_num, p_ray, use_table, coarse_intensity, coarse_level)) {
                                        compose_channel_sample(
                                            layer, classify_channel(channel, coarse_intensity), norm_step);
                                        any_found = true;
                                        speculative_level = max(speculative_level, coarse_level);
                                    }
                                    continue;
                                }
                                uint64_t query_value = pack_tensor_query_value(
                                    channel_sample_states[slot].chunk_pos_linear,
                                    tensor_level
                                );
                                try_insert_into_hash_table(
                                    request_table.values, REQUEST_TABLE_SIZE, query_value);
                                // Request the other channels at this same ray position now,
                                // rather than serializing one channel per GPU feedback round.
                                // Nothing is composited until all required samples are resident.
                                missing = true;
                                continue;
                            }
                            if(channel_sample_states[slot].result != SAMPLE_RES_OUTSIDE) {
                                compose_channel_sample(
                                    layer, classify_channel(channel, float(channel_intensity_raw)), norm_step);
                                any_found = true;
                            }
                        }
                        }
                        if(missing) {
                            break;
                        }
                        float this_step = step;
#ifdef CHANNEL_CONST_TABLES
                        // Leap only over a transparent composition: a visible one would need
                        // recomposing with the leap's step, so it is marched at the base step.
                        if(all_uniform && uniform_distance > step && layer.a <= 0.0) {
                            // Stay on the step grid and never pass the first sample that may
                            // differ (the leap ends at or before the nearest border).
                            this_step = isinf(uniform_distance)
                                ? max(t_end - t, step)
                                : max(floor(uniform_distance / step) * step, step);
                        }
#endif
                        if(!any_found) {
                            t += this_step;
                            continue;
                        }
                        float sample_t = t;
                        bool contributed = update_multi_channel_state(t, state_color, layer);
                        if(contributed && ray_distance == uintBitsToFloat(0x7F800000u)) {
                            ray_distance = eep.entry_distance + sample_t;
                        }
                        // `t` is T_DONE (NaN) when the ray saturated; it stays NaN.
                        t += this_step - step;
                    }
                    #else
                    float sampled_intensity;

                    #ifdef SHADING_NONE
                    INPUT_DTYPE sampled_intensity_raw;
                    try_sample(INPUT_DTYPE, 3, pos_voxel, m_in, level.page_table_root, use_table, USE_TABLE_SIZE, sample_state, sampled_intensity_raw);
                    sampled_intensity = float(sampled_intensity_raw);
                    #else
                    float[3] grad_f;
                    try_sample_with_grad(INPUT_DTYPE, 3, pos_voxel, m_in, level.page_table_root, use_table, USE_TABLE_SIZE, sample_state, sampled_intensity, grad_f);
                    #endif

                    if(sample_state.result == SAMPLE_RES_FOUND) {
                        u8vec4 sample_col = classify(sampled_intensity);

                        #ifdef SHADING_PHONG
                        vec3 grad = to_glsl(grad_f);
                        if(length(grad) < 0.0001) {
                            grad = normalize(vec3(1.0, 1.0, 1.0));
                        } else {
                            grad = normalize(to_glsl_vec3(level.spacing) * grad);
                        }
                        #ifdef RENDER_VOLUME
                        sample_col.rgb = apply_phong_shading(sample_col, grad, source_dir, source_dir);
                        #endif
                        #endif

                        // `update_state` takes `t` by reference and sets it to `T_DONE` — a NaN
                        // bit pattern — when this sample saturates the ray, so the sample's own
                        // distance must be captured first, as the constant-chunk path above does.
                        float sample_t = t;
                        #ifdef RENDER_ISOSURFACE
                        bool crossing =
                            (previous_intensity < consts.isosurface_value &&
                             sampled_intensity >= consts.isosurface_value) ||
                            (previous_intensity >= consts.isosurface_value &&
                             sampled_intensity < consts.isosurface_value);
                        previous_intensity = sampled_intensity;
                        float surface_shade = 1.0;
                        #ifdef SHADING_PHONG
                        // A scalar level set has no privileged winding. Use the absolute facing
                        // term so both sides remain legible, matching the ordered-scene renderer.
                        surface_shade = 0.22 + 0.78 * abs(dot(grad, -dir));
                        #endif
                        bool contributed = crossing && update_isosurface_state(
                            t, state_color, sample_col, surface_shade
                        );
                        #else
                        float norm_step = step / diag;
                        bool contributed = update_state(t, state_color, sample_col, norm_step);
                        #endif
                        if(contributed && ray_distance == uintBitsToFloat(0x7F800000u)) {
                            ray_distance = eep.entry_distance + sample_t;
                        }
                    } else if(sample_state.result == SAMPLE_RES_NOT_PRESENT) {
                        if(!speculative) {
                            uint64_t query_value = pack_tensor_query_value(sample_state.chunk_pos_linear, level_num);
                            try_insert_into_hash_table(request_table.values, REQUEST_TABLE_SIZE, query_value);
                            break;
                        }
                        // Speculative completion: composite the finest resident coarser level
                        // (unshaded), or nothing if no level of this region is resident.
                        float coarse_intensity;
                        uint coarse_level;
                        if(sample_resident_coarser(0u, level_num, p_ray, use_table, coarse_intensity, coarse_level)) {
                            speculative_level = max(speculative_level, coarse_level);
                            float sample_t = t;
                            u8vec4 sample_col = classify(coarse_intensity);
                            #ifdef RENDER_ISOSURFACE
                            bool crossing =
                                (previous_intensity < consts.isosurface_value &&
                                 coarse_intensity >= consts.isosurface_value) ||
                                (previous_intensity >= consts.isosurface_value &&
                                 coarse_intensity < consts.isosurface_value);
                            previous_intensity = coarse_intensity;
                            bool contributed = crossing && update_isosurface_state(
                                t, state_color, sample_col, 1.0
                            );
                            #else
                            bool contributed = update_state(t, state_color, sample_col, step / diag);
                            #endif
                            if(contributed && ray_distance == uintBitsToFloat(0x7F800000u)) {
                                ray_distance = eep.entry_distance + sample_t;
                            }
                        }
                    } else /*sample_state.result == SAMPLE_RES_OUTSIDE*/ {
                        // Should only happen at the border of the volume due to rounding errors
                    }
                    #endif

                    t += step;
                }
                if(t > t_end) {
                    t = T_DONE;
                }

                if(speculative) {
                    // Output colour only: the persistent march state (and the first-opacity
                    // attachment, which must reflect exact data) stays as it was.
                    output_data.values[gID] = state_color;
                } else {
                state_cache.values[gID] = t;
                state_colors.values[gID] = state_color;
                state_previous.values[gID] = previous_intensity;
                // The progressive march must never poison the paired attachment with an
                // indeterminate distance. `+infinity` is the declared no-hit sentinel; a
                // non-finite/negative intermediate value is not a valid physical distance.
                state_depth.values[gID] = ray_distance >= 0.0 && !isnan(ray_distance)
                    ? ray_distance
                    : uintBitsToFloat(0x7F800000u);

                // If we have rendered anything at all (or we are done) we can
                // overwrite the actual (non-internal) frame buffer. This way
                // we get a nice update from interactive to refinement frames.
                if(t == T_DONE || state_color != u8vec4(0)) {
                    output_data.values[gID] = state_color;
                }
                }
            } else {
                // The colour output can be evicted independently of retained ray state.
                // A reconstruction dispatch must restore already finished rays as well.
                output_data.values[gID] = state_color;
                if(!speculative) {
                    state_depth.values[gID] = ray_distance >= 0.0 && !isnan(ray_distance)
                        ? ray_distance
                        : uintBitsToFloat(0x7F800000u);
                }
            }
        }
    }
}
