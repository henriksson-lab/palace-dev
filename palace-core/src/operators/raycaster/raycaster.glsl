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

layout(std430, binding = 6) buffer TFTableBuffer {
    u8vec4 values[];
} tf_table;

#if NUM_CHANNELS >= 2
layout(std430, binding = 7) buffer TFTableBuffer1 {
    u8vec4 values[];
} tf_table_1;
#endif

#if NUM_CHANNELS >= 3
layout(std430, binding = 8) buffer TFTableBuffer2 {
    u8vec4 values[];
} tf_table_2;
#endif

#if NUM_CHANNELS >= 4
layout(std430, binding = 9) buffer TFTableBuffer3 {
    u8vec4 values[];
} tf_table_3;
#endif

#if NUM_CHANNELS == 4
layout(std430, binding = 10) buffer PreviousScalarBuffer {
    float values[];
} state_previous;
#elif NUM_CHANNELS == 3
layout(std430, binding = 9) buffer PreviousScalarBuffer {
    float values[];
} state_previous;
#elif NUM_CHANNELS == 2
layout(std430, binding = 8) buffer PreviousScalarBuffer {
    float values[];
} state_previous;
#else
layout(std430, binding = 7) buffer PreviousScalarBuffer {
    float values[];
} state_previous;
#endif

#ifdef DISPLACEMENT_BINDING
// Per-channel uniform cubic B-spline displacement (pull-back), summed over up to four grids
// (levels) with two or three axes. Header: 16 floats per channel: level count, offset x, y, z
// (added to the source-physical point to obtain the field frame), unit_scale (field units ->
// source physical units), level table offset. Level record: 16 floats: dims, axis 0, 1, 2,
// n 0, 1, 2, origin 0, 1, 2, inverse spacing 0, 1, 2, coefficient offset.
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
    uint table = uint(displacement.values[h + 5u]);
    int dims = int(displacement.values[table]);
    ivec3 axes = ivec3(int(displacement.values[table + 1u]), int(displacement.values[table + 2u]),
                       int(displacement.values[table + 3u]));
    vec3 d = vec3(0.0);
    for(int level = 0; level < 4; ++level) {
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
        uint coefficients = uint(displacement.values[r + 13u]);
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

u8vec4 classify(float val) {
    u8vec4 result;
    apply_tf(tf_table.values, consts.tf_len, consts.tf_min, consts.tf_max, val, result);
    return result;
}

#if NUM_CHANNELS >= 2
u8vec4 classify_1(float val) {
    u8vec4 result;
    apply_tf(
        tf_table_1.values,
        consts.tf_len_1,
        consts.tf_min_1,
        consts.tf_max_1,
        val,
        result
    );
    return result;
}
#endif

#if NUM_CHANNELS >= 3
u8vec4 classify_2(float val) {
    u8vec4 result;
    apply_tf(
        tf_table_2.values,
        consts.tf_len_2,
        consts.tf_min_2,
        consts.tf_max_2,
        val,
        result
    );
    return result;
}
#endif

#if NUM_CHANNELS >= 4
u8vec4 classify_3(float val) {
    u8vec4 result;
    apply_tf(
        tf_table_3.values,
        consts.tf_len_3,
        consts.tf_min_3,
        consts.tf_max_3,
        val,
        result
    );
    return result;
}
#endif

u8vec4 classify_channel(uint channel, float value) {
    if(channel == 0u) {
        return classify(value);
    }
#if NUM_CHANNELS >= 2
    if(channel == 1u) {
        return classify_1(value);
    }
#endif
#if NUM_CHANNELS >= 3
    if(channel == 2u) {
        return classify_2(value);
    }
#endif
#if NUM_CHANNELS >= 4
    if(channel == 3u) {
        return classify_3(value);
    }
#endif
    return u8vec4(0);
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
bool update_multi_channel_state(
    inout float t,
    inout u8vec4 state_color,
    u8vec4 samples[NUM_CHANNELS],
    float step_size
) {
    const float REFERENCE_STEP_SIZE_INV = 256.0;
    // Channel order is part of the scene contract. Compose every channel at this physical sample,
    // then advance the ray accumulator once; blending completed 2-D frames would be incorrect.
    vec4 layer = vec4(0.0);
    for(uint channel = 0u; channel < NUM_CHANNELS; ++channel) {
        vec4 sample_value = to_uniform(samples[channel]);
        sample_value.a = 1.0 - pow(
            1.0 - sample_value.a, step_size * REFERENCE_STEP_SIZE_INV);
        layer.rgb += (1.0 - layer.a) * sample_value.a * sample_value.rgb;
        layer.a += (1.0 - layer.a) * sample_value.a;
    }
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

void main()
{
    uvec2 out_pos = gl_GlobalInvocationID.xy;
    uvec2 out_mem_dim = to_glsl(consts.out_mem_dim);
    uint gID = out_pos.x + out_pos.y * out_mem_dim.x;

    QueryTableType request_table = QueryTableType(consts.request_table);
    UseTableType use_table = UseTableType(consts.use_table);

    EEPoint eep;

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
                : state_previous.values[gID * NUM_CHANNELS];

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
                ChunkSampleState additional_sample_states[NUM_CHANNELS - 1];
                for(uint channel = 1u; channel < NUM_CHANNELS; ++channel) {
                    additional_sample_states[channel - 1u] = init_chunk_sample_state();
                }
#endif
                ChunkSampleState cbt_sample_state = init_chunk_sample_state();

                while(t <= t_end) {
                    float alpha = t/t_end;
                    float pixel_dist_x = start_pixel_dist_x * (1.0-alpha) + end_pixel_dist_x * alpha;
                    float pixel_dist_y = start_pixel_dist_y * (1.0-alpha) + end_pixel_dist_y * alpha;

                    while(level_num < consts.num_levels - 1) {
                        uint next = level_num+1;
                        bool any_channel_needs_finer = false;
                        for(uint channel = 0u; channel < NUM_CHANNELS; ++channel) {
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
                    for(uint channel = 1u; channel < NUM_CHANNELS; ++channel) {
                        LOD channel_level = vol.levels[channel * consts.num_levels + level_num];
                        vec3 channel_dir = source_from_ray_direction(channel_level, dir);
                        float channel_step = length(
                            abs(channel_dir) * to_glsl_vec3(channel_level.spacing)
                        ) / oversampling_factor;
                        step = min(step, channel_step);
                    }
#endif

                    #ifdef CONST_TABLE_DTYPE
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
                        uint64_t query_value = pack_tensor_query_value(cbt_sample_state.chunk_pos_linear, level_num + consts.num_levels);
                        try_insert_into_hash_table(request_table.values, REQUEST_TABLE_SIZE, query_value);
                        break;
                    } else /*cbt_sample_state.result == SAMPLE_RES_OUTSIDE*/ {
                        // Should only happen at the border of the volume due to rounding errors
                    }
                    #endif

                    float sampled_intensity;

                    #ifdef SHADING_NONE
                    INPUT_DTYPE sampled_intensity_raw;
                    try_sample(INPUT_DTYPE, 3, pos_voxel, m_in, level.page_table_root, use_table, USE_TABLE_SIZE, sample_state, sampled_intensity_raw);
                    sampled_intensity = float(sampled_intensity_raw);
                    #else
                    float[3] grad_f;
                    try_sample_with_grad(INPUT_DTYPE, 3, pos_voxel, m_in, level.page_table_root, use_table, USE_TABLE_SIZE, sample_state, sampled_intensity, grad_f);
                    #endif


                    #if NUM_CHANNELS >= 2
                    {
                        u8vec4 sample_colors[NUM_CHANNELS];
                        bool additional_missing = false;
                        bool any_found = false;
                        if(sample_state.result == SAMPLE_RES_NOT_PRESENT) {
                            uint64_t query_value = pack_tensor_query_value(
                                sample_state.chunk_pos_linear, level_num);
                            try_insert_into_hash_table(
                                request_table.values, REQUEST_TABLE_SIZE, query_value);
                            additional_missing = true;
                        } else if(sample_state.result == SAMPLE_RES_FOUND) {
                            sample_colors[0] = classify(sampled_intensity);
                            any_found = true;
                        } else {
                            sample_colors[0] = u8vec4(0);
                        }
                        for(uint channel = 1u; channel < NUM_CHANNELS; ++channel) {
                            uint tensor_level = channel * consts.num_levels + level_num;
                            LOD channel_level = vol.levels[tensor_level];
                            TensorMetaData(3) channel_metadata;
                            channel_metadata.dimensions = channel_level.dimensions.vals;
                            channel_metadata.chunk_size = channel_level.chunk_size.vals;
                            vec3 channel_point = displace_point(
                                channel, source_from_ray_point(channel_level, p_ray));
                            vec3 channel_voxel = round(world_to_voxel(channel_point, channel_level));
                            float[3] channel_position = from_glsl(channel_voxel);
                            INPUT_DTYPE channel_intensity_raw;
                            try_sample(
                                INPUT_DTYPE,
                                3,
                                channel_position,
                                channel_metadata,
                                channel_level.page_table_root,
                                use_table,
                                USE_TABLE_SIZE,
                                additional_sample_states[channel - 1u],
                                channel_intensity_raw
                            );
                            if(additional_sample_states[channel - 1u].result == SAMPLE_RES_NOT_PRESENT) {
                                uint64_t query_value = pack_tensor_query_value(
                                    additional_sample_states[channel - 1u].chunk_pos_linear,
                                    tensor_level
                                );
                                try_insert_into_hash_table(
                                    request_table.values, REQUEST_TABLE_SIZE, query_value);
                                // Request the other channels at this same ray position now,
                                // rather than serializing one channel per GPU feedback round.
                                // Nothing is composited until all required samples are resident.
                                additional_missing = true;
                                continue;
                            }
                            if(additional_sample_states[channel - 1u].result == SAMPLE_RES_OUTSIDE) {
                                sample_colors[channel] = u8vec4(0);
                            } else {
                                sample_colors[channel] = classify_channel(
                                    channel, float(channel_intensity_raw));
                                any_found = true;
                            }
                        }
                        if(additional_missing) {
                            break;
                        }
                        if(!any_found) {
                            t += step;
                            continue;
                        }
                        float sample_t = t;
                        float norm_step = step / diag;
                        bool contributed = update_multi_channel_state(
                            t, state_color, sample_colors, norm_step);
                        if(contributed && ray_distance == uintBitsToFloat(0x7F800000u)) {
                            ray_distance = eep.entry_distance + sample_t;
                        }
                    }
                    #else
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
                        uint64_t query_value = pack_tensor_query_value(sample_state.chunk_pos_linear, level_num);
                        try_insert_into_hash_table(request_table.values, REQUEST_TABLE_SIZE, query_value);
                        break;
                    } else /*sample_state.result == SAMPLE_RES_OUTSIDE*/ {
                        // Should only happen at the border of the volume due to rounding errors
                    }
                    #endif


                    t += step;
                }
                if(t > t_end) {
                    t = T_DONE;
                }

                state_cache.values[gID] = t;
                state_colors.values[gID] = state_color;
                state_previous.values[gID * NUM_CHANNELS] = previous_intensity;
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
            } else {
                // The colour output can be evicted independently of retained ray state.
                // A reconstruction dispatch must restore already finished rays as well.
                output_data.values[gID] = state_color;
                state_depth.values[gID] = ray_distance >= 0.0 && !isnan(ray_distance)
                    ? ray_distance
                    : uintBitsToFloat(0x7F800000u);
            }
        }
    }
}
