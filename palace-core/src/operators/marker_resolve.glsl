#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(std430, binding = 0) readonly buffer Colour { uint rgba[]; } colour;
layout(std430, binding = 1) readonly buffer BaseColour { uint rgba[]; } base_colour;
layout(std430, binding = 2) readonly buffer Depth { float values[]; } depth;
layout(std430, binding = 3) readonly buffer Records { uint words[]; } records;
layout(std430, binding = 4) readonly buffer Keys { uint64_t values[]; } keys;
layout(std430, binding = 5) readonly buffer MaskDepth { float values[]; } mask_depth;
layout(std430, binding = 6) readonly buffer MaskColour { uint rgba[]; } mask_colour;
layout(std430, binding = 7) writeonly buffer Output { uint rgba[]; } output_image;
declare_push_consts(consts);

vec4 unpack_rgba_bytes(uint word) {
    return vec4(float(word&255u),float((word>>8u)&255u),float((word>>16u)&255u),float(word>>24u));
}
uint pack_rgba_bytes(vec4 value) {
    uvec4 c=uvec4(round(clamp(value,0.0,255.0)));
    return c.r|(c.g<<8u)|(c.b<<16u)|(c.a<<24u);
}
vec4 over_quantized(vec4 front, vec4 back) {
    // Exact byte-domain source-over. Integer rational arithmetic avoids driver-dependent fused
    // floating-point rounding and is shared by the CPU reference compositor.
    uvec4 source=uvec4(front);
    uvec4 destination=uvec4(back);
    if (source.a==0u) return back;
    uint inverse_source_alpha=255u-source.a;
    uint alpha_numerator=source.a*255u+destination.a*inverse_source_alpha;
    uvec4 result=uvec4(0u);
    for (uint channel=0u;channel<3u;++channel) {
        uint numerator=source[channel]*source.a*255u
            +destination[channel]*destination.a*inverse_source_alpha;
        result[channel]=(numerator+alpha_numerator/2u)/alpha_numerator;
    }
    result.a=(alpha_numerator+127u)/255u;
    return vec4(result);
}
void swap_fragments_far_first(inout float a_depth,inout vec4 a,inout float b_depth,inout vec4 b) {
    if (a_depth<b_depth) {
        float d=a_depth; a_depth=b_depth; b_depth=d;
        vec4 c=a; a=b; b=c;
    }
}

void main() {
    uint index=gl_GlobalInvocationID.x;
    uint x=index%consts.memory_width;
    uint y=index/consts.memory_width;
    if (x>=consts.chunk_width || y>=consts.chunk_height) {
        output_image.rgba[index]=colour.rgba[index]; return;
    }
    uint64_t key=keys.values[x+y*consts.chunk_width];
    if (key==uint64_t(0xfffffffffffffffful)) {
        output_image.rgba[index]=colour.rgba[index]; return;
    }
    uint marker=uint(key&uint64_t(0xfffffffful));
    uint base=marker*6u;
    vec2 center=vec2(uintBitsToFloat(records.words[base+1u]),uintBitsToFloat(records.words[base+2u]));
    float radius=uintBitsToFloat(records.words[base+5u]);
    vec2 delta=vec2(x+consts.begin_x,y+consts.begin_y)-center;
    float rho=min(1.0,dot(delta,delta)/(radius*radius));
    float shade=0.55+0.45*sqrt(1.0-rho);
    uint marker_word=records.words[base];
    vec3 marker_rgb=vec3(float(marker_word&255u),float((marker_word>>8u)&255u),float((marker_word>>16u)&255u))*shade;
    float marker_depth=uintBitsToFloat(uint(key>>32));
    float volume_distance=depth.values[index];
    vec4 volume=unpack_rgba_bytes(base_colour.rgba[index]);
    float mask_distance=consts.has_masks!=0u ? mask_depth.values[index] : uintBitsToFloat(0x7f800000u);
    vec4 mask=consts.has_masks!=0u ? unpack_rgba_bytes(mask_colour.rgba[index]) : vec4(0.0);
    vec4 marker_value=vec4(floor(marker_rgb),255.0);
    // CPU reference uses a stable far-to-near sort. Sorting in that same direction is important:
    // equal-depth fragments retain volume/mask/marker order, so later families win exact ties.
    swap_fragments_far_first(volume_distance,volume,mask_distance,mask);
    swap_fragments_far_first(mask_distance,mask,marker_depth,marker_value);
    swap_fragments_far_first(volume_distance,volume,mask_distance,mask);
    vec4 resolved=vec4(0.0);
    resolved=over_quantized(volume,resolved);
    resolved=over_quantized(mask,resolved);
    resolved=over_quantized(marker_value,resolved);
    output_image.rgba[index]=pack_rgba_bytes(resolved);
}
