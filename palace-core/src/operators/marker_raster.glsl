#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_atomic_int64 : require
layout(std430, binding = 0) readonly buffer Records { uint words[]; } records;
layout(std430, binding = 1) buffer Keys { uint64_t values[]; } keys;
declare_push_consts(consts);

void main() {
    uint marker=gl_GlobalInvocationID.x;
    if (marker>=consts.marker_count) return;
    uint base=marker*6u;
    vec2 center=vec2(uintBitsToFloat(records.words[base+1u]),uintBitsToFloat(records.words[base+2u]));
    float center_depth=uintBitsToFloat(records.words[base+3u]);
    float depth_radius=uintBitsToFloat(records.words[base+4u]);
    float radius=uintBitsToFloat(records.words[base+5u]);
    int x0=max(int(round(center.x-radius)),int(consts.begin_x));
    int x1=min(int(round(center.x+radius)),int(consts.begin_x+consts.chunk_width-1u));
    int y0=max(int(round(center.y-radius)),int(consts.begin_y));
    int y1=min(int(round(center.y+radius)),int(consts.begin_y+consts.chunk_height-1u));
    float inverse=1.0/(radius*radius);
    for (int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
        vec2 delta=vec2(x,y)-center;
        float rho=dot(delta,delta)*inverse;
        if (rho>1.0) {
            if (radius>=1.0 || x!=int(round(center.x)) || y!=int(round(center.y))) continue;
            rho=0.0;
        }
        float surface=center_depth-depth_radius*sqrt(1.0-rho);
        uint local_x=uint(x)-consts.begin_x;
        uint local_y=uint(y)-consts.begin_y;
        uint index=local_x+local_y*consts.chunk_width;
        uint64_t key=(uint64_t(floatBitsToUint(surface))<<32)|uint64_t(marker);
        atomicMin(keys.values[index],key);
    }
}
