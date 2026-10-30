layout(std430, binding = 0) readonly buffer Colour { uint rgba[]; } colour;
layout(std430, binding = 1) readonly buffer VolumeDepth { float values[]; } volume_depth;
layout(std430, binding = 2) buffer MaskDepth { float values[]; } mask_depth;
layout(std430, binding = 3) buffer MaskColour { uint rgba[]; } mask_colour;
layout(std430, binding = 4) readonly buffer Indices { uint values[]; } indices;
layout(std430, binding = 5) readonly buffer Palette { uint rgba[]; } palette;
layout(std430, binding = 6) readonly buffer Params { uint words[]; } params;
layout(std430, binding = 7) writeonly buffer Output { uint rgba[]; } output_image;

declare_push_consts(consts);

uvec3 dimensions() { return uvec3(params.words[0],params.words[1],params.words[2]); }
uvec3 occupied_minimum() { return uvec3(params.words[3],params.words[4],params.words[5]); }
uvec3 occupied_maximum() { return uvec3(params.words[6],params.words[7],params.words[8]); }
vec3 scene_to_voxel_point(vec3 point, float homogeneous) {
    return vec3(
        dot(vec4(point,homogeneous),vec4(uintBitsToFloat(params.words[9]),uintBitsToFloat(params.words[10]),uintBitsToFloat(params.words[11]),uintBitsToFloat(params.words[12]))),
        dot(vec4(point,homogeneous),vec4(uintBitsToFloat(params.words[13]),uintBitsToFloat(params.words[14]),uintBitsToFloat(params.words[15]),uintBitsToFloat(params.words[16]))),
        dot(vec4(point,homogeneous),vec4(uintBitsToFloat(params.words[17]),uintBitsToFloat(params.words[18]),uintBitsToFloat(params.words[19]),uintBitsToFloat(params.words[20]))));
}

uint class_at(ivec3 voxel) {
    uvec3 shape=dimensions();
    if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(shape)))) return 0u;
    uint linear = uint(voxel.z) * shape.x * shape.y
                + uint(voxel.y) * shape.x + uint(voxel.x);
    return indices.values[linear];
}

bool included(ivec3 voxel) {
    uint klass = class_at(voxel);
    if (klass == 0u) return false;
    if ((params.words[22]&2u)==0u) return true;
    const ivec3 offsets[6] = ivec3[6](
        ivec3(-1,0,0), ivec3(1,0,0), ivec3(0,-1,0),
        ivec3(0,1,0), ivec3(0,0,-1), ivec3(0,0,1));
    for (int i = 0; i < 6; ++i) {
        ivec3 other = voxel + offsets[i];
        bool in_bounds = all(greaterThanEqual(other, ivec3(0)))
                      && all(lessThan(other, ivec3(dimensions())));
        if ((in_bounds && class_at(other) != klass)
            || (!in_bounds && (params.words[22]&4u)==0u)) return true;
    }
    return false;
}

vec3 local_normal(ivec3 voxel) {
    float weights[3] = float[3](1.0, 2.0, 1.0);
    uint klass = class_at(voxel);
    vec3 gradient = vec3(0.0);
    for (int oz=-1; oz<=1; ++oz) for (int oy=-1; oy<=1; ++oy) {
        float w=weights[oz+1]*weights[oy+1];
        gradient.x += w * (float(class_at(voxel+ivec3(-1,oy,oz))==klass)
                         - float(class_at(voxel+ivec3( 1,oy,oz))==klass));
    }
    for (int oz=-1; oz<=1; ++oz) for (int ox=-1; ox<=1; ++ox) {
        float w=weights[oz+1]*weights[ox+1];
        gradient.y += w * (float(class_at(voxel+ivec3(ox,-1,oz))==klass)
                         - float(class_at(voxel+ivec3(ox, 1,oz))==klass));
    }
    for (int oy=-1; oy<=1; ++oy) for (int ox=-1; ox<=1; ++ox) {
        float w=weights[oy+1]*weights[ox+1];
        gradient.z += w * (float(class_at(voxel+ivec3(ox,oy,-1))==klass)
                         - float(class_at(voxel+ivec3(ox,oy, 1))==klass));
    }
    float length_squared = dot(gradient, gradient);
    return length_squared > 0.0 ? gradient * inversesqrt(length_squared) : vec3(0.0);
}

bool ray_hit(vec3 scene_origin_zyx, vec3 scene_direction_zyx,
             out float distance, out ivec3 voxel) {
    uvec3 occupied_min=occupied_minimum();
    uvec3 occupied_max=occupied_maximum();
    uvec3 shape=dimensions();
    vec3 origin = scene_to_voxel_point(scene_origin_zyx, 1.0);
    vec3 direction = scene_to_voxel_point(scene_direction_zyx, 0.0);
    float enter = 0.0;
    float exit_distance = 3.402823466e+38;
    for (int axis=0; axis<3; ++axis) {
        if (abs(direction[axis]) <= 1.192092896e-7) {
            if (origin[axis] < float(occupied_min[axis]) || origin[axis] > float(occupied_max[axis])) return false;
        } else {
            float near_value = (float(occupied_min[axis])-origin[axis])/direction[axis];
            float far_value = (float(occupied_max[axis])-origin[axis])/direction[axis];
            if (near_value > far_value) { float swap=near_value; near_value=far_value; far_value=swap; }
            enter=max(enter,near_value); exit_distance=min(exit_distance,far_value);
        }
    }
    if (enter > exit_distance || exit_distance < 0.0) return false;
    distance=max(enter,0.0)+0.0001;
    vec3 start=origin+direction*distance;
    voxel=clamp(ivec3(floor(start)), ivec3(occupied_min), ivec3(occupied_max)-1);
    ivec3 step_direction=ivec3(greaterThanEqual(direction,vec3(0.0)))*2-1;
    vec3 delta=vec3(
        abs(direction.x)<=1.192092896e-7 ? 3.402823466e+38 : 1.0/abs(direction.x),
        abs(direction.y)<=1.192092896e-7 ? 3.402823466e+38 : 1.0/abs(direction.y),
        abs(direction.z)<=1.192092896e-7 ? 3.402823466e+38 : 1.0/abs(direction.z));
    vec3 boundary=mix(vec3(voxel),vec3(voxel)+1.0,greaterThan(step_direction,ivec3(0)));
    vec3 next=(boundary-origin)/direction;
    for (uint iteration=0u; iteration < shape.x+shape.y+shape.z+3u && distance<=exit_distance; ++iteration) {
        if (included(voxel)) return true;
        int axis = next.x<=next.y && next.x<=next.z ? 0 : (next.y<=next.z ? 1 : 2);
        distance=next[axis]; next[axis]+=delta[axis]; voxel[axis]+=step_direction[axis];
        if (voxel[axis] < int(occupied_min[axis]) || voxel[axis] >= int(occupied_max[axis])) break;
    }
    return false;
}

vec4 unpack_rgba(uint word) {
    return vec4(float(word&255u),float((word>>8u)&255u),float((word>>16u)&255u),float(word>>24u))/255.0;
}
uint pack_rgba(vec4 value) {
    uvec4 c=uvec4(round(clamp(value,0.0,1.0)*255.0));
    return c.r | (c.g<<8u) | (c.b<<16u) | (c.a<<24u);
}
vec4 over(vec4 front, vec4 back) {
    float alpha=front.a+back.a*(1.0-front.a);
    vec3 premultiplied=front.rgb*front.a+back.rgb*back.a*(1.0-front.a);
    return vec4(alpha>0.0 ? premultiplied/alpha : vec3(0.0),alpha);
}

void main() {
    uint index=gl_GlobalInvocationID.x;
    uint local_x=index%consts.memory_width;
    uint local_y=index/consts.memory_width;
    if (local_x>=consts.chunk_width || local_y>=consts.chunk_height) {
        output_image.rgba[index]=colour.rgba[index]; return;
    }
    float horizontal=2.0*(float(local_x+consts.begin_x)+0.5)/float(consts.frame_width)-1.0;
    float vertical=1.0-2.0*(float(local_y+consts.begin_y)+0.5)/float(consts.frame_height);
    float aspect=float(consts.frame_width)/float(consts.frame_height);
    vec3 origin=vec3(consts.origin_z,consts.origin_y,consts.origin_x);
    vec3 ray=normalize(vec3(consts.forward_z,consts.forward_y,consts.forward_x)
        +vec3(consts.right_z,consts.right_y,consts.right_x)*horizontal*aspect*consts.focal_scale
        +vec3(consts.up_z,consts.up_y,consts.up_x)*vertical*consts.focal_scale);
    float hit_distance; ivec3 voxel;
    uint word=colour.rgba[index];
    if (ray_hit(origin,ray,hit_distance,voxel) && hit_distance < mask_depth.values[index]) {
        uint klass=class_at(voxel);
        uint source_word = klass>0u && klass<=palette.rgba.length()
            ? palette.rgba[klass-1u] : params.words[21];
        vec4 source=unpack_rgba(source_word);
        if ((params.words[22]&1u)!=0u) {
            // scene_to_voxel's 3x3 is inverse rotation divided by voxel size. Its transpose maps
            // a voxel-space gradient back to scene ZYX; abs makes lighting two-sided.
            // Rows 0..2 are the inverse physical transform. Its transpose maps gradients back.
            mat3 inverse_linear=mat3(
                uintBitsToFloat(params.words[9]),uintBitsToFloat(params.words[13]),uintBitsToFloat(params.words[17]),
                uintBitsToFloat(params.words[10]),uintBitsToFloat(params.words[14]),uintBitsToFloat(params.words[18]),
                uintBitsToFloat(params.words[11]),uintBitsToFloat(params.words[15]),uintBitsToFloat(params.words[19]));
            vec3 normal=normalize(transpose(inverse_linear)*local_normal(voxel));
            source.rgb*=0.28+0.72*min(1.0,abs(dot(normal,-ray)));
        }
        vec4 destination=unpack_rgba(word);
        word=pack_rgba(hit_distance<=volume_depth.values[index]
            ? over(source,destination) : over(destination,source));
        mask_depth.values[index]=hit_distance;
        mask_colour.rgba[index]=pack_rgba(source);
    }
    output_image.rgba[index]=word;
}
