// Portable projection -> tile binning -> nearest surface/vector compositing in depth order.
// No 64-bit atomics and no per-pixel scan of the complete primitive collection.
struct Params { dims:vec4u, bins:vec4u, origin:vec4f, forward:vec4f, right:vec4f, up:vec4f, radius_axes:array<vec4f,3>, limits:vec4u, mesh:vec4u, };
@group(0) @binding(0) var<storage,read> source:array<u32>;
@group(0) @binding(1) var<storage,read_write> projected:array<u32>;
@group(0) @binding(2) var<storage,read_write> depth_keys:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read_write> links:array<u32>;
@group(0) @binding(4) var<storage,read_write> counters:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> frame:array<u32>;
@group(0) @binding(6) var<uniform> p:Params;
@group(0) @binding(7) var<storage,read_write> winners:array<atomic<u32>>;
@group(0) @binding(8) var<storage,read> mesh_data:array<u32>;
// Depth keys are the bits of finite, non-negative distances, so they order like the distances
// and below NO_HIT_KEY (the f32::INFINITY pattern), which marks both an empty depth key and a
// coverage miss. No float infinity is ever formed or compared: Tint rejects a constant-evaluated
// one and WGSL lets implementations assume none at runtime.
const NO_HIT_KEY:u32=0x7f800000u;
const MAX_FINITE:f32=3.402823466e38;
fn annotation_count()->u32{return p.limits.y;}
fn is_mesh(i:u32)->bool{return i>=annotation_count();}
fn mesh_face(i:u32)->u32{return i-annotation_count();}
fn mesh_face_word(i:u32,k:u32)->u32{return mesh_data[p.mesh.x+mesh_face(i)*4u+k];}
fn mesh_style_word(i:u32,k:u32)->u32{return mesh_data[p.mesh.y+mesh_face_word(i,3u)*4u+k];}
fn primitive_flags(i:u32)->u32{if(is_mesh(i)){return 3u;}return source[i*13u];}
fn primitive_id(i:u32)->u32{if(is_mesh(i)){return mesh_style_word(i,0u);}return source[i*13u+1u];}
fn primitive_color(i:u32)->u32{if(is_mesh(i)){return mesh_style_word(i,1u);}return source[i*13u+2u];}
fn mesh_flags(i:u32)->u32{return mesh_style_word(i,2u);}
fn annotation_vertex(base:u32)->vec3f{return vec3f(bitcast<f32>(source[base]),bitcast<f32>(source[base+1u]),bitcast<f32>(source[base+2u]));}
fn mesh_vertex(index:u32)->vec3f{let base=index*6u;return vec3f(bitcast<f32>(mesh_data[base]),bitcast<f32>(mesh_data[base+1u]),bitcast<f32>(mesh_data[base+2u]));}
fn mesh_normal(index:u32)->vec3f{let base=index*6u+3u;return vec3f(bitcast<f32>(mesh_data[base]),bitcast<f32>(mesh_data[base+1u]),bitcast<f32>(mesh_data[base+2u]));}
fn primitive_vertex(i:u32,k:u32)->vec3f{if(is_mesh(i)){return mesh_vertex(mesh_face_word(i,k));}return annotation_vertex(i*13u+4u+k*3u);}
fn finite(v:vec3f)->bool{return all(abs(v)<=vec3f(MAX_FINITE));}
fn project(v:vec3f)->vec4f {
 let d=v-p.origin.xyz;let z=dot(d,p.forward.xyz);if(z<=0.000001){return vec4f(0.);}
 let aspect=f32(p.dims.x)/f32(p.dims.y);
 let xy=vec2f(dot(d,p.right.xyz)/(z*aspect*p.origin.w),dot(d,p.up.xyz)/(z*p.origin.w));
 return vec4f((xy.x+1.)*0.5*f32(p.dims.x)-0.5,(1.-xy.y)*0.5*f32(p.dims.y)-0.5,length(d),1.);
}
@compute @workgroup_size(8,8) fn clear(@builtin(global_invocation_id) id:vec3u) {
 if(id.y==0u && id.x<5u){atomicStore(&counters[id.x],0u);}
 if(all(id.xy<p.dims.xy)){let at=id.y*p.dims.x+id.x;for(var lane=0u;lane<2u;lane++){let slot=at+lane*p.dims.x*p.dims.y;atomicStore(&depth_keys[slot],NO_HIT_KEY);atomicStore(&winners[slot],0xffffffffu);}}
}
fn reserve(counter:u32,amount:u32,limit:u32,flag:u32)->u32 {
 // A rejected reservation may overshoot once per admitted primitive, then return.
 // Primitive capacity is bounded by the projected storage buffer binding; each
 // reservation adds at most 16x16 pixels. Failure invalidates the entire output.
 let old=atomicAdd(&counters[counter],amount);
 if(old>limit || amount>limit-old){atomicOr(&counters[1],flag);return 0xffffffffu;}
 return old;
}
@compute @workgroup_size(64) fn project_bin(@builtin(global_invocation_id) id:vec3u) {
 let i=id.x+id.y*p.limits.w;if(i>=p.dims.z){return;}atomicAdd(&counters[2],1u);
 let src=i*13u;let dst=i*16u;projected[dst+14u]=0u;
 let flags=primitive_flags(i);let kind=flags&255u;
 // Only legacy sparse surface triangles can already have been integrated by the volume
 // ray-march. Indexed mesh assets are a separate retained annotation path even though their
 // stable renderer IDs occupy the same high range.
 if(!is_mesh(i)&&kind==3u&&p.bins.w!=0u&&primitive_id(i)>0x80000000u){return;}
 if((primitive_color(i)>>24u)==255u){return;}
 var wa=primitive_vertex(i,0u);var wb=primitive_vertex(i,1u);let wc=primitive_vertex(i,2u);
 if(is_mesh(i)&&(mesh_flags(i)&1u)==0u){let n=cross(wb-wa,wc-wa);if(dot(n,p.origin.xyz-(wa+wb+wc)/3.)<=0.){return;}}
 let near=0.000002;
 let za=dot(wa-p.origin.xyz,p.forward.xyz);let zb=dot(wb-p.origin.xyz,p.forward.xyz);
 if(kind==2u){
  if(za<near && zb<near){return;}
  if(za<near){wa=mix(wa,wb,clamp((near-za)/(zb-za),0.,1.));}
  if(zb<near){wb=mix(wb,wa,clamp((near-zb)/(dot(wa-p.origin.xyz,p.forward.xyz)-zb),0.,1.));}
 }
 let a=project(wa);var b=a;var c=a;
 if(kind>=2u){b=project(wb);}if(kind==3u){c=project(wc);}
 if(a.w==0. || b.w==0. || c.w==0.){
  if(kind==3u && (a.w!=0. || b.w!=0. || c.w!=0.)){atomicOr(&counters[1],4u);}return;
 }
 var radius=0.;if(!is_mesh(i)){radius=bitcast<f32>(source[src+3u]);}
 if(kind==3u){radius=0.;}else{
  if((flags&512u)==0u){
   let center=select(wa,(wa+wb)*0.5,kind==2u);let cp=project(center);var rr=0.;
   for(var k=0u;k<3u;k++){let offset=radius*p.radius_axes[k].xyz;let q=project(center+offset);if(q.w!=0.){rr=max(rr,length(q.xy-cp.xy));}}
   radius=rr;
  }
  var floor_radius=select(1.5,1.,kind==2u);if((flags&256u)!=0u){floor_radius=6.;}radius=max(radius,floor_radius);
 }
 if(!finite(a.xyz)||!finite(b.xyz)||!finite(c.xyz)||!(radius>=0. && radius<=MAX_FINITE)){atomicOr(&counters[1],8u);return;}
 let lo=min(a.xy,min(b.xy,c.xy))-vec2f(radius);let hi=max(a.xy,max(b.xy,c.xy))+vec2f(radius);
 let low=vec2u(clamp(floor(lo),vec2f(0.),vec2f(f32(p.dims.x),f32(p.dims.y))));
 let high=vec2u(clamp(ceil(hi)+vec2f(1.),vec2f(0.),vec2f(f32(p.dims.x),f32(p.dims.y))));
 if(any(low>=high)){return;}
 let vertices=array<vec3f,3>(a.xyz,b.xyz,c.xyz);
 for(var v=0u;v<3u;v++){for(var k=0u;k<3u;k++){projected[dst+v*3u+k]=bitcast<u32>(vertices[v][k]);}}
 projected[dst+9u]=bitcast<u32>(radius);projected[dst+10u]=low.x;projected[dst+11u]=low.y;projected[dst+12u]=high.x;projected[dst+13u]=high.y;projected[dst+14u]=1u;
 atomicAdd(&counters[3],1u);
 let tile_low=low/p.dims.w;let tile_high=(high-vec2u(1u))/p.dims.w;
 for(var y=tile_low.y;y<=tile_high.y;y++){for(var x=tile_low.x;x<=tile_high.x;x++){
  // Fine meshes contain many subpixel triangles. Account only the intersection
  // of this primitive's pixel bounds with the tile, matching raster_tile below.
  let tile_origin=vec2u(x,y)*p.dims.w;
  let pixel_low=max(low,tile_origin);let pixel_high=min(high,tile_origin+vec2u(p.dims.w));
  let extent=pixel_high-pixel_low;
  let work=reserve(4u,extent.x*extent.y,p.limits.x,2u);if(work==0xffffffffu){return;}
  let slot=reserve(0u,1u,p.bins.z,1u);if(slot==0xffffffffu){return;}
  let tile=y*p.bins.x+x;links[slot*2u]=i;links[slot*2u+1u]=tile;
 }}
}
fn projected_vertex(base:u32)->vec3f{return vec3f(bitcast<f32>(projected[base]),bitcast<f32>(projected[base+1u]),bitcast<f32>(projected[base+2u]));}
fn cross2(a:vec3f,b:vec3f,pixel:vec2f)->f32{return (pixel.x-a.x)*(b.y-a.y)-(pixel.y-a.y)*(b.x-a.x);}
// Each bin entry owns one primitive/tile pair. Two parallel reductions avoid
// serial pointer walks and keep exact nearest-distance/declaration-order ties.
// The depth key of primitive i at pixel, or NO_HIT_KEY.
fn coverage(i:u32,pixel:vec2f)->u32{
 let miss=NO_HIT_KEY;let x=u32(pixel.x);let y=u32(pixel.y);let dst=i*16u;
 if(x<projected[dst+10u]||y<projected[dst+11u]||x>=projected[dst+12u]||y>=projected[dst+13u]){return miss;}
 let flags=primitive_flags(i);let kind=flags&255u;let radius=bitcast<f32>(projected[dst+9u]);
 let a=projected_vertex(dst);let b=projected_vertex(dst+3u);let c=projected_vertex(dst+6u);var hit=a.z;
 if(kind==1u){if(distance(pixel,a.xy)>radius){return miss;}}
 else if(kind==2u){let along=b.xy-a.xy;let squared=dot(along,along);var t=0.;if(squared>0.){t=clamp(dot(pixel-a.xy,along)/squared,0.,1.);}if(distance(pixel,a.xy+t*along)>radius){return miss;}hit=a.z+t*(b.z-a.z);}
 else{let ab=cross2(a,b,pixel);let bc=cross2(b,c,pixel);let ca=cross2(c,a,pixel);let den=cross2(a,b,c.xy);
  if(!((ab>=0.&&bc>=0.&&ca>=0.)||(ab<=0.&&bc<=0.&&ca<=0.))||abs(den)<=0.000001){return miss;}
  if(is_mesh(i)&&(mesh_flags(i)&4u)!=0u){
   let edge_distance=min(distance(pixel,a.xy+clamp(dot(pixel-a.xy,b.xy-a.xy)/max(dot(b.xy-a.xy,b.xy-a.xy),0.000001),0.,1.)*(b.xy-a.xy)),min(distance(pixel,b.xy+clamp(dot(pixel-b.xy,c.xy-b.xy)/max(dot(c.xy-b.xy,c.xy-b.xy),0.000001),0.,1.)*(c.xy-b.xy)),distance(pixel,c.xy+clamp(dot(pixel-c.xy,a.xy-c.xy)/max(dot(a.xy-c.xy,a.xy-c.xy),0.000001),0.,1.)*(a.xy-c.xy))));
   if(edge_distance>1.25){return miss;}
  }
  hit=a.z+cross2(a,c,pixel)/(-den)*(b.z-a.z)+ab/den*(c.z-a.z);
 }
 if((flags&0x80000000u)!=0u){hit=0.;}
 let at=y*p.dims.x+x;let surface=frame[p.dims.x*p.dims.y+at];
 if(!(hit>=0.&&hit<=MAX_FINITE)){atomicOr(&counters[1],8u);return miss;}
 if(surface!=NO_HIT_KEY&&hit>bitcast<f32>(surface)){return miss;}return bitcast<u32>(hit);
}
fn raster_tile(group:vec3u,local:vec3u,choose_id:bool){
 let link=group.y*256u+group.x;
 if(link>=atomicLoad(&counters[0])||atomicLoad(&counters[1])!=0u){return;}
 let i=links[link*2u];let tile=links[link*2u+1u];let origin=vec2u(tile%p.bins.x,tile/p.bins.x)*p.dims.w;
 let dst=i*16u;
 let low=max(origin,vec2u(projected[dst+10u],projected[dst+11u]));
 let high=min(origin+vec2u(p.dims.w),vec2u(projected[dst+12u],projected[dst+13u]));
 for(var dy=0u;dy<2u;dy++){for(var dx=0u;dx<2u;dx++){
  let pixel=low+local.xy+vec2u(dx,dy)*8u;if(any(pixel>=high)){continue;}
  let key=coverage(i,vec2f(pixel));if(key==NO_HIT_KEY){continue;}
  // Surface and vector winners must coexist so translucent tissue can transmit a vessel.
  let surface_primitive=is_mesh(i);
  let lane=select(1u,0u,surface_primitive);
  let at=pixel.y*p.dims.x+pixel.x+lane*p.dims.x*p.dims.y;
  if(choose_id){if(key==atomicLoad(&depth_keys[at])){atomicMin(&winners[at],i);}}
  else{atomicMin(&depth_keys[at],key);}
 }}
}
@compute @workgroup_size(8,8) fn nearest(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){raster_tile(group,local,false);}
@compute @workgroup_size(8,8) fn choose_nearest_id(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){raster_tile(group,local,true);}
fn blend_fragment(best:u32,pixel:vec2u,dst:u32)->u32 {
 if(best==0xffffffffu){return dst;}
 let color=primitive_color(best);let alpha=1.-f32(color>>24u)/255.;let dst_alpha=f32(dst>>24u)/255.;let out_alpha=alpha+dst_alpha*(1.-alpha);
 if(out_alpha<=0.){return 0u;}
 var shade=1.;if(is_mesh(best)){
  let base=best*16u;let a=projected_vertex(base);let b=projected_vertex(base+3u);let c=projected_vertex(base+6u);let pp=vec2f(pixel);let den=cross2(a,b,c.xy);
  var n=normalize(cross(primitive_vertex(best,1u)-primitive_vertex(best,0u),primitive_vertex(best,2u)-primitive_vertex(best,0u)));
  if((mesh_flags(best)&2u)!=0u&&abs(den)>0.000001){let wb=cross2(a,c,pp)/(-den);let wc=cross2(a,b,pp)/den;let wa=1.-wb-wc;n=normalize(wa*mesh_normal(mesh_face_word(best,0u))+wb*mesh_normal(mesh_face_word(best,1u))+wc*mesh_normal(mesh_face_word(best,2u)));}
  let lambert=select(max(0.,dot(n,-p.forward.xyz)),abs(dot(n,p.forward.xyz)),(mesh_flags(best)&1u)!=0u);shade=0.25+0.75*lambert;
 }
 let rgb=shade*vec3f(f32((color>>16u)&255u),f32((color>>8u)&255u),f32(color&255u));let bg=vec3f(f32(dst&255u),f32((dst>>8u)&255u),f32((dst>>16u)&255u));
 let out_rgb=vec3u(round(clamp((rgb*alpha+bg*dst_alpha*(1.-alpha))/out_alpha,vec3f(0.),vec3f(255.))));
 return out_rgb.x|(out_rgb.y<<8u)|(out_rgb.z<<16u)|(u32(round(out_alpha*255.))<<24u);
}
@compute @workgroup_size(8,8) fn resolve(@builtin(global_invocation_id) id:vec3u){
 let x=id.x;let y=id.y;if(x>=p.dims.x||y>=p.dims.y||atomicLoad(&counters[1])!=0u){return;}
 let at=y*p.dims.x+x;let surface=atomicLoad(&winners[at]);let vector=atomicLoad(&winners[at+p.dims.x*p.dims.y]);
 let surface_depth=atomicLoad(&depth_keys[at]);let vector_depth=atomicLoad(&depth_keys[at+p.dims.x*p.dims.y]);
 var color=frame[at];
 // Far-to-near alpha over preserves ordinary opaque occlusion. Explicit on-top vectors
 // retain depth zero as an optional display mode; ordinary vectors use their real depth.
 if(vector_depth<surface_depth||(vector_depth==surface_depth&&vector<surface)){color=blend_fragment(surface,id.xy,color);color=blend_fragment(vector,id.xy,color);}
 else{color=blend_fragment(vector,id.xy,color);color=blend_fragment(surface,id.xy,color);}
 frame[at]=color;
}
