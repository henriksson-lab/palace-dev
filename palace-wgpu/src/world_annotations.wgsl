// Portable projection -> tile binning -> deterministic nearest-fragment compositing.
// No 64-bit atomics and no per-pixel scan of the complete primitive collection.
struct Params { dims:vec4u, bins:vec4u, origin:vec4f, forward:vec4f, right:vec4f, up:vec4f, radius_axes:array<vec4f,3>, limits:vec4u, };
@group(0) @binding(0) var<storage,read> source:array<u32>;
@group(0) @binding(1) var<storage,read_write> projected:array<u32>;
@group(0) @binding(2) var<storage,read_write> depth_keys:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read_write> links:array<u32>;
@group(0) @binding(4) var<storage,read_write> counters:array<atomic<u32>>;
@group(0) @binding(5) var<storage,read_write> frame:array<u32>;
@group(0) @binding(6) var<uniform> p:Params;
@group(0) @binding(7) var<storage,read_write> winners:array<atomic<u32>>;
fn vertex(base:u32)->vec3f {return vec3f(bitcast<f32>(source[base]),bitcast<f32>(source[base+1u]),bitcast<f32>(source[base+2u]));}
fn finite(v:vec3f)->bool{return all(abs(v)<=vec3f(3.402823466e38));}
fn project(v:vec3f)->vec4f {
 let d=v-p.origin.xyz;let z=dot(d,p.forward.xyz);if(z<=0.000001){return vec4f(0.);}
 let aspect=f32(p.dims.x)/f32(p.dims.y);
 let xy=vec2f(dot(d,p.right.xyz)/(z*aspect*p.origin.w),dot(d,p.up.xyz)/(z*p.origin.w));
 return vec4f((xy.x+1.)*0.5*f32(p.dims.x)-0.5,(1.-xy.y)*0.5*f32(p.dims.y)-0.5,length(d),1.);
}
@compute @workgroup_size(8,8) fn clear(@builtin(global_invocation_id) id:vec3u) {
 if(id.y==0u && id.x<5u){atomicStore(&counters[id.x],0u);}
 if(all(id.xy<p.dims.xy)){let at=id.y*p.dims.x+id.x;atomicStore(&depth_keys[at],0x7f800000u);atomicStore(&winners[at],0xffffffffu);}
}
fn reserve(counter:u32,amount:u32,limit:u32,flag:u32)->u32 {
 // A rejected reservation may overshoot once per primitive, then that primitive
 // returns. With <=1M primitives, 16x16 tiles and a 128M work limit these sums
 // cannot wrap u32. Admission failure invalidates the whole output, not a suffix.
 let old=atomicAdd(&counters[counter],amount);
 if(old>limit || amount>limit-old){atomicOr(&counters[1],flag);return 0xffffffffu;}
 return old;
}
@compute @workgroup_size(64) fn project_bin(@builtin(global_invocation_id) id:vec3u) {
 let i=id.x;if(i>=p.dims.z){return;}atomicAdd(&counters[2],1u);
 let src=i*13u;let dst=i*16u;projected[dst+14u]=0u;
 let flags=source[src];let kind=flags&255u;
 if(kind==3u && p.bins.w!=0u && source[src+1u]>0x80000000u){return;}
 if((source[src+2u]>>24u)==255u){return;}
 var wa=vertex(src+4u);var wb=vertex(src+7u);let wc=vertex(src+10u);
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
 var radius=bitcast<f32>(source[src+3u]);
 if(kind==3u){radius=0.;}else{
  if((flags&512u)==0u){
   let center=select(wa,(wa+wb)*0.5,kind==2u);let cp=project(center);var rr=0.;
   for(var k=0u;k<3u;k++){let offset=radius*p.radius_axes[k].xyz;let q=project(center+offset);if(q.w!=0.){rr=max(rr,length(q.xy-cp.xy));}}
   radius=rr;
  }
  var floor_radius=select(1.5,1.,kind==2u);if((flags&256u)!=0u){floor_radius=6.;}radius=max(radius,floor_radius);
 }
 if(!finite(a.xyz)||!finite(b.xyz)||!finite(c.xyz)||!(radius>=0. && radius<=3.402823466e38)){atomicOr(&counters[1],8u);return;}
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
  let work=reserve(4u,p.dims.w*p.dims.w,p.limits.x,2u);if(work==0xffffffffu){return;}
  let slot=reserve(0u,1u,p.bins.z,1u);if(slot==0xffffffffu){return;}
  let tile=y*p.bins.x+x;links[slot*2u]=i;links[slot*2u+1u]=tile;
 }}
}
fn projected_vertex(base:u32)->vec3f{return vec3f(bitcast<f32>(projected[base]),bitcast<f32>(projected[base+1u]),bitcast<f32>(projected[base+2u]));}
fn cross2(a:vec3f,b:vec3f,pixel:vec2f)->f32{return (pixel.x-a.x)*(b.y-a.y)-(pixel.y-a.y)*(b.x-a.x);}
// Each bin entry owns one primitive/tile pair. Two parallel reductions avoid
// serial pointer walks and keep exact nearest-distance/declaration-order ties.
fn coverage(i:u32,pixel:vec2f)->f32{
 let miss=bitcast<f32>(0x7f800000u);let x=u32(pixel.x);let y=u32(pixel.y);let dst=i*16u;
 if(x<projected[dst+10u]||y<projected[dst+11u]||x>=projected[dst+12u]||y>=projected[dst+13u]){return miss;}
 let src=i*13u;let flags=source[src];let kind=flags&255u;let radius=bitcast<f32>(projected[dst+9u]);
 let a=projected_vertex(dst);let b=projected_vertex(dst+3u);let c=projected_vertex(dst+6u);var hit=a.z;
 if(kind==1u){if(distance(pixel,a.xy)>radius){return miss;}}
 else if(kind==2u){let along=b.xy-a.xy;let squared=dot(along,along);var t=0.;if(squared>0.){t=clamp(dot(pixel-a.xy,along)/squared,0.,1.);}if(distance(pixel,a.xy+t*along)>radius){return miss;}hit=a.z+t*(b.z-a.z);}
 else{let ab=cross2(a,b,pixel);let bc=cross2(b,c,pixel);let ca=cross2(c,a,pixel);let den=cross2(a,b,c.xy);
  if(!((ab>=0.&&bc>=0.&&ca>=0.)||(ab<=0.&&bc<=0.&&ca<=0.))||abs(den)<=0.000001){return miss;}
  hit=a.z+cross2(a,c,pixel)/(-den)*(b.z-a.z)+ab/den*(c.z-a.z);
 }
 if((flags&0x80000000u)!=0u){hit=0.;}
 let at=y*p.dims.x+x;let surface=bitcast<f32>(frame[p.dims.x*p.dims.y+at]);
 if(!(hit>=0.&&hit<miss)){atomicOr(&counters[1],8u);return miss;}
 if(hit>surface){return miss;}return hit;
}
fn raster_tile(group:vec3u,local:vec3u,choose_id:bool){
 let link=group.y*256u+group.x;
 if(link>=atomicLoad(&counters[0])||atomicLoad(&counters[1])!=0u){return;}
 let i=links[link*2u];let tile=links[link*2u+1u];let origin=vec2u(tile%p.bins.x,tile/p.bins.x)*p.dims.w;
 for(var dy=0u;dy<2u;dy++){for(var dx=0u;dx<2u;dx++){
  let pixel=origin+local.xy+vec2u(dx,dy)*8u;if(any(pixel>=p.dims.xy)){continue;}
  let hit=coverage(i,vec2f(pixel));if(hit==bitcast<f32>(0x7f800000u)){continue;}
  let at=pixel.y*p.dims.x+pixel.x;let key=bitcast<u32>(hit);
  if(choose_id){if(key==atomicLoad(&depth_keys[at])){atomicMin(&winners[at],i);}}
  else{atomicMin(&depth_keys[at],key);}
 }}
}
@compute @workgroup_size(8,8) fn nearest(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){raster_tile(group,local,false);}
@compute @workgroup_size(8,8) fn choose_nearest_id(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) local:vec3u){raster_tile(group,local,true);}
@compute @workgroup_size(8,8) fn resolve(@builtin(global_invocation_id) id:vec3u){
 let x=id.x;let y=id.y;if(x>=p.dims.x||y>=p.dims.y||atomicLoad(&counters[1])!=0u){return;}
 let at=y*p.dims.x+x;let best=atomicLoad(&winners[at]);if(best==0xffffffffu){return;}
 let color=source[best*13u+2u];let alpha=1.-f32(color>>24u)/255.;let dst=frame[at];let dst_alpha=f32(dst>>24u)/255.;let out_alpha=alpha+dst_alpha*(1.-alpha);
 let rgb=vec3f(f32((color>>16u)&255u),f32((color>>8u)&255u),f32(color&255u));let bg=vec3f(f32(dst&255u),f32((dst>>8u)&255u),f32((dst>>16u)&255u));
 let out_rgb=vec3u(round(clamp((rgb*alpha+bg*dst_alpha*(1.-alpha))/out_alpha,vec3f(0.),vec3f(255.))));
 frame[at]=out_rgb.x|(out_rgb.y<<8u)|(out_rgb.z<<16u)|(u32(round(out_alpha*255.))<<24u);
}
