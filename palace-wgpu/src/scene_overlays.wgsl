// Independent marker/mask fragments; image colour and depth never leave the GPU.
@group(0) @binding(0) var<storage,read_write> frame:array<u32>;
@group(0) @binding(1) var<storage,read> source:array<u32>;
@group(0) @binding(2) var<storage,read_write> mask_depth:array<u32>;
// Depths travel as f32 bits. NO_DEPTH_BITS (the f32::INFINITY pattern) means "nothing at this
// pixel" in the volume depth attachment, in fragment records and in the private mask depth.
// No float infinity is ever formed or compared: Tint rejects a constant-evaluated one and WGSL
// lets implementations assume none at runtime.
const NO_DEPTH_BITS:u32=0x7f800000u;
// a < b over depth bits, with NO_DEPTH_BITS ordered after every finite depth.
fn depth_less(a:u32,b:u32)->bool{if(a==NO_DEPTH_BITS){return false;}if(b==NO_DEPTH_BITS){return true;}return bitcast<f32>(a)<bitcast<f32>(b);}
fn unpack(color:u32)->vec4u{return vec4u(color&255u,(color>>8u)&255u,(color>>16u)&255u,color>>24u);}
fn pack(color:vec4u)->u32{return color.x|(color.y<<8u)|(color.z<<16u)|(color.w<<24u);}
fn over(dst:vec4u,src:vec4u)->vec4u{
 if(src.w==0u){return dst;}
 let inverse=255u-src.w;let alpha=src.w*255u+dst.w*inverse;
 let rgb=(src.xyz*src.w*255u+dst.xyz*dst.w*inverse+vec3u(alpha/2u))/alpha;
 return vec4u(rgb,(alpha+127u)/255u);
}
@compute @workgroup_size(8,8) fn clear(@builtin(global_invocation_id) id:vec3u){
 if(id.x<source[0]&&id.y<source[1]){let pixel=id.y*source[0]+id.x;mask_depth[pixel]=NO_DEPTH_BITS;if(source[2]==2u && (frame[pixel]>>24u)==0u){frame[pixel]=0u;}}
}
@compute @workgroup_size(64) fn apply(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) local:u32){
 let index=(group.y*256u+group.x)*64u+local;if(index>=source[3]){return;}
 let pixels=source[0]*source[1];let mode=source[2];
 if(mode==1u){
  let base=4u+index*4u;let pixel=source[base];let distance_bits=source[base+1u];
  // Nearest mask sample wins; an infinitely distant one never draws.
  if(!depth_less(distance_bits,mask_depth[pixel])){return;}mask_depth[pixel]=distance_bits;
  let color=unpack(source[base+2u]);let shade=bitcast<f32>(source[base+3u]);let rgb=vec3f(color.xyz)*shade;let alpha=f32(color.w)/255.;
  let dst=vec4f(unpack(frame[pixel]));let dst_alpha=dst.w/255.;var out_alpha=0.;var premultiplied=vec3f(0.);
  if(!depth_less(frame[pixels+pixel],distance_bits)){out_alpha=alpha+dst_alpha*(1.-alpha);premultiplied=rgb*alpha+dst.xyz*dst_alpha*(1.-alpha);}
  else{out_alpha=dst_alpha+alpha*(1.-dst_alpha);premultiplied=dst.xyz*dst_alpha+rgb*alpha*(1.-dst_alpha);}
  var out_rgb=vec3f(0.);if(out_alpha>0.00000011920928955078125){out_rgb=premultiplied/out_alpha;}
  frame[pixel]=pack(vec4u(vec3u(round(clamp(out_rgb,vec3f(0.),vec3f(255.)))),u32(round(out_alpha*255.))));
 }else{
  let base=4u+index*5u;let pixel=source[base];
  var fragments=array<vec2u,3>(vec2u(frame[pixels+pixel],frame[pixel]),vec2u(source[base+1u],source[base+2u]),vec2u(source[base+3u],source[base+4u]));
  // Stable far-to-near order; equal depth keeps volume, then masks, then objects.
  for(var i=1u;i<3u;i++){var j=i;loop{if(j==0u){break;}if(!depth_less(fragments[j-1u].x,fragments[j].x)){break;}let swap=fragments[j-1u];fragments[j-1u]=fragments[j];fragments[j]=swap;j--;}}
  var result=vec4u(0u);for(var i=0u;i<3u;i++){result=over(result,unpack(fragments[i].y));}frame[pixel]=pack(result);
 }
}
