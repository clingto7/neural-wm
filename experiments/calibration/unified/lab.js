'use strict';
const $=id=>document.getElementById(id), canvas=document.querySelector('canvas'), ctx=canvas.getContext('2d');
const W=960,H=564, entries=['初始观测','移走蓝球','移走杯子','移走木块'];
const actions={slow:'低抛',throw:'高抛',roll:'滑滚',pair:'双球碰撞',drop:'四点落球'};
let cfg,points,stage=3,view=0,action='slow',state,frame,bg,depth,axes,eye,scale;
let clock=0,running=false,selected=0,busy=false,epoch=0,rebuild=0,drag=null,queue=[],speed=1;
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function project(p){
 const rel=p.map((v,i)=>v-eye[i]);
 return [W/2+scale*dot(rel,axes[0]),H/2-scale*dot(rel,axes[1]),-dot(rel,axes[2])];
}
function unproject(x,y,z){
 const p=eye.map((v,i)=>v+((x-W/2)*axes[0][i]-(y-H/2)*axes[1][i])/scale);
 return p.map((v,i)=>v+(z-p[2])*axes[2][i]/axes[2][2]);
}
function buildDepth(){
 depth=new Float32Array(W*H).fill(100);
 for(const box of [...cfg.maps[stage].boxes,...cfg.maps[stage].props]){
  const center=project(box.slice(0,3)), half=box.slice(3);
  const [dx,dy]=axes.slice(0,2).map(row=>scale*dot(row.map(Math.abs),half));
  const lo=half.map((v,i)=>box[i]-v),hi=half.map((v,i)=>box[i]+v);
  for(let y=Math.max(0,Math.floor(center[1]-dy));y<Math.min(H,center[1]+dy);y++){
   for(let x=Math.max(0,Math.floor(center[0]-dx));x<Math.min(W,center[0]+dx);x++){
    let near=0,far=100;
    for(let i=0;i<3;i++){
     const p=eye[i]+((x+.5-W/2)*axes[0][i]-(y+.5-H/2)*axes[1][i])/scale;
     const c=axes[2][i];
     if(Math.abs(c)<1e-8){if(p<lo[i]||p>hi[i])far=-1;continue}
     const a=(p-lo[i])/c,b=(p-hi[i])/c;
     near=Math.max(near,Math.min(a,b));far=Math.min(far,Math.max(a,b));
    }
    if(far>=near)depth[y*W+x]=Math.min(depth[y*W+x],near);
   }
  }
 }
}
async function background(){
 const version=++rebuild;
 const img=new Image();img.src='/room'+stage+'-'+view+'.png';
 await img.decode();if(version!==rebuild)return;
 const info=cfg.views[view];axes=info.axes;eye=info.eye;scale=W/info.span;
 bg=img;buildDepth();draw();
}
function radius(){return action==='drop'?.025:action==='pair'?.03:.0865}
function rotation(q){
 const [w,x,y,z]=q;
 return [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
 [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
 [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]];
}
// Orthographic normalized surface kernels. Reject the back hemisphere and static occluders.
function splat(body){
 const [cx,cy,cz]=body.screen, R=scale*radius(), r=radius();
 const x0=Math.max(0,Math.floor(cx-R-1)),y0=Math.max(0,Math.floor(cy-R-1));
 const w=Math.min(W-x0,Math.ceil(R*2+3)),h=Math.min(H-y0,Math.ceil(R*2+3));
 if(w<1||h<1||cz<0||body.pos[2]<-.1)return;
 const patch=ctx.getImageData(x0,y0,w,h), data=patch.data;
 const sum=new Float32Array(w*h*4);
 const rot=rotation(body.q),sigma=Math.max(.78,.037*R),cut=Math.ceil(2.6*sigma);
 const sim=action==='pair'||action==='drop', fitted=$('appearance').checked;
 const tint=[[55,126,209],[239,140,51],[109,87,180],[23,159,137]][body.index];
 for(let j=0;j<points.length;j+=9){
  const n=points.subarray(j,j+3),d=[dot(n,rot[0]),dot(n,rot[1]),dot(n,rot[2])];
  if(dot(d,axes[2])<0)continue;
  const px=cx-x0+R*dot(d,axes[0])-.5,py=cy-y0-R*dot(d,axes[1])-.5;
  const shade=.80+.22*d[2]-.1*d[0]-.08*d[1],idx=j+(fitted?6:3);
  const a=sim?tint[0]:points[idx],b=sim?tint[1]:points[idx+1],c=sim?tint[2]:points[idx+2];
  for(let y=Math.max(0,Math.ceil(py-cut));y<=Math.min(h-1,py+cut);y++)
   for(let x=Math.max(0,Math.ceil(px-cut));x<=Math.min(w-1,px+cut);x++){
    const f=Math.exp(-((x-px)**2+(y-py)**2)/(2*sigma*sigma)),k=(y*w+x)*4;
    sum[k]+=f*a*shade;sum[k+1]+=f*b*shade;sum[k+2]+=f*c*shade;sum[k+3]+=f;
   }
 }
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const t=Math.hypot(x0+x+.5-cx,y0+y+.5-cy),k=(y*w+x)*4;
  if(t>R+.5||!sum[k+3]||depth[(y+y0)*W+x+x0]<cz-r*Math.sqrt(Math.max(0,1-(t/R)**2)))continue;
  const alpha=Math.min(1,R+.5-t);
  for(let j=0;j<3;j++)data[k+j]=data[k+j]*(1-alpha)+sum[k+j]/sum[k+3]*alpha;
 }
 ctx.putImageData(patch,x0,y0);
}
function bodies(){
 const list=[];
 for(let i=0;i<state.q.length;i+=7){
  const pos=state.q.slice(i,i+3);
  list.push({pos,q:state.q.slice(i+3,i+7),screen:project(pos),index:i/7});
 }
 return list;
}
function draw(){
 if(!state||!bg)return;
 ctx.drawImage(bg,0,0);
 const group=bodies().sort((a,b)=>b.screen[2]-a.screen[2]);
 const height=cfg.maps[stage].height;
 for(const body of group){
  const [x,y,z]=body.pos,[px,py,t]=project([x,y,height]);
  if(z<height||Math.abs(depth[Math.floor(py)*W+Math.floor(px)]-t)>.01||px<0||px>=W||py<0||py>=H)continue;
  const gap=Math.max(0,z-height-radius());
  ctx.save();ctx.translate(px,py);ctx.scale(1,axes[2][2]);
  const R=scale*radius()*(1.3+gap),g=ctx.createRadialGradient(0,0,0,0,0,R);
  g.addColorStop(0,'rgba(39,23,12,'+(.43/(1+gap*15))+')');g.addColorStop(1,'rgba(39,23,12,0)');
  ctx.fillStyle=g;ctx.fillRect(-R,-R,2*R,2*R);ctx.restore();
 }
 group.forEach(splat);
 if(group.length>1){
  const b=group.find(b=>b.index===selected);
  if(b.pos[2]>.5){
   ctx.strokeStyle='#10695f';ctx.lineWidth=2;ctx.beginPath();
   ctx.arc(b.screen[0],b.screen[1],radius()*scale+5,0,Math.PI*2);ctx.stroke();
  }
 }
 const z=state.q[7*selected+2];
 $('height').textContent=z<0?'已落下':(z*100).toFixed(1)+' cm';
 $('velocity').textContent=z<0?'—':Math.hypot(...state.v.slice(6*selected,6*selected+3)).toFixed(2)+' m/s';
 $('clock').textContent=(clock/960).toFixed(2)+' s';
}
function play(flag){
 running=flag;$('run').textContent=flag?'Ⅱ　暂停':'▶　开始';$('status').textContent=flag?'●　模拟中':'●　已暂停';
}
function reset(){
 ++epoch;state=null;queue=[];clock=0;selected=0;drag=null;play(false);
 $('hud').textContent='';
 const probe=['drop','pair'].includes(action);
 $('appearance').disabled=$('physics').disabled=probe;
 $('note').textContent=probe?'探球使用固定物性和配色，用于单独检验桌面几何。点击球可选中。':'外观可独立切换。改变物性或观测会重置动作。';
 const contact=cfg.contacts[+$('physics').checked];
 $('b').textContent=probe?'固定':contact[0].toFixed(2);
 $('mu').textContent=probe?'固定':contact[1].toFixed(4);
 $('badge').textContent=entries[stage]+'　/　'+actions[action];
}
async function tick(){
 requestAnimationFrame(tick);
 if(busy||(!running&&state&&!queue.length))return;
 const version=epoch, start=performance.now(), op=queue.shift()||{};
 const ticks=running&&state?Math.min(64,Math.max(1,Math.round((start-frame)*.96*speed))):0;
 frame=start;busy=true;
 try{
  const res=await fetch('/step',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({stage,fit:+$('physics').checked,action,state,ticks,...op})});
  if(!res.ok)throw Error('simulation');
  const next=await res.json();if(version!==epoch)return;
  state=next;
  if(next.hit!==null&&!$('hud').textContent)$('hud').textContent='双球接触　'+Math.round((clock+next.hit)*1000/960)+' ms';
  clock+=ticks;draw();
  if(clock>=9600||state.q.filter((_,i)=>i%7===2).every(z=>z<-.1))play(false);
 }catch(e){play(false);$('status').textContent='模拟中断 · 请重置';console.error(e)}
 finally{busy=false}
}
function buttons(id,names,current,fn){
 const box=$(id);names.forEach((name,i)=>{
  const b=document.createElement('button');b.innerHTML=name;b.classList.toggle('on',i===current);
  b.onclick=()=>{for(const other of box.children)other.classList.toggle('on',other===b);fn(i)};
  box.append(b);
 });
}
function changeStage(i){
 stage=i;$('step').textContent=(i+1)+' / 4';
 $('detail').textContent=['遮挡区域尚无支撑。试试四点落球，再逐次加入观测。','蓝球下方已补全。试试双球碰撞。','杯底区域也能承重。左侧仍未确认。','木块下方确实有洞。四点落球时，只有左侧探球会掉下去。'][i];
 reset();background();
}
function mouse(e){
 const rect=canvas.getBoundingClientRect();
 return [(e.clientX-rect.left)*W/rect.width,(e.clientY-rect.top)*H/rect.height];
}
canvas.onpointerdown=e=>{
 if(!state||!axes)return;
 const [x,y]=mouse(e),dist=b=>Math.hypot(x-b.screen[0],y-b.screen[1]);
 const b=bodies().filter(b=>b.pos[2]>.4).sort((a,b)=>dist(a)-dist(b))[0];
 if(!b||dist(b)>radius()*scale+12)return;
 selected=b.index;drag={pos:b.pos,start:[x,y],resume:running,moved:false};play(false);
 canvas.setPointerCapture(e.pointerId);draw();
};
canvas.onpointermove=e=>{
 if(!drag)return;
 const [x,y]=mouse(e),dx=x-drag.start[0],dy=y-drag.start[1];
 if(Math.hypot(dx,dy)<3&&!drag.moved)return;
 drag.moved=true;
 const limit=(v,m)=>Math.max(-m,Math.min(m,v));
 const pos=view===2?unproject(x,y,drag.pos[2]):drag.pos.map((v,i)=>v+dx/scale*axes[0][i]);
 if(view!==2)pos[2]-=dy/(scale*axes[1][2]);
 pos[2]=Math.min(1.38,Math.max(cfg.maps[stage].height+radius()+.001,pos[2]));
 for(const [a,b,z,h,k,c] of cfg.maps[stage].props)
  if(Math.abs(pos[0]-a)<h+radius()&&Math.abs(pos[1]-b)<k+radius())pos[2]=Math.max(pos[2],z+c+radius()+.001);
 queue=[{drag:[selected,limit(pos[0],.93),limit(pos[1],.54),pos[2]]}];
};
canvas.onpointerup=canvas.onpointercancel=()=>{if(drag){play(drag.resume||drag.moved);drag=null;frame=performance.now()}};
$('run').onclick=()=>{if(clock>=9600)reset();frame=performance.now();play(!running)};
$('kick').onclick=()=>{if(!state)return;queue.push({impulse:[selected,radius()>.05?.065:.024,0,0]});frame=performance.now();play(true)};
$('reset').onclick=reset;$('physics').onchange=reset;$('appearance').onchange=draw;
$('speed').onclick=()=>{speed=speed===1?.25:1;$('speed').textContent=speed+'×'};
onkeydown=e=>{if(e.code==='Space'){e.preventDefault();$('run').click()}if(e.code==='KeyR')reset()};
async function init(){
 cfg=await (await fetch('/config')).json();
 points=new Float32Array(await (await fetch('/ball.bin')).arrayBuffer());
 buttons('views',['正面','斜侧','俯视'],0,i=>{view=i;background()});
 buttons('actions',Object.values(actions),0,i=>{action=Object.keys(actions)[i];reset()});
 buttons('maps',entries.map((name,i)=>name+'<span>'+cfg.maps[i].samples.toLocaleString('en-US')+' 点</span>'),3,changeStage);
 changeStage(3);tick();
}
init();
