'use strict';
const $=id=>document.getElementById(id),canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d');
const entries=['初始观测','移走蓝球','移走杯子','移走木块'];
const actions={slow:'低抛',throw:'高抛',roll:'滑滚',pair:'双球碰撞',drop:'四点落球'};
let cfg,stage=3,view=0,action='slow',state=null,clock=0,selected=0,busy=false,epoch=0;
let dragging=null,cmd=null,speed=1,last=0,running=false,dirty=true;
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function project(pos){
 const {V,K,eye}=cfg.views[view],v=pos.map((t,i)=>t-eye[i]);
 return [0,1].map(i=>dot(V[i],v)*K[i][i]/dot(V[2],v)+K[i][2]);
}
function mouse(e){
 const r=canvas.getBoundingClientRect();
 return [(e.clientX-r.left)*800/r.width,(e.clientY-r.top)*450/r.height];
}
function play(flag){
 running=flag;last=performance.now();
 $('run').textContent=flag?'Ⅱ　暂停':'▶　开始';
 $('status').textContent='A800 · CUDA　'+(flag?'模拟中':'已暂停');
}
function reset(){
 ++epoch;state=null;clock=0;selected=0;cmd=dragging=null;play(false);dirty=true;
 $('hud').textContent='';
 const probe=['drop','pair'].includes(action);
 $('appearance').disabled=$('physics').disabled=probe;
 $('note').textContent=probe?'探球使用固定物性，检验支撑几何。点击球可选中。':'改变物性或观测会重置动作。外观可以独立切换。';
 const contact=cfg.contacts[+$('physics').checked];
 if(contact.length===5){
  const [,,g,k,m]=contact;
  $('note').textContent=probe?'探球为固定质量，重力 '+g.toFixed(3)+' m/s²。点击球可选中。':
   '重力 '+g.toFixed(3)+' m/s²　质量 '+(m*1000).toFixed(2)+' g　接触刚度 '+Math.round(k);
 }
 $('b').textContent=probe?'固定':contact[0].toFixed(2);
 $('mu').textContent=probe?'固定':contact[1].toFixed(4);
 $('badge').textContent=entries[stage]+'　/　'+actions[action];
}
async function tick(){
 requestAnimationFrame(tick);
 if(busy||(!running&&!dirty&&!cmd))return;
 const version=epoch,now=performance.now();
 const ticks=running&&state?Math.min(192,Math.max(1,Math.round((now-last)*.96*speed))):0;
 last=now;busy=true;dirty=false;
 try{
  const body=JSON.stringify({stage,view,background:$('background')?+$('background').checked:undefined,fit:+$('physics').checked,app:action==='pair'||action==='drop'?1:+$('appearance').checked,action,state,ticks,cmd});
  cmd=null;
  const res=await fetch('/step',{method:'POST',headers:{'Content-Type':'application/json'},body});
  if(!res.ok)throw Error('HTTP '+res.status);
  const next=await res.json(),img=new Image();
  img.src='data:image/jpeg;base64,'+next.jpg;await img.decode();
  if(version!==epoch)return;
  state=next.state;
  if(state.hit!==null&&!$('hud').textContent)$('hud').textContent='双球接触　'+Math.round((clock+state.hit)*1000/960)+' ms';
  ctx.drawImage(img,0,0);
  clock+=ticks;
  const z=state.q[7*selected+2];
  $('height').textContent=z<0?'已落下':(z*100).toFixed(1)+' cm';
  $('velocity').textContent=z<0?'已落下':Math.hypot(...state.v.slice(6*selected,6*selected+3)).toFixed(2)+' m/s';
  $('clock').textContent=(clock/960).toFixed(2)+' s';
  if(clock>=9600||state.q.filter((_,i)=>i%7===2).every(t=>t<-.1))play(false);
 }catch(e){play(false);$('status').textContent='连接中断 · 请重置';console.error(e)}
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
 $('detail').textContent=['遮挡区域尚无支撑。试试四点落球。','原球位已补全。试试双球碰撞。','原杯位也能承重。左侧仍未确认。','木块下方确实有洞。四点落球时，只有左侧探球会掉下去。'][i];
 reset();
}
canvas.onpointerdown=e=>{
 if(!state)return;
 const [x,y]=mouse(e);
 let best=action==='drop'||action==='pair'?26:48;
 for(let j=0;j<state.q.length;j+=7){
  const pos=state.q.slice(j,j+3),[u,v]=project(pos),d=Math.hypot(x-u,y-v);
  if(pos[2]>.4&&d<best){best=d;selected=j/7;dragging={pos,resume:running,moved:false};}
 }
 if(dragging){canvas.setPointerCapture(e.pointerId);play(false);dirty=true}
};
canvas.onpointermove=e=>{
 if(!dragging)return;
 const {V,K,eye}=cfg.views[view],[x,y]=mouse(e);
 const ray=eye.map((_,i)=>V[2][i]+(x-K[0][2])/K[0][0]*V[0][i]+(y-K[1][2])/K[1][1]*V[1][i]);
 const norm=view===2?[0,0,1]:[V[2][0],V[2][1],0];
 const t=dot(norm,dragging.pos.map((v,i)=>v-eye[i]))/dot(norm,ray);
 const p=ray.map((v,i)=>eye[i]+v*t);
 const r=action==='drop'?.025:action==='pair'?.03:.0865;
 p[0]=Math.max(-.93,Math.min(.93,p[0]));p[1]=Math.max(-.54,Math.min(.54,p[1]));
 p[2]=Math.min(1.34,Math.max(cfg.maps[stage].height+r+.001,p[2]));
 for(const [a,b,z,h,k,c] of cfg.maps[stage].props)
  if(Math.abs(p[0]-a)<h+r&&Math.abs(p[1]-b)<k+r)p[2]=Math.max(p[2],z+c+r+.001);
 cmd=['drag',selected,...p];dragging.moved=true;
};
canvas.onpointerup=canvas.onpointercancel=()=>{if(dragging){play(dragging.resume||dragging.moved);dragging=null}};
if($('background'))$('background').onchange=()=>dirty=true;
$('run').onclick=()=>{if(clock>=9600)reset();play(!running)};
$('kick').onclick=()=>{if(state){cmd=['kick',selected];play(true)}};
$('reset').onclick=reset;$('physics').onchange=reset;$('appearance').onchange=()=>dirty=true;
$('speed').onclick=()=>{speed=speed===1?.25:1;$('speed').textContent=speed+'×'};
onkeydown=e=>{if(e.code==='Space'){e.preventDefault();$('run').click()}if(e.code==='KeyR')reset()};
async function init(){
 cfg=await (await fetch('/config')).json();
 buttons('views',['正面','斜侧','俯视'],0,i=>{view=i;dirty=true});
 buttons('actions',Object.values(actions),0,i=>{action=Object.keys(actions)[i];reset()});
 buttons('maps',entries.map((name,i)=>name+'<span>'+cfg.maps[i].samples.toLocaleString('en-US')+' 点</span>'),3,changeStage);
 changeStage(3);tick();
}
init();
