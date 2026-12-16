const $ = id => document.getElementById(id);
const presets = [[2,.22,0],[2,.15,0],[2.6,0,.1],[0,1,0]];
const meshPage=document.documentElement.dataset.mesh==='1';
if(meshPage)presets.unshift([2.5,0,0]);
if(meshPage)$('presets').prepend(Object.assign(document.createElement('button'),{textContent:'训练正碰'}));
const colors = ['#e7ebff','#ffba7d','#2dd4bf'];
const panels = ['参考 · 月面','校准前','当前估计'].map((name,i)=>{
  const panel = document.createElement('article');
  panel.style.setProperty('--accent',colors[i]);
  panel.innerHTML='<div>'+name+'<span></span></div><canvas></canvas><small></small><small></small>';
  $('cards').append(panel);
  return panel;
});
const sliders = [['初速度',0,3.5,.1,'m/s'],['球底高度',0,1.5,.01,'m'],['横向偏移',-.2,.2,.01,'m']].map(([name,min,max,step,unit],i)=>{
  const label = document.createElement('label');
  label.innerHTML=name+'<output></output><input type="range">';
  const input = label.lastChild;
  Object.assign(input,{min,max,step,value:presets[0][i]});
  input.oninput=()=>label.querySelector('output').value=(+input.value).toFixed(2)+' '+unit;
  input.onchange=()=>load();
  input.oninput();
  $('sliders').append(label);
  return input;
});
let currentAction, data, playing=false, time=0, last=0, sequence=0, view;
const stage=()=>+$('stage').value;
const end=()=>data.runs[0].q.length-1;
function play(on){
  playing=on;
  $('play').textContent=on?'暂停':'播放';
  last=performance.now();
}
function update(){
  const s=stage();
  $('add').textContent=s===4?'移除落球观测':s===3?'加入滑动与施力':s===1?'加入滑动与施力':'加入落球观测';
  $('note').textContent=['','默认使用地球重力。试着加入两段水平运动观测。','锁定地球重力时，较低的摩擦也能解释滑动。切换「落球」查看竖直方向的差异。','自由落体给出了重力，箱子质量和摩擦仍保持默认值。','三段演示共享一个重力。球和箱子的碰撞没有参与校准。'][s];
  if(data.mesh){
    $('add').textContent=s===4?'加入正碰视频':s===5?'联合拟合结果':'查看碰撞前估计';
    if(s>=4)$('note').textContent=({4:'只看过落球、滑动与施力。球箱阻尼仍为 110，可录制正碰来更新。',5:'正碰视频已经参与校准。试试偏碰或改变高度。',6:'四段视频联合微调，使用训练损失最低的迭代。',7:'最近一次学习的参数会保留到下次更新。换个新动作检验预测。'})[s];
  }
  [0,1,s].forEach((index,i)=>{
    const [m,mu,g]=data.params[index],run=data.runs[index], labels=panels[i].querySelectorAll('small');
    labels[0].textContent='g '+g.toFixed(2)+' m/s²　·　箱 '+m.toFixed(3)+' kg';
    labels[1].textContent='μ '+mu.toFixed(4)+'　·　最大穿透 '+run.mm.toFixed(1)+' mm'+(data.mesh?'　b '+data.params[index][3].toFixed(2):'');
    panels[i].querySelector('span').textContent=run.hit===null?'未相撞':(run.hit/data.hz).toFixed(3)+' s 相撞';
  });
  $('metrics').innerHTML=['ball','box'].map((key,i)=>'<tr><td>'+['球','箱子'][i]+'</td>'+[1,s].map(k=>'<td>'+data.runs[k][key].toFixed(2)+' cm</td>').join('')+'</tr>').join('');
  draw();
}
async function load(step=-1,force=0){
  const token=++sequence;
  play(false);
  document.querySelector('fieldset').disabled=true;
  const [v,h,y]=sliders.map(x=>+x.value);
  try{
    const res=await fetch('/simulate?'+new URLSearchParams({v,h,y,step,force}));
    if(!res.ok) throw Error(res.status);
    const next=await res.json();
    if(token!==sequence)return;
    const first=!data;
    currentAction={v,h,y,step,force};
    data=next;
    if(data.mesh && first)setupMesh();
    if(data.mesh && data.params.length===8 && !$('stage').querySelector('[value="7"]')){
      $('stage').add(new Option('我的视频 · 最新估计','7'));
      $('clip').add(new Option('我的视频 · 三路对照','observed'));
    }
    let lo=-1.42,hi=1.42,top=1.25,bottom=-.45;
    for(const run of data.runs)for(const q of run.q)for(const i of [0,7]){
      const x=q[i]+.32*q[i+1],z=.9*q[i+2]+.42*q[i+1];
      lo=Math.min(lo,x-.32);hi=Math.max(hi,x+.32);
      top=Math.max(top,z+.25);bottom=Math.min(bottom,z-.25);
    }
    view={lo,hi,top,bottom};
    time=Math.max(step,0);
    $('frame').max=end();
    $('status').textContent=step<0?'播放中或暂停时可施力一次，持续 0.1 s。':(step/data.hz).toFixed(2)+' s 施力 '+force+' N，新操作会替换本次推力。';
    update();play(true);
  }catch(e){$('status').textContent='仿真失败，请重新发射。'+e}
  finally{if(token===sequence) document.querySelector('fieldset').disabled=false}
}
function scene(canvas,run,n,accent){
  const W=canvas.clientWidth,H=canvas.clientHeight,r=devicePixelRatio;
  if(canvas.width!==Math.round(W*r)||canvas.height!==Math.round(H*r)){
    canvas.width=Math.round(W*r);canvas.height=Math.round(H*r);
  }
  const c=canvas.getContext('2d');
  c.setTransform(r,0,0,r,0,0);c.clearRect(0,0,W,H);
  const {lo,hi,top,bottom}=view,k=Math.min(W/(hi-lo),H/(top-bottom));
  const xy=(x,y,z)=>[W/2+(x+.32*y-(hi+lo)/2)*k,H/2-(.9*z+.42*y-(top+bottom)/2)*k];
  function line(a,b,color){
    c.strokeStyle=color;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
  }
  for(let i=-16;i<=16;i++){
    line(xy(i/2,-3,0),xy(i/2,1.2,0),'#1c344b');
    if(i<=2)line(xy(-8,i/2,0),xy(8,i/2,0),i===0?'#42607c':'#1c344b');
  }
  const q=run.q[n],[x,y,z,w,a,b,d,bx,by,bz]=q;
  for(let t=0;t<n;t+=3){
    line(xy(...run.q[t].slice(7)),xy(...run.q[Math.min(n,t+3)].slice(7)),accent+'99');
  }
  const v=Array.from({length:8},(_,j)=>{
    const X=j&1?.2:-.2,Y=j&2?.15:-.15,Z=j&4?.05:-.05;
    const u=2*(b*Z-d*Y),s=2*(d*X-a*Z),t=2*(a*Y-b*X);
    return xy(x+X+w*u+b*t-d*s,y+Y+w*s+d*u-a*t,z+Z+w*t+a*s-b*u);
  });
  const box=()=>{
    for(const [face,fill] of [[[0,2,3,1],'#4465a4'],[[4,5,7,6],'#91bdff'],[[0,1,5,4],'#537dd4'],[[2,6,7,3],'#4763ad'],[[0,4,6,2],'#35568f'],[[1,3,7,5],'#6b93da']]){
      const [A,B,C]=face.map(i=>v[i]);
      if((B[0]-A[0])*(C[1]-A[1])-(B[1]-A[1])*(C[0]-A[0])>=0)continue;
      c.beginPath();face.forEach(i=>c.lineTo(...v[i]));c.closePath();c.fillStyle=fill;c.fill();
      c.strokeStyle='#b8d5ff';c.stroke();
    }
  };
  const ball=()=>{
    const [X,Y]=xy(bx,by,bz),R=.08*k;
    c.beginPath();c.ellipse(...xy(bx,by,0),R,R*.4,0,0,7);c.fillStyle='#0007';c.fill();
    const g=c.createRadialGradient(X-.35*R,Y-.4*R,0,X,Y,R);
    g.addColorStop(0,'#fff5b0');g.addColorStop(.55,'#ffb344');g.addColorStop(1,'#c45b1a');
    c.fillStyle=g;c.beginPath();c.arc(X,Y,R,0,7);c.fill();
  };
  if(by>y+.05){ball();box()}else{box();ball()}
  c.fillStyle='#92abc4';c.font='11px monospace';c.fillText('0.5 m',14,20);line([14,27],[14+k*.5,27],'#92abc4');
}
function draw(){
  if(!data)return;
  const n=Math.floor(time);
  $('frame').value=n;$('clock').value=(n/data.hz).toFixed(2)+' s';
  panels.forEach((p,i)=>scene(p.querySelector('canvas'),data.runs[[0,1,stage()][i]],n,colors[i]));
}
function tick(now){
  if(playing){
    time=Math.min(end(),time+Math.max(0,now-last)*data.hz/1000);last=now;
    if(time>=end()) play(false);
    draw();
  }
  requestAnimationFrame(tick);
}
$('frame').oninput=e=>{play(false);time=+e.target.value;draw()};
$('play').onclick=()=>{if(time>=end())time=0;play(!playing)};
$('reset').onclick=()=>{play(false);time=0;draw()};
$('launch').onclick=()=>load();
$('left').onclick=()=>load(time>=end()?0:Math.floor(time),-10);
$('right').onclick=()=>load(time>=end()?0:Math.floor(time),10);
$('stage').onchange=()=>{update();time=0;play(true)};
$('add').onclick=()=>{$('stage').value=data.mesh?(stage()===4?5:stage()===5?6:4):((stage()===4||stage()===1)?2:4);$('stage').onchange()};
[...$('presets').children].forEach((button,i)=>button.onclick=()=>{
  presets[i].forEach((x,j)=>{sliders[j].value=x;sliders[j].oninput()});load();
});
window.addEventListener('resize',draw);
requestAnimationFrame(tick);
load();

let sheets=[], clipToken=0, filmTimer;
function drawFrame(){
  const n=+$('scrub').value;
  $('number').value=(n+1)+' / 46';
  for(const [canvas,img] of sheets){
    canvas.getContext('2d').drawImage(img,n%6*384,Math.floor(n/6)*192,384,192,0,0,384,192);
  }
}
function stopFilm(){
  clearInterval(filmTimer);filmTimer=null;
  $('watch').textContent='播放视频';
}
async function clipChanged(){
  stopFilm();
  const key=$('clip').value, token=++clipToken;
  $('download').href='/clip/'+key+'.mp4';
  $('strips').replaceChildren();sheets=[];
  const files=key==='observed'?['observed','before','after']:[key];
  for(const file of files){
    const figure=document.createElement('figure'),canvas=document.createElement('canvas'),cap=document.createElement('figcaption');
    canvas.width=384;canvas.height=192;
    cap.textContent=({observed:'参考视频',before:'学习前',after:'学习后'})[file]||'解码帧 · 384 × 192 · 30 fps';
    figure.append(canvas,cap);$('strips').append(figure);
    const img=new Image();
    img.onload=()=>{if(token===clipToken){sheets.push([canvas,img]);drawFrame()}};
    img.onerror=()=>cap.textContent='视频加载失败';
    img.src='/clip/'+file+'.png';
  }
}
function setupMesh(){
  $('learnbar').hidden=$('film').hidden=false;
  $('stage').add(new Option('加入正碰 · 分阶段校准','5'));
  $('stage').add(new Option('四段视频 · 联合微调','6'));
  $('stage').value=4;
  document.querySelector('h1').textContent='月面碰撞 · 从视频学习';
  document.querySelector('main>p').textContent='先录制一次正碰，更新球箱接触阻尼 b。再切换到偏碰，检查同一组物性能否预测新动作。';
  document.querySelector('footer').textContent='上方为 MuJoCo 240 Hz 交互预览。下方为 MJX + nvdiffrast 实际视频。新学习会使用 Sentry GPU，保留最新一次结果。';
  $('clip').onchange=clipChanged;
  $('scrub').oninput=()=>{stopFilm();drawFrame()};
  $('watch').onclick=()=>{
    if(filmTimer)return stopFilm();
    $('watch').textContent='暂停视频';
    if(+$('scrub').value===45)$('scrub').value=0;
    filmTimer=setInterval(()=>{
      $('scrub').value=+$('scrub').value+1;drawFrame();
      if(+$('scrub').value>=45)stopFilm();
    },1000/30);
  };
  clipChanged();
}
$('learn').onclick=async()=>{
  play(false);stopFilm();
  document.querySelector('fieldset').disabled=true;
  $('progress').textContent='录制、解码和反传中，首次需编译 MJX…';
  try{
    const query=new URLSearchParams({...currentAction,stage:stage(),mode:$('mode').value});
    const response=await fetch('/learn?'+query,{method:'POST',headers:{'X-Experiment':'mesh'}});
    if(!response.ok)throw Error(response.status);
    const {fit,prior}=await response.json();
    await load(currentAction.step,currentAction.force);
    $('stage').value=7;$('stage').onchange();
    $('clip').value='observed';clipChanged();
    const unchanged=fit.best>=fit.loss;
    $('progress').textContent=unchanged?'损失未降低，保留原参数。':'已更新 · '+fit.loss.toPrecision(4)+' → '+fit.best.toPrecision(4);
    const fmt=p=>p.map(x=>x.toFixed(4)).join(' / ');
    $('fitinfo').textContent='质量 / 摩擦 / 重力 / 阻尼　'+fmt(prior)+' → '+fmt(fit.params)+'　·　'+fit.calls+' 次评估　'+(fit.status.startsWith('ABNORMAL')?'线搜索异常，已选全片损失最低步':fit.status);
  }catch(e){$('progress').textContent='学习失败，请检查 GPU 和服务日志。'+e}
  finally{document.querySelector('fieldset').disabled=false}
};
