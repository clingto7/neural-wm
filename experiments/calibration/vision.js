const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(element => [element.id, element]));
const controls = document.querySelector('fieldset');
const scenes = {ball: 'D', block: 'A'};
const initial = {scene: 'ball', action: 'D', history: ''};
const memories = {ball: '', block: ''};
let data, frame = 0, animation;

function draw() {
  const masks = [];
  const images = [];
  for (const name of ['oracle', 'prediction']) {
    const source = data[name].frames[frame];
    const base = data[name].base;
    const indices = atob(source.indices);
    const rgb = atob(source.rgb);
    const ctx = ui[name].getContext('2d');
    const image = ctx.createImageData(data.width, data.height);
    for (let pixel = 0; pixel < data.width * data.height; pixel++) {
      for (let channel = 0; channel < 3; channel++) {
        image.data[4 * pixel + channel] = base.charCodeAt(3 * pixel + channel);
      }
      image.data[4 * pixel + 3] = 255;
    }
    for (let offset = 0; offset < indices.length; offset += 4) {
      const pixel = indices.charCodeAt(offset) | (indices.charCodeAt(offset + 1) << 8) |
        (indices.charCodeAt(offset + 2) << 16) | (indices.charCodeAt(offset + 3) << 24);
      for (let channel = 0; channel < 3; channel++) {
        image.data[4 * pixel + channel] = rgb.charCodeAt(3 * offset / 4 + channel);
      }
    }
    ctx.putImageData(image, 0, 0);
    if (data.mode === 'mask') masks.push(atob(source.mask));
    else images.push(image.data);
  }
  const ctx = ui.difference.getContext('2d');
  const overlay = ctx.createImageData(data.width, data.height);
  const colors = [[11,18,32,255], [122,167,255,255], [45,212,191,255], [219,228,243,255]];
  for (let pixel = 0; pixel < data.width * data.height; pixel++) {
    if (images.length) {
      for (let channel = 0; channel < 3; channel++) {
        const index = pixel * 4 + channel;
        overlay.data[index] = 3 * Math.abs(images[0][index] - images[1][index]);
      }
      overlay.data[pixel * 4 + 3] = 255;
      continue;
    }
    const shift = 7 - pixel % 8;
    const observed = (masks[0].charCodeAt(pixel >> 3) >> shift) & 1;
    const estimated = (masks[1].charCodeAt(pixel >> 3) >> shift) & 1;
    overlay.data.set(colors[observed + 2 * estimated], pixel * 4);
  }
  ctx.putImageData(overlay, 0, 0);
  ui.score.value = images.length ? 'MAE ' + data.mae[frame].toFixed(5) : 'IoU ' + data.iou[frame].toFixed(3);
  const step = frame * data.hz / data.fps;
  ui.clock.value = (frame / data.fps).toFixed(2) + ' s';
  ui.time.value = frame;
  ui.overlap.textContent = '物理帧 ' + step + '　' +
    (data.samples.includes(step) && data.action in data.actions ? '校准采样点' : '回放');
}

function pause() {
  cancelAnimationFrame(animation);
  animation = null;
  ui.play.textContent = '▶ 播放';
}

function play() {
  if (animation) return pause();
  const last = data.oracle.frames.length - 1;
  if (frame === last) frame = 0;
  const start = performance.now() - frame * 1000 / data.fps;
  ui.play.textContent = 'Ⅱ 暂停';
  function tick(now) {
    frame = Math.min(last, Math.max(0, Math.round((now - start) * data.fps / 1000)));
    draw();
    if (frame < last) animation = requestAnimationFrame(tick);
    else pause();
  }
  animation = requestAnimationFrame(tick);
}

function showResults() {
  const {scene, history, action, actions, tests, parameters, errors, mode} = data;
  const isMask = mode === 'mask';
  ui.metric.textContent = isMask ? '掩码叠加' : '像素差';
  ui.method.textContent = isMask ? '掩码' : 'RGB';
  ui.legend.hidden = !isMask;
  ui.rgbLegend.hidden = isMask;
  const test = !(action in actions);
  const full = history.length >= (scene === 'ball' ? 1 : 6);
  for (const name of Object.keys(scenes)) ui[name].classList.toggle('active', name === scene);
  ui.learn.disabled = full || test;
  ui.clear.disabled = !history;
  ui.status.textContent = test ? '只评估，不学习。切换演示可以继续校准。' :
    full ? '已完成本轮校准。选择留出测试，检查新动作下的预测。' :
    scene === 'ball' ? '先播放反弹，再纳入 2 米演示。切换监督条件可比较同一次演示的结果。' :
    '依次纳入 A、B，比较自由滑动与恒力推动提供的信息。切换动作只试播。';
  const value = test ? tests[Number(action) - 1] : actions[action];
  ui.selection.textContent = scene === 'ball' ? value + ' m 释放' :
    value[0] + ' N · ' + value[1] + ' s · 初速 ' + value[2] + ' m/s';
  ui.actions.replaceChildren();
  const names = {D:'2 m 演示', A:'A 自由滑动', B:'B 恒力', C:'C 短推'};
  for (const label of [...Object.keys(actions), '1', '2', '3']) {
    const button = document.createElement('button');
    button.textContent = names[label] || '测试 ' + label;
    button.classList.toggle('active', label === action);
    button.onclick = () => load({scene, action:label, history});
    ui.actions.append(button);
  }
  ui.samples.textContent = '采样时间：' + data.samples.map(step => step / data.hz).join(' / ') + ' s';
  const estimate = scene === 'ball' ? 'e = ' + parameters[mode].toFixed(3) :
    'm = ' + parameters[mode][0].toFixed(3) + ' kg　μ = ' + parameters[mode][1].toFixed(3);
  ui.history.textContent = (history ? [...history].join(' → ') : '未校准') + '　│　' + estimate;
  ui.errors.replaceChildren();
  const keys = ['default', mode, 'state'];
  for (let index = 0; index <= errors.length; index++) {
    const row = ui.errors.insertRow();
    row.insertCell().textContent = index === errors.length ? '平均' : '测试 ' + (index + 1);
    for (const key of keys) {
      const error = errors[index]?.[key] ?? errors.reduce((sum, item) => sum + item[key], 0) / errors.length;
      row.insertCell().textContent = error > 0 && error < 0.001 ? '<0.001' : error.toFixed(3);
    }
  }
}

async function load(params) {
  pause();
  controls.disabled = true;
  ui.status.textContent = params.history ? '正在渲染候选轨迹与计算对照，首次校准需要数秒…' : '正在渲染双世界…';
  try {
    const response = await fetch('/vision-data?' + new URLSearchParams({...params, mode:ui.mode.value}));
    if (!response.ok) throw Error(response.status);
    data = await response.json();
    data.action = params.action;
    memories[params.scene] = params.history;
    for (const name of ['oracle', 'prediction', 'difference']) {
      ui[name].width = data.width;
      ui[name].height = data.height;
      if (name !== 'difference') data[name].base = atob(data[name].base);
    }
    showResults();
    ui.time.max = data.oracle.frames.length - 1;
    frame = 0;
    draw();
    controls.disabled = false;
    play();
  } catch (error) {
    ui.status.textContent = '加载失败，请检查本地服务并刷新。' + error.message;
  }
}

for (const [scene, action] of Object.entries(scenes)) {
  ui[scene].onclick = () => load({scene, action, history:memories[scene]});
}
ui.play.onclick = play;
ui.mode.onchange = () => load({scene:data.scene, action:data.action, history:data.history});
ui.time.oninput = () => { pause(); frame = Number(ui.time.value); draw(); };
ui.clear.onclick = () => load({scene:data.scene, action:scenes[data.scene], history:''});
ui.learn.onclick = () => load({scene:data.scene, action:data.action, history:data.history + data.action});
load(initial);
