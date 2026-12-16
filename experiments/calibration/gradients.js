const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(element => [element.id, element]));
const controls = document.querySelector('fieldset');
const options = [...document.querySelectorAll('select')];
const colors = getComputedStyle(document.documentElement);
const color = name => colors.getPropertyValue('--' + name);
let result, playing;

function plot(canvas, series, min, max, end, cursor) {
  const scale = window.devicePixelRatio || 1;
  const {width, height} = canvas.getBoundingClientRect();
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  ctx.font = '11px monospace';
  ctx.fillStyle = color('dim');
  const horizontal = portion => 42 + (width - 72) * portion;
  const vertical = value => 14 + (height - 42) * (max - value) / (max - min);
  for (let tick = 0; tick <= 4; tick++) {
    const value = min + tick * (max - min) / 4;
    ctx.fillText(value.toFixed(1), 4, vertical(value) + 4);
    ctx.fillText((tick * end / 4).toFixed(canvas === ui.loss ? 0 : 2), horizontal(tick / 4) - 8, height - 7);
    ctx.fillStyle = color('line');
    ctx.fillRect(42, vertical(value), width - 72, 1);
    ctx.fillStyle = color('dim');
  }
  for (const [values, ink, thickness] of series) {
    ctx.beginPath();
    ctx.strokeStyle = color(ink);
    ctx.lineWidth = thickness;
    values.forEach((value, index) => ctx.lineTo(horizontal(index / (values.length - 1)), vertical(value)));
    ctx.stroke();
  }
  if (cursor !== undefined) ctx.fillRect(horizontal(cursor / end), 6, 2, height - 29);
}

function params(values) {
  return values.length === 1 ? 'e ' + values[0].toFixed(6) :
    values[0].toFixed(4) + ' kg · μ ' + values[1].toFixed(5);
}

function iteration() {
  const step = Number(ui.iteration.value);
  const item = result.path[step];
  ui.step.textContent = 'Adam · ' + step + ' / ' + ui.iteration.max;
  ui.parameter.value = params(item.params);
  ui.gradient.textContent = 'Loss ' + item.loss.toExponential(4) + '　∇ ' +
    item.grad.map(value => value.toExponential(4)).join(' / ') + '　·　右图横轴为秒，左图为更新次数';
  const losses = result.path.map(entry => Math.log10(Math.max(entry.loss, 1e-20)));
  plot(ui.loss, [[losses, 'green', 2]], Math.floor(Math.min(...losses)) - 1,
    Math.ceil(Math.max(...losses)), result.path.length - 1, step);
  plot(ui.trace, [[result.actual,'blue',4],[item.positions,'green',2]], -0.05,
    Math.max(...result.actual, ...item.positions) * 1.1, (result.actual.length - 1) / 20);
}

function replay() {
  const frame = Number(ui.time.value);
  ui.clock.value = (frame / 20).toFixed(2) + ' s';
  [ui.ref,ui.start,ui.final].forEach((canvas, index) => {
    canvas.width = result.width;
    canvas.height = result.height;
    const ctx = canvas.getContext('2d');
    const rgb = atob(result.clips[index][frame]);
    const image = ctx.createImageData(result.width, result.height);
    for (let pixel = 0; pixel < rgb.length / 3; pixel++) {
      for (let channel = 0; channel < 3; channel++)
        image.data[4 * pixel + channel] = rgb.charCodeAt(3 * pixel + channel);
      image.data[4 * pixel + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
  });
}

function stop() {
  clearInterval(playing);
  playing = null;
  ui.play.textContent = '▶ 迭代';
  ui.replay.textContent = '▶ 回放';
}

function animate(button, input, draw, delay) {
  const paused = button.textContent.includes('暂停');
  stop();
  if (paused) return;
  if (Number(input.value) >= Number(input.max)) input.value = 0;
  button.textContent = 'Ⅱ 暂停';
  playing = setInterval(() => {
    input.value = Number(input.value) + 1;
    draw();
    if (Number(input.value) >= Number(input.max)) stop();
  }, delay);
}

async function load() {
  stop();
  controls.disabled = true;
  ui.status.textContent = '正在优化物性、核对梯度并计算留出轨迹…';
  try {
    const query = new URLSearchParams(options.map(element => [element.id, element.value]));
    const response = await fetch('/gradient-data?' + query);
    if (!response.ok) throw Error(response.status === 503 ? '启动服务时需加入 --with torch==2.7.0' : response.status);
    result = await response.json();
    ui.status.textContent = {
      state:'4A：只对轨迹求导，不经过渲染。',
      rgb:'4B：只向优化器提供软投影 RGB，像素误差反传至物性。',
      moment:'4B：只从图像亮度计算质心，再经软投影和动力学求导。'
    }[result.method] + ' 右图与回放使用留出动作，不参与选步。';
    ui.action.textContent = result.scene === 'ball' ? result.action + ' m 释放' :
      result.action[0] + ' N · ' + result.action[1] + ' s · ' + result.action[2] + ' m/s';
    ui.check.textContent = '初始点中心差分 ' + (result.check.passed ? '通过' : '未通过') +
      ' · 最大绝对差 ' + result.check.max_error.toExponential(2) +
      '。真值行表示把真实参数代入解析模型，非参考轨迹自比。';
    ui.results.replaceChildren();
    for (const [name, label, values] of [
      ['initial','初始',result.path[0].params], ['adam','最佳 ' + result.best.step,result.best.params],
      ['grid','网格 ' + result.grid.calls,result.grid.params], ['truth','真值',result.target]
    ]) {
      const row = ui.results.insertRow();
      const scores = result.scores[name];
      for (const value of [label,params(values),scores.per_action_cm[result.test].toFixed(5),scores.mean_cm.toFixed(5)])
        row.insertCell().textContent = value;
    }
    ui.iteration.max = result.path.length - 1;
    ui.iteration.value = result.best.step;
    ui.time.max = result.actual.length - 1;
    ui.time.value = result.scene === 'ball' ? 14 : 16;
    controls.disabled = false;
    iteration();
    replay();
  } catch (error) {
    ui.status.textContent = '加载失败：' + error.message;
  }
}

for (const option of options) option.onchange = load;
ui.iteration.oninput = () => {stop(); iteration();};
ui.time.oninput = () => {stop(); replay();};
ui.best.onclick = () => {stop(); ui.iteration.value = result.best.step; iteration();};
ui.play.onclick = () => {
  if (!playing && Number(ui.iteration.value) === result.best.step) ui.iteration.value = 0;
  animate(ui.play, ui.iteration, iteration, 30);
};
ui.replay.onclick = () => animate(ui.replay, ui.time, replay, 50);
window.addEventListener('resize', () => {if (result) iteration();});
load();
