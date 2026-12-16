const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(element => [element.id, element]));
const controls = document.querySelector('fieldset');
const theme = getComputedStyle(document.documentElement);
const color = name => theme.getPropertyValue('--' + name);
let trial, animation, frame = 0, fitted = false;

function surface(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  ctx.font = '12px monospace';
  return {ctx, width, height};
}

function line(ctx, stroke, left, top, right, bottom) {
  ctx.strokeStyle = color(stroke);
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(right, bottom);
  ctx.stroke();
}

function scene() {
  const {ctx, width, height} = surface(ui.scene);
  const floor = height - 32;
  const unit = (floor - 16) / 3.8;
  const radius = unit * trial.radius;
  line(ctx, 'line', width / 2, 0, width / 2, height);
  for (const [index, trace, ink] of [[0, trial.oracle, 'blue'], [1, trial.predicted, 'green']]) {
    const start = index * width / 2;
    const center = start + width / 4;
    for (let mark = 0; mark <= 3.5; mark += 0.25) {
      const row = floor - mark * unit;
      line(ctx, mark === 0 ? 'dim' : 'line', start + 38, row, start + width / 2 - 12, row);
      ctx.fillStyle = color('dim');
      if (Number.isInteger(mark)) ctx.fillText(mark + ' m', start + 8, row + 4);
    }
    const position = sample => floor - trace[sample] * unit - radius;
    ctx.setLineDash([3, 5]);
    line(ctx, ink, center, position(0), center, floor);
    ctx.setLineDash([]);
    for (let offset = 36; offset >= 0; offset -= 6) {
      if (frame < offset) continue;
      ctx.globalAlpha = offset ? (42 - offset) / 90 : 1;
      ctx.beginPath();
      ctx.arc(center, position(frame - offset), offset ? radius * 0.55 : radius, 0, 2 * Math.PI);
      ctx.fillStyle = color(ink);
      ctx.fill();
    }
    ctx.textAlign = 'center';
    ctx.fillText(trace[frame].toFixed(3) + ' m', center, floor + 21);
    ctx.textAlign = 'left';
  }
}

function chart() {
  const {ctx, width, height} = surface(ui.chart);
  const left = 32, bottom = height - 24;
  const horizontal = sample => left + sample / (trial.oracle.length - 1) * (width - left - 18);
  const vertical = value => bottom - value * (bottom - 14) / trial.height;
  ctx.fillStyle = color('dim');
  for (const level of [0, trial.height / 2, trial.height]) {
    line(ctx, 'line', left, vertical(level), width - 18, vertical(level));
    ctx.fillText(level.toFixed(1), 0, vertical(level) + 4);
  }
  for (let second = 0; second <= 3; second++)
    ctx.fillText(second + 's', horizontal(second * trial.hz) - 6, height - 4);
  for (const [trace, ink, thickness] of [[trial.baseline,'dim',1.5],[trial.oracle,'blue',4],[trial.predicted,'green',2]]) {
    ctx.beginPath();
    ctx.strokeStyle = color(ink);
    ctx.lineWidth = thickness;
    ctx.setLineDash(ink === 'dim' ? [4, 4] : []);
    trace.forEach((value, sample) => ctx.lineTo(horizontal(sample), vertical(value)));
    ctx.stroke();
  }
  ctx.lineWidth = 1;
  line(ctx, 'ink', horizontal(frame), 4, horizontal(frame), bottom);
}

function draw() {
  if (!trial) return;
  ui.clock.value = (frame / trial.hz).toFixed(2) + ' s';
  ui.time.value = frame;
  scene();
  chart();
}

function pause() {
  cancelAnimationFrame(animation);
  animation = null;
  ui.play.textContent = '▶ 播放';
}

function play() {
  if (animation) return pause();
  const last = trial.oracle.length - 1;
  if (frame >= last) frame = 0;
  const start = performance.now() - frame * 1000 / trial.hz;
  ui.play.textContent = 'Ⅱ 暂停';
  function tick(now) {
    frame = Math.min(last, Math.max(0, Math.round((now - start) * trial.hz / 1000)));
    draw();
    if (frame < last) animation = requestAnimationFrame(tick);
    else pause();
  }
  animation = requestAnimationFrame(tick);
}

async function load(height, fit, autoplay = false) {
  pause();
  controls.disabled = true;
  ui.guide.textContent = fit && !fitted ? '用 2.00 m 参考轨迹搜索恢复系数…' : '生成同步轨迹…';
  try {
    const response = await fetch('/trial?height=' + height + '&fit=' + Number(fit));
    if (!response.ok) throw Error(response.status);
    trial = await response.json();
    fitted = fit;
    frame = 0;
    ui.time.max = trial.oracle.length - 1;
    ui.height.value = trial.height;
    ui.meters.value = trial.height.toFixed(2) + ' m';
    ui.belief.textContent = trial.coefficient.toFixed(3);
    ui.error.textContent = trial.after_cm.toFixed(2) + ' cm';
    ui.before.textContent = '默认误差 ' + trial.before_cm.toFixed(2) + ' cm · 最大穿透 ' + trial.penetration_cm.toFixed(2) + ' cm';
    ui.fit.disabled = fitted;
    ui.fit.textContent = fitted ? '✓ 已用 2.00 m 演示校准' : '用 2.00 m 演示校准';
    ui.clear.disabled = !fitted;
    ui.guide.textContent = fitted ? '换个高度试试。估计世界保留校准结果，不会用新高度重新拟合。' : '先播放两条轨迹，再用一次落球演示校准，观察反弹高度的变化。';
    ui.kind.textContent = trial.height === trial.calibration ? '校准高度 · 唯一用于拟合的演示' :
      trial.holdout.includes(trial.height) ? '留出高度 · 仅评估' : '自由试验 · 不参与拟合';
    ui.presets.replaceChildren();
    for (const value of [...trial.holdout, trial.calibration].sort((first, second) => first - second)) {
      const button = document.createElement('button');
      button.textContent = value.toFixed(1) + ' m';
      button.classList.toggle('active', value === trial.height);
      button.onclick = () => load(value, fitted, true);
      ui.presets.append(button);
    }
    controls.disabled = false;
    draw();
    if (autoplay) play();
  } catch (error) {
    ui.guide.textContent = '无法加载轨迹，请检查本地服务并刷新页面。' + error.message;
  }
}

ui.play.onclick = play;
ui.reset.onclick = () => { pause(); frame = 0; draw(); };
ui.fit.onclick = () => load(trial.height, true, true);
ui.clear.onclick = () => load(trial.height, false);
ui.height.oninput = () => { ui.meters.value = Number(ui.height.value).toFixed(2) + ' m'; };
ui.height.onchange = () => load(ui.height.value, fitted, true);
ui.time.oninput = () => { pause(); frame = Number(ui.time.value); draw(); };
window.addEventListener('resize', draw);
load(2, false);
