const ui = Object.fromEntries([...document.querySelectorAll('[id]')].map(element => [element.id, element]));
const controls = document.querySelector('fieldset');
const presets = [...document.querySelectorAll('[data-preset]')];
const blocks = document.querySelectorAll('.rail i');
const sliders = [ui.force, ui.duration, ui.speed];
const same = (left, right) => left.every((value, index) => value === right[index]);
let trial, animation, frame = 0, distance;

function draw() {
  const values = [trial.oracle[frame], trial.prediction[frame]];
  ui.actual.value = values[0].toFixed(3) + ' m';
  ui.estimated.value = values[1].toFixed(3) + ' m';
  values.forEach((value, index) => blocks[index].style.left = 100 * value / distance + '%');
  ui.time.value = frame;
  ui.clock.value = (frame / trial.hz).toFixed(2) + ' s';
}

function pause() {
  cancelAnimationFrame(animation);
  animation = null;
  ui.play.textContent = '▶ 播放';
}

function play() {
  if (animation) return pause();
  if (frame === trial.hz) frame = 0;
  const start = performance.now() - frame * 1000 / trial.hz;
  ui.play.textContent = 'Ⅱ 暂停';
  function tick(now) {
    frame = Math.min(trial.hz, Math.max(0, Math.round((now - start) * trial.hz / 1000)));
    draw();
    if (frame < trial.hz) animation = requestAnimationFrame(tick);
    else pause();
  }
  animation = requestAnimationFrame(tick);
}

function belief() {
  const ctx = ui.heat.getContext('2d');
  ctx.clearRect(0, 0, 520, 460);
  const peak = Math.max(...trial.weights.flat());
  ctx.fillStyle = '#2dd4bf';
  trial.weights.forEach((row, index) => row.forEach((weight, column) => {
    ctx.globalAlpha = 0.06 + 0.94 * Math.sqrt(weight / Math.max(peak, 0.04));
    ctx.fillRect(76 + column * 20, 404 - index * 19, 18, 17);
  }));
  ctx.globalAlpha = 1;
  ctx.font = '22px monospace';
  ctx.fillStyle = '#8fa0bd';
  ctx.fillText('kg', 12, 21);
  ctx.fillText('μ', 502, 450);
  for (const index of [0, 5, 10, 15, 20]) {
    ctx.fillText((1 + index / 10).toFixed(1), 12, 420 - index * 19);
    ctx.fillText((0.05 + index / 50).toFixed(2), 56 + index * 20, 450);
  }
  ui.mass.textContent = trial.mass.toFixed(3) + ' kg';
  ui.mu.textContent = trial.friction.toFixed(3);
  ui.massRange.textContent = trial.mass_interval.join(' – ') + ' kg';
  ui.muRange.textContent = trial.friction_interval.join(' – ');
}

function record(action) {
  const row = ui.history.insertRow();
  const label = Object.keys(trial.presets).find(key => same(trial.presets[key], action));
  const fields = trial.history.length ? [trial.history.length + ' · ' + (label || '自定'), ...action] :
    ['初始', '—', '—', '—'];
  for (const name of ['Frozen','Latest','Incremental','Batch','Oracle']) {
    const scores = trial.scores[name];
    const mean = scores.reduce((sum, error) => sum + error, 0) / scores.length;
    fields.push(mean > 0 && mean < 0.001 ? '<0.001' : mean.toFixed(3));
  }
  for (const value of fields) row.insertCell().textContent = value;
}

function readAction() {
  return sliders.map(input => Number(input.value));
}

function showInputs() {
  ui.forceText.value = ui.force.value + ' N';
  ui.durationText.value = ui.duration.value + ' s';
  ui.speedText.value = ui.speed.value + ' m/s';
}

async function load(action, observe = false, clear = false) {
  pause();
  controls.disabled = true;
  ui.guide.textContent = observe ? '正在比较 441 组质量与摩擦组合…' : '同步两个世界…';
  try {
    const response = await fetch('/slide', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({action, observe, token:clear ? '' : trial?.token})
    });
    if (!response.ok) throw Error(response.status === 410 ? '记忆已过期' : '仿真请求失败');
    trial = await response.json();
    if (ui.test.options.length === 1) {
      trial.holdout.forEach((item, index) => ui.test.add(new Option('测试 ' + (index + 1), index)));
    }
    const test = trial.holdout.findIndex(item => same(item, action));
    ui.test.value = test < 0 ? '' : String(test);
    presets.forEach(button => button.classList.toggle('active', same(trial.presets[button.dataset.preset], action)));
    sliders.forEach((input, index) => input.value = action[index]);
    showInputs();
    const count = trial.history.length;
    ui.count.textContent = '观测 ' + count + ' / ' + trial.limit;
    ui.observe.disabled = trial.reserved || count >= trial.limit;
    ui.clear.disabled = !count;
    ui.guide.textContent = trial.reserved ? '留出动作仅用于评估，不能纳入观测。' :
      count >= trial.limit ? '本轮已满，请清空记忆再试。' :
      !count ? '先播放 A，再点「纳入观测」。看看自由滑动能否确定质量。' :
      observe ? '已更新物性。换个动作试播，或选择留出测试检查预测。' :
      '当前仅试播，尚未把这次交互纳入观测。';
    if (!count) ui.history.replaceChildren();
    if (observe || !count) record(action);
    const mse = trial.oracle.reduce((sum, value, index) =>
      sum + (value - trial.prediction[index]) ** 2, 0) / trial.oracle.length;
    ui.trialError.textContent = 'RMSE ' + (Math.sqrt(mse) * 100).toFixed(3) + ' cm';
    distance = Math.max(1, Math.ceil(Math.max(...trial.oracle, ...trial.prediction)));
    const ticks = document.querySelector('.ticks');
    ticks.replaceChildren();
    for (let index = 0; index <= 4; index++) {
      const tick = document.createElement('span');
      tick.textContent = distance * index / 4 + ' m';
      ticks.append(tick);
    }
    belief();
    frame = 0;
    draw();
    controls.disabled = false;
    if (!clear) play();
  } catch (error) {
    ui.guide.textContent = error.message + '，请刷新页面。';
  }
}

ui.play.onclick = play;
ui.reset.onclick = () => { pause(); frame = 0; draw(); };
ui.time.oninput = () => { pause(); frame = Number(ui.time.value); draw(); };
ui.observe.onclick = () => load(readAction(), true);
ui.clear.onclick = () => load(trial.presets.A, false, true);
ui.test.onchange = () => load(ui.test.value === '' ? trial.presets.A : trial.holdout[ui.test.value]);
for (const button of presets) button.onclick = () => load(trial.presets[button.dataset.preset]);
for (const input of sliders) {
  input.oninput = showInputs;
  input.onchange = () => load(readAction());
}
load([0, 1, 3], false, true);
