const el = id => document.getElementById(id);
const modes = {
  simd: {label: 'Wasm SIMD', worker: './worker.js'},
  scalar: {label: 'Wasm 标量', worker: './worker.js'},
  'upstream-js': {label: '原版 MoonLM JS', worker: './upstream-worker.js'},
};
const results = new Map();
let file, worker, workerPath, ready = false, loading = false, batch;

function controls() {
  const busy = loading || Boolean(batch);
  for (const id of ['start', 'compare-all']) el(id).disabled = !file || busy;
  for (const id of ['prompt', 'limit', 'kernel']) el(id).disabled = busy;
  el('stop').hidden = !file;
}

function releaseWorker() {
  worker?.terminate();
  worker = workerPath = undefined;
  ready = loading = false;
}

function resetResults() {
  results.clear();
  el('comparison').hidden = true;
  el('runs').replaceChildren();
  el('parity').textContent = '';
}

function unload() {
  releaseWorker();
  file = batch = undefined;
  el('file').value = '';
  el('output').textContent = '';
  resetResults();
  controls();
}

function renderComparison() {
  const rows = [];
  for (const [mode, {label}] of Object.entries(modes)) {
    if (!results.has(mode)) continue;
    const {tokens, firstMs, decodeTps} = results.get(mode);
    const row = document.createElement('tr');
    for (const value of [label, tokens, firstMs?.toFixed(0) ?? '—', decodeTps?.toFixed(2) ?? '—']) {
      row.insertCell().textContent = value;
    }
    rows.push(row);
  }
  el('runs').replaceChildren(...rows);
  el('comparison').hidden = false;
  const sequences = Array.from(results.values(), result => result.ids);
  if (sequences.length < 2) {
    el('parity').textContent = '';
    return;
  }
  const shared = Math.min(...sequences.map(ids => ids.length));
  let pos = 0;
  while (pos < shared && sequences.every(ids => ids[pos] === sequences[0][pos])) pos++;
  const prefix = sequences.length === 3 ? '三个后端' : '已运行的两个后端';
  el('parity').textContent = pos < shared ? '第 ' + (pos + 1) + ' 个 token ID 不同。'
    : sequences.some(ids => ids.length !== shared) ? '生成的 token 数不同；共同前缀的 ID 一致。'
    : shared === 0 ? prefix + '均未输出 token。' : prefix + '生成的 ' + shared + ' 个 token ID 一致。';
}

function fail(message) {
  if (loading) {
    releaseWorker();
    el('status').textContent = file.name + ' · 加载失败';
  }
  batch = undefined;
  el('stats').textContent = message;
  controls();
}

function receive({data}) {
  switch (data.type) {
    case 'ready': {
      loading = false;
      ready = true;
      const backend = workerPath === modes.simd.worker ? 'Wasm' : 'MoonLM JS';
      el('status').textContent = file.name + ' · ' + backend + ' 加载 ' + (data.loadMs / 1000).toFixed(2) + ' s';
      if (batch) generate();
      else el('stats').textContent = '模型就绪。';
      break;
    }
    case 'token':
      batch.ids.push(data.id);
      el('output').textContent += data.piece;
      break;
    case 'done': {
      const mode = batch.modes[batch.index];
      results.set(mode, {...data, ids: batch.ids});
      renderComparison();
      if (++batch.index < batch.modes.length) {
        runNext();
        return;
      }
      const memory = data.wasmMiB === undefined ? '' : ' · Wasm 线性内存 ' + data.wasmMiB.toFixed(1) + ' MiB';
      el('stats').textContent = (batch.modes.length === 1 ? '已生成 ' + data.tokens + ' 个 token' + memory : '三后端对比完成。');
      batch = undefined;
      break;
    }
    case 'error': fail(data.message); break;
  }
  controls();
}

function load(mode) {
  releaseWorker();
  workerPath = modes[mode].worker;
  loading = true;
  const instance = new Worker(workerPath, {type: 'module'});
  worker = instance;
  instance.onmessage = event => { if (worker === instance) receive(event); };
  instance.onerror = event => {
    if (worker !== instance) return;
    releaseWorker();
    el('status').textContent = file.name + ' · 后端已停止';
    fail(event.message);
  };
  el('status').textContent = '正在加载 ' + file.name + '…';
  el('stats').textContent = '准备 ' + modes[mode].label + '…';
  instance.postMessage({type: 'load', file});
  controls();
}

function generate() {
  const {prompt, limit, modes: queue, index} = batch;
  const kernel = queue[index];
  el('stats').textContent = '正在运行 ' + modes[kernel].label + (queue.length > 1 ? '（' + (index + 1) + '/' + queue.length + '）…' : '…');
  worker.postMessage({type: 'generate', prompt, limit, kernel});
}

function runNext() {
  const mode = batch.modes[batch.index];
  batch.ids = [];
  el('output').textContent = '';
  if (ready && modes[mode].worker === workerPath) generate();
  else load(mode);
}

el('stop').onclick = () => {
  unload();
  el('status').textContent = '模型已卸载。';
  el('stats').textContent = '重新选择模型即可继续。';
};

el('file').onchange = () => {
  const selected = el('file').files[0];
  if (!selected) return;
  unload();
  file = selected;
  load(el('kernel').value);
};

for (const id of ['prompt', 'limit']) el(id).oninput = resetResults;
document.querySelector('form').onsubmit = event => {
  event.preventDefault();
  if (!file || loading || batch) return;
  const all = event.submitter === el('compare-all');
  const mode = el('kernel').value;
  if (all) resetResults();
  // Keep both Wasm modes adjacent to reuse the resident model. Start with JS
  // only when it is already loaded, so every batch needs at most one reload.
  const queue = workerPath === modes['upstream-js'].worker
    ? ['upstream-js', 'scalar', 'simd'] : ['simd', 'scalar', 'upstream-js'];
  batch = {
    modes: all ? queue : [mode],
    index: 0,
    prompt: el('prompt').value,
    limit: el('limit').valueAsNumber,
  };
  runNext();
  controls();
};
