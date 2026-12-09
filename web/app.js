const el = id => document.getElementById(id);
const modes = {
  simd: {label: 'Wasm SIMD', worker: './worker.js'},
  scalar: {label: 'Wasm 标量', worker: './worker.js'},
  'upstream-js': {label: '原版 MoonLM JS', worker: './upstream-worker.js'},
};
let file, worker, workerPath, ready = false, busy = false;
let pathLabel, pending;
const results = new Map();

function controls() {
  el('start').disabled = !file || busy;
  el('stop').hidden = !file;
  for (const id of ['prompt', 'limit', 'kernel']) el(id).disabled = busy;
}

function releaseWorker() {
  worker?.terminate();
  worker = undefined;
  workerPath = undefined;
  ready = false;
}

function resetResults() {
  results.clear();
  el('comparison').hidden = true;
  el('runs').replaceChildren();
}

function unload() {
  releaseWorker();
  file = pending = undefined;
  busy = false;
  el('file').value = '';
  el('output').textContent = '';
  resetResults();
  controls();
}

function compare() {
  const rows = Object.entries(modes).filter(([mode]) => results.has(mode)).map(([mode, {label}]) => {
    const {tokens, firstMs, decodeTps} = results.get(mode);
    const row = document.createElement('tr');
    for (const value of [label, tokens, firstMs?.toFixed(0) ?? '—', decodeTps?.toFixed(2) ?? '—']) {
      const cell = row.insertCell();
      cell.textContent = value;
    }
    return row;
  });
  el('runs').replaceChildren(...rows);
  el('comparison').hidden = false;
}

function fail(message) {
  if (!ready) releaseWorker();
  busy = false;
  pending = undefined;
  el('stats').textContent = message;
  controls();
}

function receive({data}) {
  switch (data.type) {
    case 'ready':
      busy = Boolean(pending);
      ready = true;
      el('status').textContent = file.name + ' · ' + pathLabel + '加载 ' + (data.loadMs / 1000).toFixed(2) + ' s';
      el('stats').textContent = '模型就绪。';
      if (pending) generate();
      break;
    case 'token':
      el('output').textContent += data.piece;
      break;
    case 'done': {
      results.set(pending.kernel, data);
      pending = undefined;
      busy = false;
      const memory = data.wasmMiB === undefined ? '' : ' · Wasm 线性内存 ' + data.wasmMiB.toFixed(1) + ' MiB';
      el('stats').textContent = '已生成 ' + data.tokens + ' 个 token' + memory;
      compare();
      break;
    }
    case 'error': fail(data.message); break;
  }
  controls();
}

function load(mode) {
  releaseWorker();
  const backend = modes[mode];
  workerPath = backend.worker;
  pathLabel = mode === 'upstream-js' ? 'MoonLM JS ' : 'Wasm ';
  busy = true;
  worker = new Worker(workerPath, {type: 'module'});
  worker.onmessage = receive;
  worker.onerror = event => { releaseWorker(); fail(event.message); };
  el('status').textContent = '正在加载 ' + file.name + '…';
  el('stats').textContent = '准备 ' + backend.label + '…';
  worker.postMessage({type: 'load', file});
  controls();
}

function generate() {
  el('stats').textContent = '正在运行 ' + modes[pending.kernel].label + '…';
  worker.postMessage(pending);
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
  if (!file || busy) return;
  const kernel = el('kernel').value;
  pending = {type: 'generate', prompt: el('prompt').value, limit: el('limit').valueAsNumber, kernel};
  busy = true;
  el('output').textContent = '';
  if (ready && modes[kernel].worker === workerPath) generate();
  else load(kernel);
  controls();
};
