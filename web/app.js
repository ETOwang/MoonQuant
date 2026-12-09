const el = id => document.getElementById(id);
let worker, ready = false, busy = false;
function controls() {
  el('start').disabled = !ready || busy;
  el('stop').hidden = !worker;
}
function unload() {
  worker?.terminate(); worker = null; ready = false; busy = false;
  el('file').value = ''; controls();
}
el('stop').onclick = () => { unload(); el('status').textContent = '模型已卸载。'; el('stats').textContent = '重新选择模型即可继续。'; };
el('file').onchange = () => {
  const file = el('file').files[0];
  if (!file) return;
  unload();
  worker = new Worker('./worker.js', {type: 'module'});
  el('status').textContent = '正在加载 ' + file.name + '…';
  el('output').textContent = ''; el('stats').textContent = ''; controls();
  function failed(message) {
    if (!ready) unload(); else busy = false;
    el('status').textContent = message; controls();
  }
  worker.onerror = event => { unload(); failed(event.message); };
  worker.onmessage = ({data}) => {
    switch (data.type) {
      case 'ready':
        ready = true; el('status').textContent = file.name + ' · 加载 ' + (data.loadMs / 1000).toFixed(2) + ' s';
        el('stats').textContent = '模型就绪。'; break;
      case 'token': el('output').textContent += data.piece; break;
      case 'done': {
        busy = false;
        const stats = [data.tokens + ' token'];
        if (data.firstMs !== null) stats.push('首 token ' + data.firstMs.toFixed(0) + ' ms');
        if (data.decodeTps !== null) stats.push(data.decodeTps.toFixed(2) + ' token/s');
        stats.push('Wasm 内存 ' + data.wasmMiB.toFixed(1) + ' MiB');
        el('stats').textContent = stats.join(' · '); break;
      }
      case 'error': failed(data.message); el('stats').textContent = '运行未完成。'; break;
    }
    controls();
  };
  worker.postMessage({type: 'load', file});
};
document.querySelector('form').onsubmit = event => {
  event.preventDefault(); if (!ready || busy) return;
  busy = true; controls(); el('output').textContent = ''; el('stats').textContent = '生成中…';
  worker.postMessage({type: 'generate', prompt: el('prompt').value, limit: el('limit').valueAsNumber, kernel: el('kernel').value});
};
