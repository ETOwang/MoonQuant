// One Worker owns one resident model and serializes inference requests.
let api;
let detail = '';
const decode = new TextDecoder('utf-8', {fatal: true});
let emitted = 0, firstAt = 0;

async function load(file) {
  const response = await fetch('./decoder.wasm');
  if (!response.ok) throw new Error('找不到 decoder.wasm，请先运行 web/build.sh。');
  const {instance} = await WebAssembly.instantiateStreaming(response, {
    host: {emit(id, ptr, len) {
      const piece = decode.decode(new Uint8Array(api.memory.buffer, ptr, len));
      if (id < 0) { detail = piece; return; }
      if (emitted++ === 0) firstAt = performance.now();
      postMessage({type: 'token', id, piece});
    }},
  });
  api = instance.exports;
  if (file.size <= 0 || file.size > 0x7fffffff) throw new Error('模型文件必须在 1 B 到 2 GiB（不含）之间。');
  const start = performance.now();
  const ptr = api.reserve(file.size);
  let offset = 0;
  for await (const chunk of file.stream()) {
    new Uint8Array(api.memory.buffer, ptr + offset, chunk.length).set(chunk);
    offset += chunk.length;
  }
  if (offset !== file.size || api.load_model() !== 0) throw new Error(detail || '模型读取失败。');
  postMessage({type: 'ready', loadMs: performance.now() - start});
}

function generate({prompt, limit, kernel}) {
  if (!api) throw new Error('请先加载模型。');
  const bytes = new TextEncoder().encode(prompt);
  const ptr = api.reserve(bytes.length);
  new Uint8Array(api.memory.buffer, ptr, bytes.length).set(bytes);
  emitted = 0; detail = '';
  const start = performance.now();
  if (api.generate(limit, kernel === 'simd') !== 0) throw new Error(detail || '生成失败。');
  const end = performance.now();
  postMessage({type: 'done', tokens: emitted, firstMs: emitted ? firstAt - start : null,
    decodeTps: emitted > 1 ? (emitted - 1) * 1000 / (end - firstAt) : null,
    wasmMiB: api.memory.buffer.byteLength / 1048576});
}

let queue = Promise.resolve();
self.onmessage = ({data}) => {
  queue = queue.then(() => data.type === 'load' ? load(data.file) : generate(data))
    .catch(error => postMessage({type: 'error', message: error.message}));
};
