import * as engine from './upstream.js';

let model;
self.onmessage = async ({data}) => {
  try {
    if (data.type === 'load') {
      const start = performance.now();
      model = engine.moonlm_load(new Uint8Array(await data.file.arrayBuffer()), data.file.name);
      if (model < 0) throw Error(engine.moonlm_last_error());
      postMessage({type: 'ready', loadMs: performance.now() - start});
      return;
    }
    const start = performance.now();
    let count = 0, first;
    const stats = engine.moonlm_generate(model, data.prompt, data.limit, 0, piece => {
      if (count++ === 0) first = performance.now();
      postMessage({type: 'token', piece});
    });
    const end = performance.now();
    if (!stats.length) throw Error(engine.moonlm_last_error());
    postMessage({type: 'done', ids: Array.from(engine.moonlm_last_tokens()), tokens: count, firstMs: count ? first - start : null,
      decodeTps: count > 1 ? 1000 * (count - 1) / (end - first) : null});
  } catch (e) { postMessage({type: 'error', message: e.message}); }
};
