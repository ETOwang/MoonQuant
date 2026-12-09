// Match the Wasm worker protocol while running the unmodified MoonLM JS bundle.
import * as engine from './upstream.js';

let model;

self.onmessage = async ({data}) => {
  try {
    if (data.type === 'load') {
      const start = performance.now();
      if (model !== undefined) engine.moonlm_free(model);
      model = undefined;
      const handle = engine.moonlm_load(new Uint8Array(await data.file.arrayBuffer()), data.file.name);
      if (handle < 0) throw Error(engine.moonlm_last_error());
      model = handle;
      postMessage({type: 'ready', loadMs: performance.now() - start});
      return;
    }
    if (model === undefined) throw Error('请先加载模型。');
    const start = performance.now();
    let count = 0, first, prefix = '';
    const stats = engine.moonlm_generate(model, data.prompt, data.limit, 0, () => {
      if (count++ === 0) first = performance.now();
      const ids = engine.moonlm_last_tokens();
      // The upstream callback yields a raw token piece. Decode complete UTF-8
      // first so byte-level tokens cannot display stray replacement characters.
      const text = engine.moonlm_decode_prefix(model, ids);
      postMessage({type: 'token', id: ids[ids.length - 1], piece: text.slice(prefix.length)});
      prefix = text;
    });
    const end = performance.now();
    if (!stats.length) throw Error(engine.moonlm_last_error());
    postMessage({type: 'done', tokens: count, firstMs: count ? first - start : null,
      decodeTps: count > 1 ? 1000 * (count - 1) / (end - first) : null});
  } catch (e) {
    postMessage({type: 'error', message: e.message});
  }
};
