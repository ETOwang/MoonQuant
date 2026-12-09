// Usage: node smoke.mjs decoder.wasm model.gguf
import { readFile } from 'node:fs/promises';
import assert from 'node:assert/strict';

const [wasm, model] = process.argv.slice(2);
let api, ids = [], text = '', error = '';
const decoder = new TextDecoder('utf-8', {fatal: true});
const { instance } = await WebAssembly.instantiate(await readFile(wasm), {
  host: { emit(id, ptr, len) {
    const piece = decoder.decode(new Uint8Array(api.memory.buffer, ptr, len));
    if (id < 0) error = piece;
    else { ids.push(id); text += piece; }
  } },
});
api = instance.exports;
function stage(bytes) {
  const ptr = api.reserve(bytes.length);
  new Uint8Array(api.memory.buffer, ptr, bytes.length).set(bytes);
}
stage(new Uint8Array([0, 1, 2]));
assert.equal(api.load_model(), -1);
assert.ok(error);
stage(await readFile(model));
assert.equal(api.load_model(), 0, error);
const outputs = [];
for (const simd of [0, 1]) {
  ids = []; text = '';
  stage(new TextEncoder().encode('The capital of France is'));
  assert.equal(api.generate(8, simd), 0, error);
  assert.ok(ids.length > 0);
  outputs.push({ids, text});
}
assert.deepEqual(outputs[0], outputs[1]);
console.log(outputs[1]);
