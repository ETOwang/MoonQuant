// From repo root: node bench/browser.cjs /path/to/model.gguf > results.json
const {chromium} = require('playwright');
const {createServer} = require('node:http');
const {readFile} = require('node:fs/promises');
const {resolve, basename} = require('node:path');
const assert = require('node:assert/strict');

async function main() {
  const model = process.argv[2];
  if (!model) throw Error('usage: browser.cjs MODEL.gguf');
  const root = resolve(__dirname, '..');
  const assets = new Map([
    ['/worker.js', 'web/worker.js'], ['/decoder.wasm', 'web/decoder.wasm'],
    ['/upstream-worker.js', 'bench/upstream-worker.js'], ['/upstream.js', '.integration/upstream.js'],
  ]);
  const server = createServer(async (req, res) => {
    if (req.url === '/') { res.setHeader('Content-Type', 'text/html'); return res.end('<input type=file>'); }
    const asset = assets.get(req.url);
    if (!asset) { res.writeHead(404); return res.end(); }
    try {
      const bytes = await readFile(resolve(root, asset));
      res.setHeader('Content-Type', asset.endsWith('.wasm') ? 'application/wasm' : 'text/javascript');
      res.end(bytes);
    } catch { res.writeHead(404); res.end(); }
  });
  await new Promise(ok => server.listen(0, '127.0.0.1', ok));
  let browser;
  try {
    browser = await chromium.launch({channel: 'chrome', headless: true});
    const page = await browser.newPage();
    await page.goto('http://127.0.0.1:' + server.address().port);
    await page.locator('input').setInputFiles(model);
    const prompt = 'The capital of France is', limit = 8;
    const results = [];
    for (const mode of ['upstream-js', 'scalar', 'simd']) {
      results.push(await page.evaluate(async ({mode, prompt, limit}) => {
        const worker = new Worker(mode === 'upstream-js' ? '/upstream-worker.js' : '/worker.js', {type: 'module'});
        function request(message) {
          const ids = [];
          return new Promise((resolve, reject) => {
            worker.onerror = event => reject(Error(event.message));
            worker.onmessage = ({data}) => {
              if (data.type === 'error') reject(Error(data.message));
              else if (data.type === 'token') ids.push(data.id);
              else resolve({ids, ...data});
            };
            worker.postMessage(message);
          });
        }
        try {
          const {loadMs} = await request({type: 'load', file: document.querySelector('input').files[0]});
          const runs = [];
          for (let i = 0; i < 4; i++) {
            const result = await request({type: 'generate', prompt, limit, kernel: mode});
            if (i > 0) runs.push(result); // one warm-up per engine
          }
          return {mode, loadMs, runs};
        } finally { worker.terminate(); }
      }, {mode, prompt, limit}));
    }
    const expected = results[0].runs[0].ids;
    assert.ok(expected.length > 1, 'at least two tokens needed for decode timing');
    for (const {runs} of results) for (const {ids} of runs) assert.deepEqual(ids, expected);
    console.log(JSON.stringify({browser: browser.version(), model: basename(model), prompt, limit, results}, null, 2));
  } finally { if (browser) await browser.close(); server.close(); }
}
main().catch(e => {console.error(e); process.exitCode = 1;});
