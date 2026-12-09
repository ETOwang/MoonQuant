// From repo root: node bench/browser.cjs /path/to/model.gguf > results.json
const {chromium} = require('playwright');
const {createServer} = require('node:http');
const {execFileSync} = require('node:child_process');
const {readFile} = require('node:fs/promises');
const {resolve, basename} = require('node:path');
const assert = require('node:assert/strict');

// A new browser is launched per mode. Sum RSS over only its process tree;
// read all rows from one ps invocation rather than summing per-process peaks.
function rssMiB(browserPid) {
  const rows = execFileSync('ps', ['-e', '-o', 'pid=,ppid=,rss='], {encoding: 'utf8'})
    .trim().split('\n').map(line => line.trim().split(/\s+/).map(Number));
  const children = new Map(), sizes = new Map();
  for (const [pid, parent, rss] of rows) {
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent).push(pid);
    sizes.set(pid, rss);
  }
  assert.ok(sizes.has(browserPid), 'Chrome browser process not found in ps output');
  function sum(pid) {
    return sizes.get(pid) + (children.get(pid) ?? []).reduce((rss, child) => rss + sum(child), 0);
  }
  return sum(browserPid) / 1024;
}

async function main() {
  const model = process.argv[2];
  if (!model) throw Error('usage: browser.cjs MODEL.gguf');
  const root = resolve(__dirname, '..');
  const assets = new Map([
    ['/worker.js', 'web/worker.js'], ['/decoder.wasm', 'web/decoder.wasm'],
    ['/upstream-worker.js', 'web/upstream-worker.js'], ['/upstream.js', 'web/upstream.js'],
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
  assert.equal(process.platform, 'linux', 'browser process-tree RSS requires Linux ps');
  await new Promise(ok => server.listen(0, '127.0.0.1', ok));
  try {
    const prompt = 'The capital of France is', limit = 8;
    const results = [];
    let chromeVersion;
    for (const mode of ['upstream-js', 'scalar', 'simd']) {
      const browser = await chromium.launch({channel: 'chrome', headless: true});
      let timer;
      try {
        chromeVersion = browser.version();
        const page = await browser.newPage();
        await page.goto('http://127.0.0.1:' + server.address().port);
        await page.locator('input').setInputFiles(model);
        const session = await browser.newBrowserCDPSession();
        const {processInfo} = await session.send('SystemInfo.getProcessInfo');
        await session.detach();
        const browserPid = processInfo.find(process => process.type === 'browser').id;
        const idleRssMiB = rssMiB(browserPid);
        let peakRssMiB = idleRssMiB, samples = 1;
        timer = setInterval(() => {
          peakRssMiB = Math.max(peakRssMiB, rssMiB(browserPid));
          samples++;
        }, 50);
        timer.unref();
        const result = await page.evaluate(async ({mode, prompt, limit}) => {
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
        }, {mode, prompt, limit});
        peakRssMiB = Math.max(peakRssMiB, rssMiB(browserPid));
        results.push({...result, idleRssMiB, peakRssMiB, samples: samples + 1});
      } finally {
        clearInterval(timer);
        await browser.close();
      }
    }
    const expected = results[0].runs[0].ids;
    assert.ok(expected.length > 1, 'at least two tokens needed for decode timing');
    for (const {runs} of results) for (const {ids} of runs) assert.deepEqual(ids, expected);
    console.log(JSON.stringify({browser: chromeVersion, rssIntervalMs: 50, model: basename(model), prompt, limit, results}, null, 2));
  } finally { server.close(); }
}
main().catch(e => {console.error(e); process.exitCode = 1;});
