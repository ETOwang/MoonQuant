// Run after web/build.sh: node web/smoke.cjs MODEL.gguf
const assert = require('node:assert/strict');
const {readFile} = require('node:fs/promises');
const {createServer} = require('node:http');
const {join} = require('node:path');
const {chromium} = require('playwright');

const assets = {
  '/': ['index.html', 'text/html'],
  '/style.css': ['style.css', 'text/css'],
  '/app.js': ['app.js', 'text/javascript'],
  '/worker.js': ['worker.js', 'text/javascript'],
  '/upstream-worker.js': ['upstream-worker.js', 'text/javascript'],
  '/upstream.js': ['upstream.js', 'text/javascript'],
  '/decoder.wasm': ['decoder.wasm', 'application/wasm'],
};

async function main() {
  const model = process.argv[2];
  assert.ok(model, 'usage: node web/smoke.cjs MODEL.gguf');
  const server = createServer(async (req, res) => {
    const asset = assets[req.url];
    if (asset) {
      const [name, type] = asset;
      try {
        const bytes = await readFile(join(__dirname, name));
        res.setHeader('Content-Type', type);
        res.end(bytes);
        return;
      } catch (e) { console.error(e.message); }
    }
    res.writeHead(404).end();
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  let browser;
  try {
    browser = await chromium.launch({channel: 'chrome', headless: true});
    const page = await browser.newPage({viewport: {width: 1100, height: 960}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('http://127.0.0.1:' + server.address().port);
    const file = page.locator('#file');
    await file.setInputFiles({name: 'invalid.gguf', mimeType: 'application/octet-stream', buffer: Buffer.from('bad')});
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('加载失败'));
    await file.setInputFiles(model);
    await page.waitForFunction(() => document.querySelector('#stats').textContent === '模型就绪。');
    await page.locator('#limit').fill('8');

    // Cancel a pending batch, then reload and exercise the comparison.
    await page.locator('#compare-all').click();
    await page.locator('#stop').click();
    assert.equal(await page.locator('#start').isDisabled(), true);
    assert.equal(await page.locator('#comparison').isHidden(), true);
    await file.setInputFiles(model);
    await page.locator('#compare-all').click();
    await page.waitForFunction(() => document.querySelector('#stats').textContent === '三后端对比完成。', undefined, {timeout: 90_000});

    const rows = await page.locator('#runs tr').evaluateAll(rows =>
      rows.map(row => Array.from(row.cells, cell => cell.textContent)));
    assert.deepEqual(rows.map(row => row[0]), ['Wasm SIMD', 'Wasm 标量', '原版 MoonLM JS']);
    for (const [, tokens, first, tps] of rows) {
      assert.equal(tokens, '8');
      assert.ok(Number(first) > 0 && Number(tps) > 0);
    }
    assert.equal(await page.locator('#parity').innerText(), '三个后端生成的 8 个 token ID 一致。');
    assert.equal(await page.locator('#output').textContent(), ' Paris. Paris is the largest city in');
    if (process.env.MOONQUANT_SCREENSHOT) {
      await page.screenshot({path: process.env.MOONQUANT_SCREENSHOT, fullPage: true});
    }
    await page.setViewportSize({width: 385, height: 800});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    await page.locator('#prompt').fill('A different prompt');
    assert.equal(await page.locator('#comparison').isHidden(), true);
    assert.deepEqual(errors, []);
    console.log('Chrome: recovered from invalid model, cancelled a run, and matched all 8 token IDs across three backends.');
  } finally {
    if (browser) await browser.close();
    server.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
