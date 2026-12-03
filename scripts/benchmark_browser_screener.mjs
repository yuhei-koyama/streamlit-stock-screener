#!/usr/bin/env node
// Measure the local static screener in a fresh installed Chromium browser.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { access, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { get } from 'node:http';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { setTimeout as delay } from 'node:timers/promises';
import { parseArgs } from 'node:util';

const MODES = ['off', 'threshold', 'top100'];
const MOBILE_NETWORK = {
  offline: false, latency: 150, downloadThroughput: 200_000,
  uploadThroughput: 93_750, connectionType: 'cellular4g',
};
const TARGETS = {
  mobile: { width: 390, height: 844, deviceScaleFactor: 1, mobile: true },
  desktop: { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false },
};
const TIMEOUT_MS = 25_000;

class DevTools {
  nextId = 0;
  pending = new Map();

  constructor(socket) {
    this.socket = socket;
    socket.addEventListener('message', ({ data }) => {
      const message = JSON.parse(data);
      const command = this.pending.get(message.id);
      if (!command) return;
      if (message.error) command.reject(new Error(message.error.message));
      else command.resolve(message.result);
    });
    socket.addEventListener('close', () => {
      for (const command of this.pending.values()) command.reject(new Error('DevTools connection closed'));
    });
  }

  async send(method, params = {}, sessionId) {
    const id = ++this.nextId;
    let timer;
    try {
      return await new Promise((resolve, reject) => {
        timer = setTimeout(() => reject(new Error('DevTools timeout: ' + method)), TIMEOUT_MS);
        this.pending.set(id, { resolve, reject });
        this.socket.send(JSON.stringify({ id, method, params, sessionId }));
      });
    } finally {
      clearTimeout(timer);
      this.pending.delete(id);
    }
  }
}

async function chromePath(override) {
  const candidates = override ? [override] : [
    ...[process.env.ProgramFiles, process.env['ProgramFiles(x86)'], process.env.LOCALAPPDATA]
      .filter(Boolean).flatMap((root) => [
        join(root, 'Google', 'Chrome', 'Application', 'chrome.exe'),
        join(root, 'Microsoft', 'Edge', 'Application', 'msedge.exe'),
      ]),
  ];
  for (const path of candidates) {
    try {
      await access(path);
      return path;
    } catch {
      // Try the next installed browser.
    }
  }
  throw new Error('Installed Chrome or Edge required. Pass its executable path with --chrome.');
}

async function openBrowserDebugging(profile, child) {
  const signal = join(profile, 'DevToolsActivePort');
  const deadline = performance.now() + TIMEOUT_MS;
  while (performance.now() < deadline) {
    if (child.exitCode !== null) throw new Error('Chromium exited before opening DevTools');
    const address = await readFile(signal, 'utf8').catch((error) => {
      if (error.code !== 'ENOENT') throw error;
      return '';
    });
    const [port, path] = address.trim().split(/\r?\n/);
    if (/^\d+$/.test(port) && path?.startsWith('/devtools/browser/')) {
      const socket = new WebSocket('ws://127.0.0.1:' + port + path);
      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('Cannot open the loopback DevTools connection')), TIMEOUT_MS);
        socket.addEventListener('open', () => { clearTimeout(timer); resolve(); }, { once: true });
        socket.addEventListener('error', () => {
          clearTimeout(timer);
          reject(new Error('Cannot connect to the loopback DevTools socket'));
        }, { once: true });
      });
      return new DevTools(socket);
    }
    await delay(80);
  }
  throw new Error('Chromium did not open its loopback DevTools port');
}

async function evaluate(browser, session, expression) {
  const result = await browser.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }, session);
  if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
  return result.result.value;
}

function readPage() {
  const mark = (name) => performance.getEntriesByName(name, 'mark').at(-1)?.startTime ?? null;
  const nav = performance.getEntriesByType('navigation')[0];
  return {
    url: location.href,
    error: document.querySelector('#snapshot-error:not([hidden])')?.textContent.trim(),
    ready: mark('browser-screener:results-ready'),
    snapshotReady: mark('browser-screener:snapshot-ready'),
    render: window.__screenerAudit.at(-1),
    rows: Array.from(document.querySelectorAll('#results-body tr[data-ticker]'), (row) => row.dataset.ticker),
    decisionDate: document.querySelector('#decision-date')?.textContent.trim(),
    status: document.querySelector('#result-status')?.textContent.trim(),
    displayedCounts: Object.fromEntries(['evaluated', 'unknown', 'excluded'].map((key) => [
      key, Number(document.querySelector('#' + key + '-count')?.textContent.replace(/,/g, '')),
    ])),
    clientWidth: document.documentElement.clientWidth,
    documentWidth: document.documentElement.scrollWidth,
    navigation: nav && { transferBytes: nav.transferSize, domContentLoadedMs: nav.domContentLoadedEventEnd },
    resources: performance.getEntriesByType('resource').map((entry) => ({
      url: entry.name, encodedBytes: entry.encodedBodySize, decodedBytes: entry.decodedBodySize,
      transferBytes: entry.transferSize,
    })),
  };
}

async function initialPage(browser, session, url) {
  const deadline = performance.now() + TIMEOUT_MS;
  while (performance.now() < deadline) {
    const page = await evaluate(browser, session, '(' + readPage + ')()').catch((error) => {
      if (!/context|__screenerAudit/.test(error.message)) throw error;
      return null;
    });
    if (page?.url === url && page.ready !== null && page.render && page.clientWidth > 0) return page;
    if (page?.url === url && page.error) throw new Error('Browser snapshot error: ' + page.error);
    await delay(25);
  }
  throw new Error('Screener did not render the snapshot at ' + url);
}

function verifyPage(page, mode, allowed, width) {
  assert.equal(page.render.mode, mode);
  assert.equal(page.render.matches, allowed.size, 'Rendered match count differs from snapshot');
  assert.equal(page.render.visible, page.rows.length, 'Visible row count differs from the DOM');
  assert.ok(allowed.size === 0 || page.rows.length > 0, 'Matches exist but no rows are visible');
  assert.equal(new Set(page.rows).size, page.rows.length, 'Duplicate search result rows');
  assert.ok(page.rows.every((ticker) => allowed.has(ticker)), 'A displayed stock is outside the match set');
  assert.ok(page.clientWidth <= width + 1, 'Configured viewport did not apply');
  assert.ok(page.documentWidth <= page.clientWidth + 1, 'Horizontal page overflow at width ' + width);
}

function verifyModeTotals(page, counts) {
  assert.deepEqual(page.displayedCounts,
    { evaluated: counts.match + counts.miss, unknown: counts.unknown, excluded: counts.excluded },
    'Status totals differ from the snapshot');
}

async function changePage(browser, session, { mode, query }) {
  const action = mode
    ? 'document.querySelector("#mode-" + ' + JSON.stringify(mode) + ').click();'
    : 'const input = document.querySelector("#search-input"); input.value = ' + JSON.stringify(query)
      + '; input.dispatchEvent(new InputEvent("input", {bubbles: true}));';
  const expression = 'new Promise((resolve) => {'
    + 'const start = performance.now();'
    + 'document.addEventListener("screener:rendered", () => {'
    + '  const renderMs = performance.now() - start;'
    + '  requestAnimationFrame(() => requestAnimationFrame(() => {'
    + '    const paintMs = performance.now() - start;'
    + '    const page = (' + readPage + ')();'
    + '    resolve({...page, renderMs, paintMs});'
    + '  }));'
    + '}, {once: true});'
    + action + '})';
  return evaluate(browser, session, expression);
}

async function oneRun(browser, url, snapshotUrl, expected, viewport, target, screenshot) {
  const { allowed, counts, date } = expected;
  const { browserContextId } = await browser.send('Target.createBrowserContext');
  try {
    const { targetId } = await browser.send('Target.createTarget', { url: 'about:blank', browserContextId });
    const { sessionId } = await browser.send('Target.attachToTarget', { targetId, flatten: true });
    const command = (name, parameters) => browser.send(name, parameters, sessionId);
    await command('Page.enable');
    await command('Network.enable');
    await command('Network.setCacheDisabled', { cacheDisabled: true });
    await command('Emulation.setDeviceMetricsOverride', viewport);
    if (viewport.mobile) {
      await command('Network.emulateNetworkConditions', MOBILE_NETWORK);
      await command('Emulation.setTouchEmulationEnabled', { enabled: true });
    }
    await command('Page.addScriptToEvaluateOnNewDocument', {
      source: 'window.__screenerAudit = []; document.addEventListener("screener:rendered",'
        + ' (event) => window.__screenerAudit.push(event.detail));',
    });
    const start = performance.now();
    const nav = await command('Page.navigate', { url });
    if (nav.errorText) throw new Error(nav.errorText);
    const initial = await initialPage(browser, sessionId, url);
    const wallMs = performance.now() - start;
    verifyPage(initial, 'off', allowed.off, viewport.width);
    verifyModeTotals(initial, counts.off);
    assert.ok(initial.decisionDate?.includes(date), 'Displayed decision date differs from the snapshot');
    const resource = initial.resources.find((item) => item.url === snapshotUrl.href);
    assert.ok(resource?.decodedBytes > 0, 'No snapshot payload recorded');
    assert.ok(initial.resources.every((item) => new URL(item.url).origin === new URL(url).origin),
      'Screener fetched an asset outside the loopback site');
    if (screenshot) {
      const { data } = await command('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
      await writeFile(screenshot, Buffer.from(data, 'base64'));
    }
    const changes = [];
    for (const mode of ['threshold', 'top100', 'off']) {
      const changed = await changePage(browser, sessionId, { mode });
      verifyPage(changed, mode, allowed[mode], viewport.width);
      verifyModeTotals(changed, counts[mode]);
      changes.push({ action: mode, matches: changed.render.matches, renderMs: changed.renderMs, paintMs: changed.paintMs });
    }
    const ticker = allowed.off.values().next().value;
    if (ticker) {
      const changed = await changePage(browser, sessionId, { query: ticker });
      verifyPage(changed, 'off', new Set([ticker]), viewport.width);
      changes.push({ action: 'search_match', matches: 1, renderMs: changed.renderMs, paintMs: changed.paintMs });
    }
    const noMatch = await changePage(browser, sessionId, { query: '__no_such_stock_49661__' });
    verifyPage(noMatch, 'off', new Set(), viewport.width);
    changes.push({ action: 'search_empty', matches: 0, renderMs: noMatch.renderMs, paintMs: noMatch.paintMs });
    const totalTransferBytes = initial.navigation.transferBytes
      + initial.resources.reduce((total, item) => total + item.transferBytes, 0);
    return { target, initialRenderMs: initial.ready, navigationToObservedMs: wallMs,
      snapshotReadyMs: initial.snapshotReady, snapshotEncodedBytes: resource.encodedBytes,
      snapshotDecodedBytes: resource.decodedBytes, totalTransferBytes,
      renderedCount: initial.rows.length, matchCount: initial.render.matches, decisionDate: initial.decisionDate,
      clientWidth: initial.clientWidth, documentWidth: initial.documentWidth, screenshot, changes };
  } finally {
    await browser.send('Target.disposeBrowserContext', { browserContextId });
  }
}

function metrics(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const percentile = (p) => sorted[Math.ceil(sorted.length * p) - 1];
  return { count: sorted.length, min: sorted[0], p50: percentile(.5), p95: percentile(.95), max: sorted.at(-1) };
}

async function readSnapshot(url) {
  const chunks = await new Promise((resolve, reject) => {
    const request = get(url, { timeout: TIMEOUT_MS, headers: { 'Accept-Encoding': 'identity' } }, (response) => {
      if (response.statusCode !== 200) {
        response.resume();
        reject(new Error('Cannot read the benchmark snapshot: ' + response.statusCode));
        return;
      }
      const body = [];
      response.on('data', (chunk) => body.push(chunk));
      response.on('error', reject);
      response.on('end', () => resolve(body));
    });
    request.on('timeout', () => request.destroy(new Error('Timed out reading the benchmark snapshot')));
    request.on('error', reject);
  });
  return JSON.parse(Buffer.concat(chunks));
}

async function main() {
  const { values } = parseArgs({ options: {
    url: { type: 'string', default: 'http://127.0.0.1:8765/' },
    runs: { type: 'string', default: '3' },
    chrome: { type: 'string' },
    'screenshots-dir': { type: 'string' },
  } });
  const url = new URL(values.url);
  assert.ok(url.protocol === 'http:' && ['127.0.0.1', 'localhost'].includes(url.hostname)
    && !url.username && !url.password, 'The benchmark only accepts a loopback HTTP URL');
  const runs = Number(values.runs);
  assert.ok(Number.isInteger(runs) && runs >= 1 && runs <= 12, '--runs must be an integer from 1 to 12');
  const binary = await chromePath(values.chrome);
  const snapshotUrl = new URL('./snapshot.json', url);
  const snapshot = await readSnapshot(snapshotUrl);
  assert.equal(snapshot.schema_version, 1);
  assert.ok(snapshot.rows.length && new Set(snapshot.rows.map((row) => row.ticker)).size === snapshot.rows.length,
    'The snapshot must contain unique stock codes');
  const allowed = Object.fromEntries(MODES.map((mode) => [mode,
    new Set(snapshot.rows.filter((row) => row.states[mode] === 'match').map((row) => row.ticker))]));
  const counts = Object.fromEntries(MODES.map((mode) => [mode, Object.fromEntries(
    ['match', 'miss', 'unknown', 'excluded'].map((state) => [state,
      snapshot.rows.filter((row) => row.states[mode] === state).length]),
  )]));
  const screenshotDir = values['screenshots-dir'] && resolve(values['screenshots-dir']);
  if (screenshotDir) await mkdir(screenshotDir, { recursive: true });

  const temporaryRoot = await realpath(tmpdir());
  const profile = await mkdtemp(join(temporaryRoot, 'stock-screener-qa-'));
  const child = spawn(binary, [
    '--headless=new', '--remote-debugging-port=0', '--remote-debugging-address=127.0.0.1',
    '--no-first-run', '--no-default-browser-check', '--disable-background-networking',
    '--proxy-server=http://127.0.0.1:1', '--proxy-bypass-list=localhost;127.0.0.1',
    '--user-data-dir=' + profile, 'about:blank',
  ], { windowsHide: true, stdio: 'ignore' });
  let browser;
  const started = once(child, 'spawn');
  try {
    await started;
    browser = await openBrowserDebugging(profile, child);
    const version = await browser.send('Browser.getVersion');
    const results = {};
    for (const [target, viewport] of Object.entries(TARGETS)) {
      const trials = [];
      for (let i = 0; i < runs; i++) {
        const file = screenshotDir && i === 0 ? join(screenshotDir, target + '.png') : null;
        trials.push(await oneRun(browser, url.href, snapshotUrl,
          { allowed, counts, date: snapshot.decision_date }, viewport, target, file));
      }
      const initial = metrics(trials.map((trial) => trial.initialRenderMs));
      const actionTimings = trials.flatMap((trial) => trial.changes);
      const changes = metrics(actionTimings.map((change) => change.paintMs));
      const actions = new Set(actionTimings.map((change) => change.action));
      results[target] = { viewport, network: viewport.mobile ? MOBILE_NETWORK : null,
        initialRenderMs: initial, filterToPaintMs: changes,
        actionToPaintMs: Object.fromEntries([...actions].map((action) => [
          action, metrics(actionTimings.filter((timing) => timing.action === action).map((timing) => timing.paintMs)),
        ])),
        initialP95Within2Seconds: initial.p95 <= 2000, changeP95Within200Ms: changes.p95 <= 200, trials };
    }
    console.log(JSON.stringify({
      url: url.href, browser: version.product, browserExecutable: binary, runsPerTarget: runs,
      snapshot: { date: snapshot.decision_date, rows: snapshot.rows.length,
        matchCounts: Object.fromEntries(MODES.map((mode) => [mode, allowed[mode].size])), counts },
      method: { cacheDisabled: true, browserContextPerNavigation: true, cpuThrottling: 'off',
        initialRender: 'Browser navigation start to first result render mark',
        filter: 'From control event to two animation frames after the result render event',
        percentiles: 'Nearest-rank' },
      results,
    }, null, 2));
  } finally {
    if (browser) await browser.send('Browser.close').catch(() => {});
    if (child.exitCode === null) {
      await Promise.race([once(child, 'exit'), delay(2_000)]);
      if (child.exitCode === null) child.kill();
    }
    const checked = await realpath(profile);
    assert.equal(dirname(checked), temporaryRoot);
    assert.ok(basename(checked).startsWith('stock-screener-qa-'));
    await rm(checked, { recursive: true, maxRetries: 6, retryDelay: 100 });
  }
}

main().catch((error) => {
  console.error(error.stack || error.message);
  if (error.cause) console.error(error.cause);
  process.exitCode = 1;
});
