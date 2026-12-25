// Shared Playwright route harness for /next DOM test scripts.
// Loads the rendered shell in headless Chromium and serves static files and
// fixtures from the repo through page.route; no server, network or production data.
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require(process.env.TOKENFOLD_PLAYWRIGHT || 'playwright');

const ROOT = path.resolve(__dirname, '..', '..');
const ORIGIN = 'http://tokenfold.test';
const HTML = fs.readFileSync(process.env.TOKENFOLD_HTML_NEXT, 'utf8');
// The page's real Content-Security-Policy, so a check fails on a violation
// (Chromium logs each one as a console error).
const CSP = process.env.TOKENFOLD_CSP_NEXT || '';
const FIXTURES = path.join(ROOT, 'static', 'next', 'fixtures');

function createRunner() {
  const failures = [];
  async function check(name, action) {
    try { await action(); console.log('ok - ' + name); }
    catch (error) { failures.push(name + ': ' + error.message); console.log('FAIL - ' + name + '\n  ' + error.message); }
  }
  function finish() {
    if (failures.length) {
      console.error(`\n${failures.length} failure(s):\n` + failures.join('\n'));
      process.exit(1);
    }
  }
  return {check, failures, finish};
}

async function open(browser, {
  viewport, url, api404 = false, fixtureOverride = null, ledger = null,
  delays = {}, hasTouch = false, isMobile = false,
}) {
  const context = await browser.newContext({viewport, timezoneId: 'America/Chicago', hasTouch, isMobile});
  const page = await context.newPage();
  const errors = [];
  const requests = [];
  const fixtures = [];
  const apis = [];
  page.on('request', r => requests.push(new URL(r.url()).pathname));
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  page.on('console', m => {
    // A real-mode 404 is the browser's own network log line; anything else is a bug.
    if (m.type() === 'error' && !(api404 && /status of 404/.test(m.text()))) errors.push(m.text());
  });
  const override = fixtureOverride || (ledger ? (name, body) => (name === 'ledger' ? ledger(body) : null) : null);
  await page.route('**/*', async route => {
    const u = new URL(route.request().url());
    if (u.origin !== ORIGIN) return route.fulfill({status: 204, body: ''});
    if (u.pathname === '/next') return route.fulfill({contentType: 'text/html', body: HTML, headers: CSP ? {'Content-Security-Policy': CSP} : {}});
    // The shell serves static/next under /static/next-<version>/ (cache busting).
    const pathname = u.pathname.replace(/^\/static\/next-[0-9a-f]+\//, '/static/next/');
    const fixture = pathname.match(/^\/static\/next\/fixtures\/(.+)\.json$/);
    if (fixture) fixtures.push(fixture[1]);
    if (fixture && delays[fixture[1]]) await new Promise(r => setTimeout(r, delays[fixture[1]]));
    if (fixture && override) {
      const fixturePath = path.join(FIXTURES, fixture[1] + '.json');
      if (fs.existsSync(fixturePath)) {
        const body = override(fixture[1], JSON.parse(fs.readFileSync(fixturePath, 'utf8')));
        if (body) return route.fulfill({json: body});
      }
    }
    if (pathname.startsWith('/static/')) return route.fulfill({path: path.join(ROOT, pathname)});
    if (u.pathname.startsWith('/api/')) apis.push(u.pathname + u.search);
    if (u.pathname.startsWith('/api/') && api404) return route.fulfill({status: 404, json: {detail: 'Not Found'}});
    return route.fulfill({status: 404, body: ''});
  });
  await page.goto(ORIGIN + url);
  return {page, errors, context, requests, fixtures, apis};
}

const text = (page, sel) => page.locator(sel).first().innerText();
const sideways = page => page.evaluate(() => document.documentElement.scrollWidth > innerWidth);

module.exports = {ROOT, ORIGIN, CSP, FIXTURES, chromium, createRunner, open, text, sideways};
