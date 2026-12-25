// Browser checks for /next. Loads the rendered shell in headless Chromium;
// page.route serves static files from the repo, so ?mock=1 reads the
// committed fixtures. No server, network or production data.
const assert = require('node:assert/strict');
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
const failures = [];
async function check(name, action) {
  try { await action(); console.log('ok - ' + name); }
  catch (error) { failures.push(name + ': ' + error.message); console.log('FAIL - ' + name + '\n  ' + error.message); }
}

async function open(browser, {viewport, url, api404 = false, fixtureOverride = null, hasTouch = false, isMobile = false}) {
  const context = await browser.newContext({viewport, timezoneId: 'America/Chicago', hasTouch, isMobile});
  const page = await context.newPage();
  const errors = [];
  const requests = [];
  page.on('request', r => requests.push(new URL(r.url()).pathname));
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));
  page.on('console', m => {
    // A real-mode 404 is the browser's own network log line; anything else is a bug.
    if (m.type() === 'error' && !(api404 && /status of 404/.test(m.text()))) errors.push(m.text());
  });
  await page.route('**/*', route => {
    const u = new URL(route.request().url());
    if (u.origin !== ORIGIN) return route.fulfill({status: 204, body: ''});
    if (u.pathname === '/next') return route.fulfill({contentType: 'text/html', body: HTML, headers: CSP ? {'Content-Security-Policy': CSP} : {}});
    // The shell serves static/next under /static/next-<version>/ (cache busting).
    const pathname = u.pathname.replace(/^\/static\/next-[0-9a-f]+\//, '/static/next/');
    const fixture = pathname.match(/^\/static\/next\/fixtures\/(.+)\.json$/);
    if (fixture && fixtureOverride) {
      const body = fixtureOverride(fixture[1], JSON.parse(fs.readFileSync(path.join(FIXTURES, fixture[1] + '.json'), 'utf8')));
      if (body) return route.fulfill({json: body});
    }
    if (pathname.startsWith('/static/')) return route.fulfill({path: path.join(ROOT, pathname)});
    if (u.pathname.startsWith('/api/') && api404) return route.fulfill({status: 404, json: {detail: 'Not Found'}});
    return route.fulfill({status: 404, body: ''});
  });
  await page.goto(ORIGIN + url);
  return {page, errors, context, requests};
}

const text = (page, sel) => page.locator(sel).first().innerText();

(async () => {
  const browser = await chromium.launch();
  try {
    await check('desktop mock: every Runway region renders from fixtures', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#runway'});
      await page.waitForSelector('.p-exchange .ex-v');
      assert.match(await text(page, '.lb-wait'), /2/);
      assert.match(await text(page, '.p-hero .verdict-word'), /^TIGHT$/i);
      assert.match(await text(page, '.p-hero .hero-v'), /^92%$/);
      assert.equal(await page.locator('.p-chart canvas').count() > 0, true);
      // All windows, the hero too, under one heading per provider in a fixed order.
      assert.equal(await page.locator('.p-rail .rw').count(), 7);
      assert.deepEqual(await page.locator('.p-rail .rw-grp-h').allTextContents(), ['Claude', 'Codex', 'OpenCode Go']);
      assert.deepEqual(await page.locator('.p-rail .rw').evaluateAll((els) => els.map((e) => e.dataset.window)),
        ['claude:five_hour', 'claude:seven_day', 'claude:scoped:fable', 'codex:primary',
          'opencode-go:five_hour', 'opencode-go:weekly', 'opencode-go:monthly']);
      assert.match(await text(page, '.p-rail .rw[data-window="claude:seven_day"]'), /main/i);
      assert.equal(await page.locator('.p-rail .rw[data-window="claude:seven_day"] .rw-pick').count(), 0);
      assert.match(await text(page, '.p-now .grp[data-state="waiting"] .grp-head'), /Waiting on you · 2/i);
      assert.equal(await page.locator('.p-now .row').count(), 8);
      assert.match(await text(page, '.p-now .row'), /laptop/);
      assert.match(await text(page, '.p-today .today-v'), /\$412/);
      assert.match(await text(page, '.p-exchange .ex-v'), /\$2,440/);
      assert.equal(await page.title(), '92% 7d · 2 waiting · Tokenfold');
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
      assert.equal(overflow, false, 'page scrolls sideways');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('phone mock: hero, Now, other windows, chart, Today, Exchange rate in that order', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 390, height: 844}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-exchange .ex-v');
      const tops = await page.evaluate(() => ['hero', 'now', 'rail', 'chart', 'today', 'exchange']
        .map(id => document.querySelector(`[data-panel="${id}"]`).getBoundingClientRect().top));
      assert.deepEqual([...tops].sort((a, b) => a - b), tops);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('scope switch: Work shows the billing meter against the budget', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1024, height: 768}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-hero .verdict-word');
      await page.click('[data-scope="enterprise"]');
      await page.waitForFunction(() => /Billing meter/i.test(document.querySelector('#hero-k').textContent));
      assert.match(await text(page, '.p-hero .verdict-word'), /over budget pace/i);
      assert.match(await page.evaluate(() => location.search), /scope=enterprise/);
      // No quota windows and no exchange rate in work: those panels hide, the hero says why.
      assert.match(await text(page, '.p-hero .short'), /billing meter is the limit/i);
      assert.equal(await page.locator('[data-panel="rail"]').isHidden(), true);
      assert.equal(await page.locator('[data-panel="exchange"]').isHidden(), true);
      // Now takes the rail's place beside the hero: no empty grid cell.
      const box = (id) => page.evaluate((id) => {
        const r = document.querySelector(`[data-panel="${id}"]`).getBoundingClientRect();
        return {top: r.top, left: r.left, right: r.right};
      }, id);
      const hero = await box('hero'), now = await box('now');
      assert.equal(now.top, hero.top, 'Now is not beside the hero');
      assert.ok(now.left > hero.right, 'Now is not right of the hero');
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
      // Back to personal: both panels return.
      await page.click('button[data-scope="personal"]');
      await page.waitForSelector('[data-panel="rail"]:not([hidden]) .rw');
      assert.equal(await page.locator('[data-panel="exchange"]').isHidden(), false);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('pin: a click on another window makes it the hero; the browser keeps it; Back to auto clears it', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#runway'});
      await page.waitForSelector('.p-rail .rw');
      assert.match(await text(page, '#hero-k'), /binding window/i);
      assert.equal(await page.locator('.p-hero .hero-auto').isHidden(), true);
      // A click on the bar, not the name: the whole row pins.
      const bar = page.locator('.p-rail .rw[data-window="opencode-go:monthly"] .rw-bar');
      await bar.scrollIntoViewIfNeeded();
      const bb = await bar.boundingBox();
      await page.mouse.click(bb.x + bb.width / 2, bb.y + bb.height / 2);
      await page.waitForFunction(() => /OpenCode Go/.test(document.querySelector('.p-hero .hero-k b').textContent));
      // Focus moves to the hero heading (kicker and window name), not to the body.
      assert.equal(await page.evaluate(() => document.activeElement.className), 'hero-k');
      assert.match(await text(page, '#hero-k'), /pinned window/i);
      assert.match(await text(page, '.p-hero .hero-v'), /^38%$/);
      assert.equal(await page.evaluate(() => localStorage.getItem('tf_hero_window')), 'opencode-go:monthly');
      // The pinned window keeps its place, marked Main; the automatic pick is marked Auto.
      assert.match(await text(page, '.p-rail .rw[data-window="opencode-go:monthly"]'), /main/i);
      assert.equal(await page.locator('.p-rail .rw[data-window="opencode-go:monthly"] .rw-pick').count(), 0);
      assert.equal(await page.locator('.p-rail .rw').count(), 7);
      assert.match(await text(page, '.p-rail .rw[data-window="claude:seven_day"]'), /auto/i);
      assert.equal(await page.getAttribute('.p-rail .rw[data-window="claude:seven_day"] .rw-pick', 'aria-label'), 'Claude · 7-day, auto pick');
      // Short windows reset too soon to be the hero: not pickable.
      assert.equal(await page.locator('.p-rail .rw[data-window="claude:five_hour"] .rw-pick').count(), 0);
      // The live session split belongs to the automatic window only.
      assert.equal(await page.locator('.p-hero .burn-list').count(), 0);
      await page.reload();
      await page.waitForFunction(() => /OpenCode Go/.test(document.querySelector('.p-hero .hero-k b').textContent));
      await page.click('.p-hero .hero-auto');
      await page.waitForFunction(() => /binding window/i.test(document.querySelector('#hero-k').textContent));
      assert.match(await text(page, '.p-hero .hero-k b'), /7-day/);
      assert.equal(await page.evaluate(() => localStorage.getItem('tf_hero_window')), null);
      assert.equal(await page.evaluate(() => document.activeElement.className), 'hero-k');
      // A click on the auto pick's row goes back to auto, it does not pin it.
      await page.click('.p-rail .rw[data-window="opencode-go:weekly"] .rw-pick');
      await page.waitForFunction(() => /pinned window/i.test(document.querySelector('#hero-k').textContent));
      await page.click('.p-rail .rw[data-window="claude:seven_day"] .rw-pick');
      await page.waitForFunction(() => /binding window/i.test(document.querySelector('#hero-k').textContent));
      assert.equal(await page.evaluate(() => localStorage.getItem('tf_hero_window')), null);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('Antigravity groups show percents; only Gemini shows calibrated capacity', async () => {
      const gemini = 'antigravity-gemini', thirdParty = 'antigravity-claude-gpt';
      const groups = [[gemini, 'Antigravity Gemini'], [thirdParty, 'Antigravity Claude/GPT']];
      const addAntigravity = (name, body) => {
        if (name !== 'runway') return null;
        const windows = groups.flatMap(([provider, label]) => ['five_hour', 'seven_day'].map((key, index) => {
          const capacity = provider === gemini ? (index ? 105 : 30) : null;
          const baseline = body.windows.find((w) => w.id === `claude:${key}`);
          return { ...baseline, provider, key, id: `${provider}:${key}`, pct: index ? 42 : 17,
            label: `${label} · ${index ? '7-day' : '5-hour'}`, usd_spent: null,
            usd_per_point: capacity === null ? null : capacity / 100,
            usd_left: capacity === null ? null : capacity * (index ? .58 : .83),
            implied_window_usd: capacity };
        }));
        return { ...body, windows: [...body.windows, ...windows] };
      };
      const {page, errors, context} = await open(browser, {viewport: {width: 390, height: 844},
        url: '/next?mock=1&scope=personal#runway', fixtureOverride: addAntigravity});
      try {
        const geminiGroup = page.locator('.p-rail .rw-grp').filter({has: page.getByRole('heading', {name: 'Antigravity Gemini', exact: true})});
        const thirdGroup = page.locator('.p-rail .rw-grp').filter({has: page.getByRole('heading', {name: 'Antigravity Claude/GPT', exact: true})});
        await page.waitForSelector(`.rw[data-window="${thirdParty}:seven_day"]`);
        assert.equal(await geminiGroup.locator('.rw').count(), 2);
        assert.equal(await thirdGroup.locator('.rw').count(), 2);
        assert.match(await geminiGroup.locator(`[data-window="${gemini}:five_hour"]`).innerText(), /17%[\s\S]*\$30\.00 capacity/);
        assert.match(await geminiGroup.locator(`[data-window="${gemini}:seven_day"]`).innerText(), /42%[\s\S]*\$105 capacity/);
        assert.doesNotMatch(await thirdGroup.innerText(), /\$|capacity/i);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
        await thirdGroup.locator(`[data-window="${thirdParty}:seven_day"] .rw-pick`).click();
        assert.match(await text(page, '.p-hero .hero-k b'), /Antigravity Claude\/GPT/);
        assert.match(await text(page, '.p-hero .hero-v'), /42%/);
        assert.doesNotMatch(await text(page, '.p-hero'), /\$|Dollars|per point/i);
        assert.equal(await page.evaluate(() => localStorage.getItem('tf_hero_window')), `${thirdParty}:seven_day`);
        assert.deepEqual(errors, []);
      } finally {
        await context.close();
      }
    });

    await check('pin: a pinned window that is gone falls back to the automatic pick', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#runway'});
      await page.evaluate(() => localStorage.setItem('tf_hero_window', 'codex:gone'));
      await page.reload();
      await page.waitForSelector('.p-hero .verdict-word');
      assert.match(await text(page, '#hero-k'), /binding window/i);
      assert.match(await text(page, '.p-hero .hero-k b'), /7-day/);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('pin: the work scope ignores a personal pin', async () => {
      // A work runway can carry provider windows too (provider_usage_block).
      const addCodex = (name, body) => (name === 'runway-work'
        ? {...body, windows: [...body.windows, {...body.windows[0], id: 'codex:primary', provider: 'codex', key: 'primary', kind: 'long', label: 'Codex · Weekly'}]}
        : null);
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#runway', fixtureOverride: addCodex});
      await page.evaluate(() => localStorage.setItem('tf_hero_window', 'codex:primary'));
      await page.reload();
      await page.waitForFunction(() => /pinned window/i.test(document.querySelector('#hero-k').textContent));
      await page.click('[data-scope="enterprise"]');
      await page.waitForFunction(() => /Billing meter/i.test(document.querySelector('#hero-k').textContent));
      assert.equal(await page.locator('.p-hero .hero-auto').isHidden(), true);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('pin selectors: heroId, isPinned, allWindows, loadPin; trajectoryFor matches the window id', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1280, height: 900}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-hero .verdict-word');
      const r = await page.evaluate(async () => {
        const base = document.body.dataset.static;
        const sel = await import(`${base}/js/select.js`);
        const pin = await import(`${base}/js/pin.js`);
        const {trajectoryFor} = await import(`${base}/js/panels/trajectory.js`);
        const runway = {scope: 'personal', binding: 'claude:seven_day', windows: [
          {id: 'claude:seven_day', kind: 'long', window_start: 0, resets_at: 100},
          {id: 'claude:scoped:fable', kind: 'long', window_start: 0, resets_at: 100},
          {id: 'antigravity-gemini:seven_day', provider: 'antigravity-gemini', kind: 'long', window_start: 0, resets_at: 100},
          {id: 'claude:five_hour', kind: 'short'}]};
        const mixed = [
          {id: 'zed:a', provider: 'zed', kind: 'long', window_s: 7, label: 'Zed · A'},
          {id: 'opencode-go:monthly', provider: 'opencode-go', kind: 'long', window_s: 30, label: 'OpenCode Go · Monthly'},
          {id: 'codex:primary', provider: 'codex', kind: 'long', window_s: 7, label: 'Codex · Weekly'},
          {id: 'claude:seven_day', provider: 'claude', kind: 'long', window_s: 7, label: 'Claude · 7-day'},
          {id: 'claude:five_hour', provider: 'claude', kind: 'short', window_s: 5, label: 'Claude · 5-hour'},
          {id: 'claude:scoped:fable', provider: 'claude', kind: 'long', window_s: 7, label: 'Claude · Fable 7-day'},
          {id: 'opencode-go:weekly', provider: 'opencode-go', kind: 'long', window_s: 7, label: 'OpenCode Go · Weekly'}];
        const mem = (v) => ({getItem: () => v, setItem() { throw new Error('off'); }, removeItem() {}});
        return {
          pinned: sel.heroId(runway, 'claude:scoped:fable'),
          // An agy window never binds, but a pin still selects it.
          agyPin: sel.heroId(runway, 'antigravity-gemini:seven_day'),
          gone: sel.heroId(runway, 'codex:gone'),
          short: sel.heroId(runway, 'claude:five_hour'),
          work: sel.heroId({...runway, scope: 'enterprise'}, 'claude:scoped:fable'),
          isPinned: [sel.isPinned(runway, 'claude:scoped:fable'), sel.isPinned(runway, 'codex:gone'), sel.isPinned(runway, null)],
          // Same order for any input order: provider, kind, length, label.
          all: [mixed, mixed.slice().reverse()].map((ws) => sel.allWindows({windows: ws}).map((w) => w.id)),
          groups: sel.windowsByProvider({windows: mixed}).map((g) => `${g.provider}:${g.windows.length}`),
          load: [pin.loadPin(mem('codex:primary')), pin.loadPin(mem('<img src=x>')), pin.loadPin(mem(null)),
            pin.loadPin({getItem() { throw new Error('off'); }})],
          trajOther: trajectoryFor({window: 'claude:seven_day', start: 0, end: 100}, runway.windows[1]),
          trajSame: Boolean(trajectoryFor({window: 'claude:scoped:fable', start: 0, end: 100}, runway.windows[1])),
          trajNoId: Boolean(trajectoryFor({start: 0, end: 100}, runway.windows[1])),
        };
      });
      assert.equal(r.pinned, 'claude:scoped:fable');
      assert.equal(r.agyPin, 'antigravity-gemini:seven_day');
      assert.equal(r.gone, 'claude:seven_day');
      assert.equal(r.short, 'claude:seven_day');
      assert.equal(r.work, 'claude:seven_day');
      assert.deepEqual(r.isPinned, [true, false, false]);
      assert.deepEqual(r.all, [['claude:five_hour', 'claude:seven_day', 'claude:scoped:fable', 'codex:primary', 'opencode-go:weekly', 'opencode-go:monthly', 'zed:a'], ['claude:five_hour', 'claude:seven_day', 'claude:scoped:fable', 'codex:primary', 'opencode-go:weekly', 'opencode-go:monthly', 'zed:a']]);
      assert.deepEqual(r.groups, ['claude:3', 'codex:1', 'opencode-go:2', 'zed:1']);
      assert.deepEqual(r.load, ['codex:primary', null, null, null]);
      assert.equal(r.trajOther, null);
      assert.equal(r.trajSame, true);
      assert.equal(r.trajNoId, true);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('live bar: fits at 1440, 1024, 800 and 390 with no sideways scroll; the clock and data age stay in view above 700 px', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-hero .verdict-word');
      for (const width of [1440, 1024, 800, 390]) {
        await page.setViewportSize({width, height: 900});
        const bar = await page.evaluate(() => {
          const el = document.getElementById('livebar');
          const shown = (sel) => {
            const r = el.querySelector(sel).getBoundingClientRect();
            return r.width > 0 && r.right <= el.getBoundingClientRect().right + 0.5;
          };
          return {over: el.scrollWidth - el.clientWidth, clock: shown('.lb-clock'), age: shown('.lb-age')};
        });
        assert.equal(bar.over, 0, `live bar scrolls at ${width}`);
        if (width > 700) assert.ok(bar.clock && bar.age, `clock or data age hidden at ${width}`);
      }
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('real mode without endpoints: each panel says unavailable, the page stays up', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?scope=personal', api404: true});
      await page.waitForFunction(() => document.querySelectorAll('.p-state').length >= 6);
      for (const id of ['hero', 'now', 'rail', 'chart', 'today', 'exchange']) {
        assert.match(await text(page, `[data-panel="${id}"] .p-state`), /unavailable/i, id);
      }
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('views: tabs switch to Ledger and back', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-hero .verdict-word');
      await page.click('[data-view-link="ledger"]');
      await page.waitForSelector('[data-panel="ledger-stats"]');
      assert.equal(await page.getAttribute('[data-view-link="ledger"]', 'aria-current'), 'page');
      assert.equal(await page.locator('[data-panel="hero"]').count(), 0);
      await page.click('[data-view-link="runway"]');
      await page.waitForSelector('[data-panel="hero"] .verdict-word');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('a new waiting session is announced and flashes', async () => {
      let calls = 0;
      const override = (name, body) => {
        if (name !== 'now') return null;
        calls += 1;
        if (calls < 2) return body;
        const sessions = body.sessions.map(s => (s.id === 's-c388' ? {...s, state: 'waiting', waiting_reason: 'permission', state_since: body.generated_at} : s));
        return {...body, sessions, live: {...body.live, waiting: 3, working: 4}};
      };
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal', fixtureOverride: override});
      await page.waitForSelector('.p-now .row');
      await page.waitForFunction(() => /devbox · api-server is waiting on you: needs permission/.test(document.getElementById('announce').textContent), null, {timeout: 12000});
      assert.equal(await page.locator('.p-now .row.flash[data-id="s-c388"]').count(), 1);
      assert.match(await page.title(), /3 waiting/);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('exchange: per-token weights against the main family', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-exchange .fam li[data-key="sonnet"] .fper');
      assert.equal(await text(page, '.p-exchange .fam li[data-key="sonnet"] .fper'), 'Per token vs Opus: 7-day ≈0.60× · 5-hour ≈0.67×');
      assert.equal(await text(page, '.p-exchange .fam li[data-key="fable"] .fper'), 'Per token vs Opus: 7-day ≈4.40×');
      assert.match(await page.locator('.p-exchange .fam li[data-key="sonnet"] .fper').getAttribute('title'), /7-day: 0\.47 to 0\.67/);
      for (const fam of ['opus', 'haiku']) {
        assert.equal(await page.locator(`.p-exchange .fam li[data-key="${fam}"] .fper`).count(), 0, fam);
      }
      // The line sits under the name, not in the value column.
      const box = await page.locator('.p-exchange .fam li[data-key="sonnet"] .fper').boundingBox();
      const name = await page.locator('.p-exchange .fam li[data-key="sonnet"] .fn').boundingBox();
      assert.ok(Math.abs(box.x - name.x) < 1 && box.y > name.y, JSON.stringify({box, name}));
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('exchange: peak hours use the server threshold', async () => {
      const flat = (min) => (name, body) => {
        if (name !== 'limit-rate') return null;
        return {...body, peak: {...body.peak, min_factor: min, hours: body.peak.hours.map(c => ({...c, factor: 1.12}))}};
      };
      for (const [min, want] of [[1.15, 0], [1.1, 24]]) {
        const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal', fixtureOverride: flat(min)});
        await page.waitForSelector('.p-exchange .hours i');
        assert.equal(await page.locator('.p-exchange .hours i.pk').count(), want, `min_factor ${min}`);
        assert.deepEqual(errors, []);
        await context.close();
      }
    });

    await check('the page runs under its Content-Security-Policy', async () => {
      assert.match(CSP, /default-src 'self'/, 'TOKENFOLD_CSP_NEXT is set');
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('[data-panel="hero"] .verdict-word');
      // An inline style is refused, so the policy is in force.
      const applied = await page.evaluate(() => {
        const s = document.createElement('style');
        s.textContent = 'body { outline: 7px solid red; }';
        document.head.append(s);
        return getComputedStyle(document.body).outlineWidth;
      });
      assert.notEqual(applied, '7px', 'inline style was applied');
      assert.ok(errors.some(e => /Content Security Policy/i.test(e)), 'the refusal is logged');
      await context.close();
    });

    // ---------------------------------------------------------- Runway polish
    // A too-early binding window: the server has no forecast yet.
    const tooEarly = (name, body) => {
      if (name === 'runway-trajectory') {
        const t = body.points.at(-1)[0];
        return {...body, points: [[t - 6 * 3600, 0], [t - 3 * 3600, 5], [t, 11]], start: t - 6 * 3600};
      }
      if (name !== 'runway') return null;
      const windows = body.windows.map(w => (w.id !== body.binding ? w : {
        ...w, pct: 11, verdict: 'too_early', tight_epoch: null,
        window_start: body.generated_at - 6 * 3600, resets_at: body.generated_at + 162 * 3600,
        pace: {...w.pace, pace_state: 'too_early', expected_pct: 3.6, projected_pct: null, reaches_100_epoch: null, elapsed_fraction: 0.036},
      }));
      return {...body, windows};
    };
    const midWindow = (name, body) => {
      if (name !== 'runway') return null;
      const windows = body.windows.map(w => (w.id !== body.binding ? w : {...w, pace: {...w.pace, elapsed_fraction: 0.5}}));
      return {...body, windows};
    };
    const noSessions = (name, body) => (name === 'now'
      ? {...body, sessions: [], live: {...body.live, working: 0, waiting: 0, subagents: 0}} : null);
    const both = (...fns) => (name, body) => fns.reduce((b, fn) => fn(name, b) || b, body);

    await check('too early: pace shows elapsed time and even pace, no over/under figure', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal', fixtureOverride: tooEarly});
      await page.waitForFunction(() => /too early/i.test(document.querySelector('.p-hero .verdict-word').textContent));
      const pace = await text(page, '.p-hero .facts > div:first-child');
      assert.match(pace, /6 h .*into the window/);
      assert.match(pace, /even pace 4%/);
      assert.doesNotMatch(pace, /over|under|pts/);
      assert.deepEqual(errors, []);
      await context.close();
    });

    // An old quota reading: the server cannot prove the window start, so it
    // sends none. Early in a window the forecast can be far over 100%.
    const oldReading = (name, body) => {
      if (name !== 'runway') return null;
      const now = body.generated_at;
      const windows = body.windows.map(w => (w.id !== body.binding ? w : {...w,
        pct: 9, window_start: null, resets_at: now + 6.5 * 86400, tight_epoch: null, verdict: 'runs_out',
        pace: {pace_state: 'above', expected_pct: 7, projected_pct: 211.4, reaches_100_epoch: now + 3.3 * 86400, elapsed_fraction: 0.071}}));
      return {...body, windows};
    };

    await check('runs out days ahead: the hero and other windows name the day; the chart has no unknown start', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#runway', fixtureOverride: oldReading});
      await page.waitForFunction(() => /runs out/i.test(document.querySelector('.p-hero .verdict-word').textContent));
      assert.match(await text(page, '.p-hero .verdict-word'), /^Runs out (Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d/i);
      await page.waitForFunction(() => document.querySelector('.p-chart .chart-sub').textContent.trim() !== '');
      const sub = await text(page, '.p-chart .chart-sub');
      assert.doesNotMatch(sub, /—/, 'no dash for an unknown start');
      assert.match(sub, /^Resets (Mon|Tue|Wed|Thu|Fri|Sat|Sun) /);
      assert.doesNotMatch(await text(page, '.p-chart .legend'), /Even pace/, 'no even-pace line without a known start');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('burn: the meter rate is labelled as such; sessions split it when they exist', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-hero .burn-list li');
      assert.match(await text(page, '.p-hero .burn-head'), /Meter rate, last hour\s*\+0\.80%\/h/i);
      assert.equal(await page.locator('.p-hero .burnbar').count(), 1);
      assert.equal(await page.locator('.p-hero .burn-list li').count(), 3);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('burn: without live sessions the hero says so plainly and shows no empty bar', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 390, height: 844}, url: '/next?mock=1&scope=personal', fixtureOverride: noSessions});
      await page.waitForSelector('.p-hero .burn-none');
      assert.equal(await text(page, '.p-hero .burn-none'), 'No live session data. Agents report live state through the notify hooks.');
      assert.equal(await page.locator('.p-hero .burnbar').count(), 0);
      assert.equal(await page.title(), '92% 7d · 0 waiting · Tokenfold');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('chart: trajectory points of another window are not drawn', async () => {
      // The previous 7-day window: the binding window changed, the refetch has not answered.
      const WEEK = 7 * 86400;
      const previous = (name, body) => (name === 'runway-trajectory'
        ? {...body, start: body.start - WEEK, end: body.end - WEEK, points: body.points.map(([t, v]) => [t - WEEK, v])} : null);
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal', fixtureOverride: previous});
      await page.waitForSelector('.p-chart canvas');
      await page.waitForTimeout(500);
      const r = await page.evaluate(async () => {
        const {trajectoryFor} = await import(`${document.body.dataset.static}/js/panels/trajectory.js`);
        const w = {window_start: 1000000, resets_at: 1604800};
        const t = (start, end) => ({points: [[1000100, 5]], resets: [], start, end});
        return {
          same: Boolean(trajectoryFor(t(1000000, 1604800), w)),
          jitter: Boolean(trajectoryFor(t(1000030, 1604810), w)),
          previous: Boolean(trajectoryFor(t(1000000 - 604800, 1000000), w)),
          otherStart: Boolean(trajectoryFor(t(1000000 - 18000, 1604800), w)),
          unknownStart: Boolean(trajectoryFor(t(null, 1604800), {...w, window_start: null})),
          none: trajectoryFor(null, w),
          readout: document.querySelector('.p-chart .readout').textContent,
          empty: document.querySelector('.p-chart .chart-empty').textContent,
        };
      });
      assert.deepEqual([r.same, r.jitter, r.previous, r.otherStart, r.unknownStart, r.none], [true, true, false, false, true, null]);
      assert.doesNotMatch(r.empty, /no reading history/, 'a mismatched answer counts as an empty history');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('chart range: late or early in a window opens on the last 24 h; the pick holds', async () => {
      const pressed = (page) => page.getAttribute('.p-chart .zoom [aria-pressed="true"]', 'data-value');
      for (const [override, want] of [[null, 'day'], [tooEarly, 'day'], [midWindow, 'window']]) {
        const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal', fixtureOverride: override});
        await page.waitForSelector('.p-chart canvas');
        await page.waitForFunction(() => document.querySelector('.p-chart .readout').textContent.length > 0);
        assert.equal(await pressed(page), want, `default for ${override ? override.name : 'late window'}`);
        if (override === tooEarly) assert.match(await text(page, '.p-chart .chart-empty'), /limit \(100%\) is above/i);
        const other = want === 'day' ? 'window' : 'day';
        await page.click(`.p-chart .zoom [data-value="${other}"]`);
        await page.waitForTimeout(5500);  // one /api/now poll later
        assert.equal(await pressed(page), other);
        assert.deepEqual(errors, []);
        await context.close();
      }
    });

    await check('masthead mark: each column names its window and gives its value', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 390, height: 844}, url: '/next?mock=1&scope=personal'});
      await page.waitForFunction(() => document.getElementById('mk-bind-v').textContent !== '—');
      assert.equal(await text(page, '#mk-bind-k'), '7D');
      assert.equal(await text(page, '#mk-bind-v'), '92%');
      assert.equal(await text(page, '#mk-short-v'), '35%');
      assert.match(await page.getAttribute('#mark', 'title'), /Claude · 7-day, 92% used/);
      const sizes = await page.evaluate(() => ({
        pcDisplay: getComputedStyle(document.querySelector('#mk-bind-v .pc')).display,
        pcFont: parseFloat(getComputedStyle(document.querySelector('#mk-bind-v .pc')).fontSize),
        smallFont: parseFloat(getComputedStyle(document.querySelector('#mk-bind-k')).fontSize),
      }));
      assert.notEqual(sizes.pcDisplay, 'none', 'mobile masthead % unit hidden');
      assert.ok(sizes.pcFont >= 11, `mobile % font ${sizes.pcFont} < 11px`);
      assert.ok(sizes.smallFont >= 11, `mobile mark label font ${sizes.smallFont} < 11px`);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('work scope: the month chart draws the billed line from the meter', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1024, height: 768}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-hero .verdict-word');
      await page.click('[data-scope="enterprise"]');
      await page.waitForFunction(() => /Billing meter/i.test(document.querySelector('#hero-k').textContent));
      await page.waitForSelector('.p-chart canvas');
      assert.equal(await page.locator('.p-chart .chart-empty').isHidden(), true);
      assert.equal(await page.locator('.p-chart .zoom').isHidden(), true);
      assert.match(await text(page, '.p-chart .legend'), /Billed/);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('splitLayers: the smallest model is the bottom layer; the no-record layer is on top', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1280, height: 900}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-chart canvas');
      const order = await page.evaluate(async () => {
        const {splitLayers} = await import(`${document.body.dataset.static}/js/panels/trajectory.js`);
        // Not in server order (largest first), and a tie: a plain reverse fails.
        const split = {models: [{model: 'Opus', pct: [1, 50]}, {model: 'Haiku', pct: [0, 1]}, {model: 'Sonnet', pct: [1, 10]},
          {model: 'GLM', pct: [0, 1]}], unrecorded: [0, 2]};
        return splitLayers(split, [0, 1], 2).map((l) => l.name);
      });
      assert.deepEqual(order, ['GLM', 'Haiku', 'Sonnet', 'Opus', 'No session record']);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('work scope: the month area splits by model; a bad or missing split keeps one fill', async () => {
      const noSplit = (name, body) => (name === 'runway-trajectory-work' ? {...body, split: null} : null);
      const short = (name, body) => (name === 'runway-trajectory-work'
        ? {...body, split: {...body.split, unrecorded: body.split.unrecorded.slice(1)}} : null);
      // A model of a few cents: drawn, but no legend block and no "$0" in the readout.
      const tiny = (name, body) => (name === 'runway-trajectory-work'
        ? {...body, split: {...body.split, models: [...body.split.models, {model: 'Haiku 4.5', pct: body.points.map(() => 0.001)}]}} : null);
      for (const [override, split] of [[null, true], [tiny, true], [noSplit, false], [short, false]]) {
        const {page, errors, context} = await open(browser, {viewport: {width: 1280, height: 900}, url: '/next?mock=1&scope=personal', fixtureOverride: override});
        await page.waitForSelector('.p-hero .verdict-word');
        await page.click('[data-scope="enterprise"]');
        await page.waitForFunction(() => /Billing meter/i.test(document.querySelector('#hero-k').textContent));
        await page.waitForSelector('.p-chart canvas');
        await page.waitForFunction(() => /billed/.test(document.querySelector('.p-chart .readout').textContent));
        const legend = await text(page, '.p-chart .legend');
        const readout = await text(page, '.p-chart .readout');
        const name = override ? override.name : 'split';
        if (split) {
          for (const m of ['Opus 5.5', 'Sonnet 5.5', 'Haiku 5.5', 'No session record']) assert.match(legend, new RegExp(m), `${name}: legend ${m}`);
          assert.match(readout, /Opus 5\.5 \$[\d,]+ · Sonnet 5\.5 \$/, `${name}: readout`);
          assert.equal(await page.locator('.p-chart .legend i.swatch').count(), 3);
          assert.doesNotMatch(legend + readout, /Haiku 4\.5/, `${name}: tiny model`);
        } else {
          assert.doesNotMatch(legend, /Opus|No session record/, `${name}: legend`);
          assert.doesNotMatch(readout, /Opus/, `${name}: readout`);
          assert.equal(await page.locator('.p-chart .legend i.area').count(), 1);
        }
        assert.deepEqual(errors, []);
        await context.close();
      }
    });

    await check('no limit window: Trajectory says why it has no chart, in both scopes', async () => {
      const empty = (name, body) => (/^runway(-work)?$/.test(name) ? {...body, binding: null, windows: []} : null);
      for (const scope of ['personal', 'enterprise']) {
        const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900},
          url: '/next?mock=1&scope=personal#runway', fixtureOverride: empty});
        await page.waitForFunction(() => /No limit window/.test(document.querySelector('[data-panel="hero"]').textContent));
        if (scope === 'enterprise') {
          await page.click('[data-scope="enterprise"]');
          await page.waitForFunction(() => /billing meter/i.test(document.querySelector('[data-panel="chart"] .p-state')?.textContent || ''), null, {timeout: 5000});
        }
        const chart = page.locator('[data-panel="chart"]');
        await page.waitForFunction(() => document.querySelector('[data-panel="chart"] .p-state') !== null, null, {timeout: 5000});
        const msg = await chart.locator('.p-state').innerText();
        assert.match(msg, /no limit window/i, scope);
        assert.match(msg, scope === 'enterprise' ? /billing meter/i : /quota feed/i, scope);
        assert.deepEqual(errors, []);
        await context.close();
      }
      // With windows present but no automatic binding window, say why and how to pin.
      const noBinding = (name, body) => (name === 'runway' ? {...body, binding: null} : null);
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900},
        url: '/next?mock=1&scope=personal#runway', fixtureOverride: noBinding});
      await page.waitForFunction(() => /No automatic main window/.test(document.querySelector('[data-panel="hero"]').textContent));
      await page.waitForFunction(() => document.querySelector('[data-panel="chart"] .p-state') !== null, null, {timeout: 5000});
      assert.match(await page.locator('[data-panel="chart"] .p-state').innerText(), /No automatic main window/i);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('cache busting: every module and asset loads from the versioned path', async () => {
      const {page, errors, context, requests} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal'});
      await page.waitForSelector('.p-exchange .ex-v');
      const version = await page.evaluate(() => document.body.dataset.version);
      const statics = requests.filter(p => p.startsWith('/static/next'));
      assert.ok(statics.length > 15, `only ${statics.length} static requests`);
      for (const p of statics) assert.ok(p.startsWith(`/static/next-${version}/`), p);
      assert.ok(statics.some(p => p.endsWith('/js/panels/hero.js')), 'nested module');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('exchange: cache read band clamps to bar without horizontal overflow', async () => {
      for (const cw of [
        {value: 9.19, lo: 0.23, hi: 18.0},
        {value: 9.19, lo: 5.0, hi: 18.0},
        {value: -0.2, lo: -0.5, hi: 0.4},
      ]) {
        const override = (name, body) => (name === 'limit-rate' ? {...body, cache_read_weight: cw} : null);
        const {page, errors, context} = await open(browser, {viewport: {width: 390, height: 844}, url: '/next?mock=1&scope=personal', fixtureOverride: override});
        await page.waitForSelector('.p-exchange .ex-block .band');
        const metrics = await page.evaluate(() => {
          const blocks = [...document.querySelectorAll('.p-exchange .ex-block')];
          const cacheBlock = blocks.find(b => b.querySelector('.kicker')?.textContent === 'Cache reads');
          const band = cacheBlock.querySelector('.band');
          const u = band.querySelector('u');
          const b = band.querySelector('b');
          const br = band.getBoundingClientRect();
          const ur = u.getBoundingClientRect();
          const mr = b.getBoundingClientRect();
          return {
            scrollWidth: document.documentElement.scrollWidth,
            clientWidth: document.documentElement.clientWidth,
            bandLeft: br.left,
            bandRight: br.right,
            uLeft: ur.left,
            uRight: ur.right,
            bLeft: mr.left,
            bRight: mr.right,
            bigText: cacheBlock.querySelector('.ex-v').textContent,
            bodyText: cacheBlock.querySelector('.ex-text').textContent,
          };
        });
        assert.ok(metrics.scrollWidth <= metrics.clientWidth, `horizontal overflow ${metrics.scrollWidth} > ${metrics.clientWidth} for ${JSON.stringify(cw)}`);
        assert.ok(metrics.uLeft >= metrics.bandLeft - 0.5 && metrics.uRight <= metrics.bandRight + 0.5, `band u overflow: ${JSON.stringify(metrics)}`);
        assert.ok(metrics.bLeft >= metrics.bandLeft - 2 && metrics.bRight <= metrics.bandRight + 2, `marker b overflow: ${JSON.stringify(metrics)}`);
        if (cw.value === 9.19) {
          assert.match(metrics.bigText, /9\.19/, metrics.bigText);
          assert.match(metrics.bodyText, /919%/, metrics.bodyText);
        }
        assert.deepEqual(errors, []);
        await context.close();
      }
    });

    await check('touch polish: coarse pointer enforces 44 px targets and >= 11 px text on Runway', async () => {
      for (const viewport of [{width: 834, height: 1194}, {width: 393, height: 659}]) {
        const {page, errors, context} = await open(browser, {
          viewport, url: '/next?mock=1&scope=personal#runway', hasTouch: true, isMobile: true,
        });
        await page.waitForSelector('.p-exchange .ex-v');
        // Pin a window so .hero-auto is visible and measured too.
        await page.click('.p-rail .rw[data-window="opencode-go:monthly"] .rw-pick');
        await page.waitForSelector('.p-hero .hero-auto:not([hidden])');
        const audit = await page.evaluate(() => {
          const coarse = matchMedia('(pointer: coarse)').matches;
          const overflow = document.documentElement.scrollWidth - innerWidth;
          const sels = ['.tagline .seg button', '.tabs a', 'a.lb-wait', '.zoom button', '.hero-auto', '.foot a'];
          const smallTargets = [];
          for (const sel of sels) {
            for (const el of document.querySelectorAll(sel)) {
              const r = el.getBoundingClientRect();
              if (r.width === 0 || r.height === 0) continue;
              if (r.width < 43.5 || r.height < 43.5) smallTargets.push({sel, text: el.textContent.trim(), w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10});
            }
          }
          const smallText = [];
          const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
          let node;
          while ((node = walker.nextNode())) {
            if (!node.nodeValue.trim()) continue;
            const el = node.parentElement;
            if (!el || el.closest('[hidden], .sr-only, noscript, script, style')) continue;
            const r = el.getBoundingClientRect();
            if (r.width === 0 || r.height === 0) continue;
            const fs = parseFloat(getComputedStyle(el).fontSize);
            if (fs < 10.95) smallText.push({text: node.nodeValue.trim().slice(0, 24), fs, cls: el.className});
          }
          return {coarse, overflow, smallTargets, smallText};
        });
        assert.equal(audit.coarse, true, 'coarse pointer not active');
        assert.ok(audit.overflow <= 0, `overflow ${audit.overflow}px at ${viewport.width}`);
        assert.deepEqual(audit.smallTargets, [], `undersized touch targets at ${viewport.width}: ${JSON.stringify(audit.smallTargets)}`);
        assert.deepEqual(audit.smallText, [], `sub-11px text at ${viewport.width}: ${JSON.stringify(audit.smallText)}`);
        assert.deepEqual(errors, []);
        await context.close();
      }
    });
  } finally {
    await browser.close();
  }
  if (failures.length) {
    console.error(`\n${failures.length} failure(s):\n` + failures.join('\n'));
    process.exit(1);
  }
})().catch(error => { console.error(error); process.exit(1); });
