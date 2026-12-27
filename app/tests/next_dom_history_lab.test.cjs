// Browser checks for the History and Lab views of /next. Shares the route
// harness in _next_harness.cjs so nothing touches a server, the network or
// production data.
const assert = require('node:assert/strict');
const {chromium, createRunner, open, text, sideways} = require('./_next_harness.cjs');

const {check, finish} = createRunner();

// [distance of the month chart from its newest end, the full scroll distance], from the
// painted geometry, so the check does not depend on the scroll direction of the chart.
const monthPos = page => page.evaluate(() => {
  const m = document.querySelector('.mo-chart');
  const edge = m.getBoundingClientRect().right - parseFloat(getComputedStyle(m).paddingRight);
  return [Math.round(document.querySelector('.mo-plot').getBoundingClientRect().right - edge), m.scrollWidth - m.clientWidth];
});
const frames = page => page.evaluate(async () => { for (let i = 0; i < 3; i += 1) await new Promise(requestAnimationFrame); });

(async () => {
  const browser = await chromium.launch();
  try {
    await check('history desktop mock: window cards, strip, months and value render', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#history'});
      await page.waitForSelector('.p-history-windows .wc');
      await page.waitForSelector('.p-history-value .vchart');
      assert.equal(await page.locator('.wc').count(), 11);
      assert.equal(await page.locator('.wc[data-hit]').count(), 2);
      assert.equal(await page.locator('.hw-bar').count(), 11);
      const bar = await page.locator('.hw-bar').first().evaluate((e) => [getComputedStyle(e).display, getComputedStyle(e).borderTopWidth]);
      assert.deepEqual(bar, ['block', '0px'], 'a window bar took another view\'s style');
      assert.match(await text(page, '.wc .wc-range'), /Oct 2 to Oct 9/, 'newest window first');
      assert.equal(await page.locator('.p-history-months .mo-col').count(), 12);
      assert.match(await text(page, '.p-history-months'), /API-equivalent at list price, not billed/);
      assert.equal(await page.locator('[data-panel="history-meter"]').isHidden(), true);
      assert.equal(await page.locator('.vprice').count(), 0, 'no price line without a saved price');
      assert.equal(await sideways(page), false, 'page scrolls sideways');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('history: select a provider and return to Claude', async () => {
      const {page, errors, context, fixtures} = await open(browser, {
        viewport: {width: 393, height: 659}, hasTouch: true, isMobile: true,
        url: '/next?mock=1&scope=personal#history',
      });
      await page.waitForSelector('.wc');
      const pick = page.locator('.ph-pick summary');
      assert.equal(await pick.count(), 1);
      assert.equal(fixtures.includes('provider-limit-history'), false);
      await pick.tap();
      await page.tap('[data-stream="codex:secondary"]');
      await page.waitForSelector('.ph-plot');
      assert.match(await text(page, '.p-history-windows'), /90.0% to 0.0%/);
      assert.equal(await page.locator('.ph-reset').count(), 1);
      assert.equal(await page.locator('.ph-plot polyline').count(), 2);
      assert.match(await text(page, '.ph-events'), /Early reset/i);
      assert.equal(await page.locator('.wc').count(), 0);
      assert.equal(await sideways(page), false);
      await pick.tap();
      await page.tap('[data-stream="claude"]');
      await page.waitForSelector('.wc');
      assert.equal(await page.locator('.ph-plot').count(), 0);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('history: the 5-hour tab loads its own feed and caps the cards', async () => {
      const {page, errors, context, fixtures} = await open(browser, {viewport: {width: 1024, height: 768}, url: '/next?mock=1&scope=personal#history'});
      await page.waitForSelector('.wc');
      assert.equal(fixtures.includes('window-history-5h'), false, '5h feed asked before the tab');
      await page.getByRole('button', {name: '5-hour', exact: false}).click();
      await page.waitForFunction(() => document.querySelectorAll('.hw-bar').length === 26);
      assert.equal(await page.locator('.wc').count(), 12);
      await page.getByRole('button', {name: /Show all/}).click();
      await page.waitForFunction(() => document.querySelectorAll('.wc').length === 26);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('history value: a saved plan price adds the ratio and stays after reload', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#history'});
      await page.waitForSelector('.p-history-value .vchart');
      await page.fill('#v-price', '200');
      await page.click('.v-form button[type="submit"]');
      await page.waitForSelector('.vprice', {state: 'attached'});
      assert.match(await text(page, '.v-sub'), /≈\d+\.\d× your \$200 plan price/);
      assert.equal(await page.locator('.v-ratio li').count(), 6);
      await page.reload();
      await page.waitForSelector('.vprice', {state: 'attached'});
      assert.equal(await page.inputValue('#v-price'), '200');
      await page.click('.v-form button[type="button"]');
      await page.waitForFunction(() => !document.querySelector('.vprice'));
      assert.equal(await page.evaluate(() => localStorage.getItem('tf_plan_price_usd')), null);
      await page.fill('#v-price', '-5');
      await page.click('.v-form button[type="submit"]');
      assert.match(await text(page, '.v-msg'), /from 1 to 100,000/);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('history: a slow window history says it is building, with a long timeout', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#history', delays: {'window-history': 2500}});
      await page.waitForSelector('.p-history-windows .p-state');
      assert.match(await text(page, '.p-history-windows .p-state'), /Loading the window history/);
      assert.match(await text(page, '.p-history-windows .p-state'), /up to a minute/);
      await page.waitForSelector('.p-history-windows .wc');
      const timeouts = await page.evaluate(async () => {
        const api = await import(document.body.dataset.static + '/js/api.js');
        return [api.timeoutFor('windowHistory'), api.timeoutFor('windowHistory5h'), api.timeoutFor('now')];
      });
      assert.ok(timeouts[0] >= 60000 && timeouts[1] >= 60000, `window history timeouts ${timeouts}`);
      assert.equal(timeouts[2], 20000);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('history work scope: billing meter shows and says it is the limit, limit windows and value hide', async () => {
      const {page, errors, context, fixtures} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#history'});
      await page.waitForSelector('.wc');
      fixtures.length = 0;
      await page.click('[data-scope="enterprise"]');
      await page.waitForSelector('.p-history-meter .mt-big');
      assert.match(await text(page, '.p-history-meter .mt-big'), /\$992/);
      assert.match(await text(page, '.p-history-meter'), /of \$2,000 budget/);
      assert.match(await text(page, '.p-history-meter .hl-lead'), /this meter is the limit/);
      assert.equal(await page.locator('[data-panel="history-windows"]').isHidden(), true);
      assert.equal(await page.locator('[data-panel="history-value"]').isHidden(), true);
      await page.waitForSelector('.p-history-months .mo-col');
      assert.equal(fixtures.some(n => n.startsWith('window-history')), false, 'work scope asked for limit windows');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('history: server model names render as text, not markup', async () => {
      const evil = '<img src=x onerror="window.__xss=1">';
      const override = (name, body) => {
        if (name !== 'spend-history') return null;
        const months = body.months.map(m => ({...m, by_model: {...m.by_model, [`Evil / ${evil}`]: 900}}));
        return {...body, months};
      };
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#history', fixtureOverride: override});
      await page.waitForSelector('.p-history-months .mo-col');
      assert.equal(await page.locator('.p-history-months img').count(), 0);
      assert.match(await text(page, '.p-history-months'), /<img src=x/);
      assert.equal(await page.evaluate(() => window.__xss), undefined);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('lab desktop mock: served check, energy, price table and benchmarks render', async () => {
      const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#lab'});
      await page.waitForSelector('.p-lab-served .sv-row');
      await page.waitForSelector('.p-lab-bench .hr-tbl');
      assert.equal(await page.locator('.sv-row').count(), 2);
      assert.match(await text(page, '.p-lab-energy .en-v'), /^≈\s*290/);
      assert.ok(await page.locator('.pr-tbl tbody tr').count() >= 5);
      assert.ok(await page.locator('.bn-list > li').count() >= 1);
      assert.ok(await page.locator('.hr-tbl tbody tr').count() >= 1);
      for (const id of ['lab-served', 'lab-energy', 'lab-prices', 'lab-bench']) {
        assert.ok((await text(page, `[data-panel="${id}"] .panel-sub`)).length > 20, `${id} has no lead sentence`);
      }
      assert.equal(await sideways(page), false, 'page scrolls sideways');
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('lab work scope: the served check hides and never asks', async () => {
      const {page, errors, context, fixtures} = await open(browser, {viewport: {width: 1024, height: 768}, url: '/next?mock=1&scope=personal#history'});
      await page.waitForSelector('.wc');
      await page.click('[data-scope="enterprise"]');
      await page.waitForSelector('.p-history-meter .mt-big');
      await page.click('[data-view-link="lab"]');
      await page.waitForSelector('.p-lab-prices .pr-tbl');
      assert.equal(await page.locator('[data-panel="lab-served"]').isHidden(), true);
      assert.equal(fixtures.includes('served-timeline'), false);
      await page.click('button[data-scope="personal"]');
      await page.waitForSelector('.p-lab-served .sv-row');
      assert.equal(await page.locator('[data-panel="lab-served"]').isHidden(), false);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('phone mock: History and Lab do not scroll sideways', async () => {
      for (const view of ['history', 'lab']) {
        const {page, errors, context} = await open(browser, {viewport: {width: 390, height: 844}, url: `/next?mock=1&scope=personal#${view}`});
        await page.waitForSelector(view === 'history' ? '.p-history-value .vchart' : '.p-lab-bench .hr-tbl');
        assert.equal(await sideways(page), false, `${view} scrolls sideways`);
        assert.deepEqual(errors, []);
        await context.close();
      }
    });

    await check('real mode work scope: History never asks for window history', async () => {
      const {page, errors, context, apis} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?scope=personal#runway', api404: true});
      await page.waitForSelector('#view .panel');
      await page.click('[data-scope="enterprise"]');
      apis.length = 0;
      await page.click('[data-view-link="history"]');
      await page.waitForFunction(() => [...document.querySelectorAll('#view .p-state')].some(e => /unavailable/i.test(e.textContent)));
      await page.waitForTimeout(300);
      assert.equal(apis.some(a => a.startsWith('/api/window-history')), false, apis.join(' '));
      assert.equal(await page.locator('[data-panel="history-windows"]').isHidden(), true);
      assert.deepEqual(errors, []);
      await context.close();
    });

    await check('real mode without endpoints: History and Lab panels say unavailable', async () => {
      for (const view of ['history', 'lab']) {
        const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: `/next?scope=personal#${view}`, api404: true});
        await page.waitForFunction(() => [...document.querySelectorAll('#view .p-state')].filter(e => /unavailable/i.test(e.textContent)).length >= 3);
        assert.deepEqual(errors, []);
        await context.close();
      }
    });

    await check('clean-copy cuts in History and Lab', async () => {
      {
        const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#history'});
        await page.waitForSelector('.p-history-value .vchart');
        assert.equal(await text(page, '.p-history-months .hl-note'), 'Select a bar to see its models.');
        assert.equal(await text(page, '.p-history-value .hl-lead'), 'Monthly spend across all plans at API list prices. Saved price stays in this browser.');
        await page.click('[data-scope="enterprise"]');
        await page.waitForSelector('.p-history-meter .mt-big');
        assert.equal(await text(page, '.p-history-meter .hl-lead'), 'Work usage has no quota windows; this meter is the limit.');
        assert.deepEqual(errors, []);
        await context.close();
      }
      {
        const {page, errors, context} = await open(browser, {viewport: {width: 1440, height: 900}, url: '/next?mock=1&scope=personal#lab'});
        await page.waitForSelector('.p-lab-bench .hr-tbl');
        assert.equal(await page.locator('[aria-label="Benchmarks"] .panel-sub').count(), 0, 'Published benchmarks redundant caption still present');
        assert.equal(await text(page, '.p-lab-energy .hl-lead'), 'Estimated from published per-token figures.');
        assert.deepEqual(errors, []);
        await context.close();
      }
    });

    await check('touch polish: History 100% clears grant marker and History/Lab meet 44 px and 11 px floors', async () => {
      for (const viewport of [{width: 834, height: 1194}, {width: 393, height: 659}]) {
        for (const view of ['history', 'lab']) {
          const {page, errors, context} = await open(browser, {
            viewport, url: `/next?mock=1&scope=personal#${view}`, hasTouch: true, isMobile: true,
          });
          await page.waitForSelector(view === 'history' ? '.p-history-value .vchart' : '.p-lab-bench .hr-tbl');
          const audit = await page.evaluate((viewName) => {
            const overflow = document.documentElement.scrollWidth - innerWidth;
            let limitCollision = false;
            if (viewName === 'history') {
              const lim = document.querySelector('.ws-limit em')?.getBoundingClientRect();
              for (const g of document.querySelectorAll('.ws-grant')) {
                const gr = g.getBoundingClientRect();
                if (lim && !(lim.right <= gr.left || lim.left >= gr.right || lim.bottom <= gr.top || lim.top >= gr.bottom)) {
                  limitCollision = true;
                }
              }
            }
            const sels = viewName === 'history'
              ? ['.p-history-windows .seg button', '.mo-col', '.v-row input', '.v-row .btn']
              : ['.p-lab-energy .seg button', '.p-lab-bench .seg button', '.sv-log summary', '.lab-method summary'];
            const smallTargets = [];
            for (const sel of sels) {
              for (const el of document.querySelectorAll(sel)) {
                const r = el.getBoundingClientRect();
                if (r.width === 0 || r.height === 0) continue;
                if (r.width < 43.5 || r.height < 43.5) smallTargets.push({sel, w: Math.round(r.width * 10) / 10, h: Math.round(r.height * 10) / 10});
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
              if (fs < 10.95) smallText.push({text: node.nodeValue.trim().slice(0, 24), fs, cls: el.getAttribute('class') || ''});
            }
            return {overflow, limitCollision, smallTargets, smallText};
          }, view);
          assert.ok(audit.overflow <= 0, `${view} overflow ${audit.overflow}px at ${viewport.width}`);
          assert.equal(audit.limitCollision, false, `100% label collided with .ws-grant at ${viewport.width}`);
          assert.deepEqual(audit.smallTargets, [], `undersized ${view} targets at ${viewport.width}: ${JSON.stringify(audit.smallTargets.slice(0, 8))}`);
          assert.deepEqual(audit.smallText, [], `sub-11px ${view} text at ${viewport.width}: ${JSON.stringify(audit.smallText.slice(0, 8))}`);
          assert.deepEqual(errors, []);
          await context.close();
        }
      }
    });

    await check('phone: Lab columns stay in their panel and the month chart returns to the newest month', async () => {
      const phone = {viewport: {width: 393, height: 659}, hasTouch: true, isMobile: true};
      {
        const {page, errors, context} = await open(browser, {...phone, url: '/next?mock=1&scope=personal#lab'});
        await page.waitForSelector('.p-lab-bench .hr-tbl');
        const spill = await page.evaluate(() => [...document.querySelectorAll('.bh-col')].map((c) =>
          Math.max(...[...c.children].map((k) => k.getBoundingClientRect().right)) - c.getBoundingClientRect().right));
        assert.ok(spill.every((s) => s <= 0.5), `Lab column spill ${spill}`);
        assert.deepEqual(errors, []);
        await context.close();
      }
      {
        const {page, errors, context} = await open(browser, {...phone, url: '/next?mock=1&scope=personal#history',
          fixtureOverride: (name, data) => (/spend-history/.test(name) && /enterprise|work/.test(name) ? {...data, months: []} : null)});
        await page.waitForSelector('.mo-chart');
        const [at, max] = await monthPos(page);
        assert.ok(max > 0 && at === 0, `starts at the newest month, ${at} of ${max}`);
        // The work scope has no months, so the chart leaves the page.
        await page.tap('.seg [data-scope="enterprise"]');
        await page.waitForSelector('.mo-chart', {state: 'detached'});
        await page.tap('.seg [data-scope="personal"]');
        await page.waitForSelector('.mo-chart');
        assert.deepEqual(await monthPos(page), [0, max], 'back at the newest month');
        assert.deepEqual(errors, []);
        await context.close();
      }
      // Dollar labels on the y-axis stay visible on iPhone without swiping left.
      {
        const {page, errors, context} = await open(browser, {...phone, url: '/next?mock=1&scope=personal#history'});
        await page.waitForSelector('.mo-chart');
        const vis = await page.evaluate(() => {
          const panel = document.querySelector('.p-history-months').getBoundingClientRect();
          const chart = document.querySelector('.mo-chart');
          const chartRect = chart.getBoundingClientRect();
          const labels = [...document.querySelectorAll('.p-history-months .mo-y, .p-history-months .mo-gl em')];
          return {
            maxScroll: chart.scrollWidth - chart.clientWidth,
            count: labels.length,
            offscreen: labels.filter((el) => {
              const r = el.getBoundingClientRect();
              const clippedByChart = chart.contains(el) && r.left < chartRect.left - 0.5;
              return r.width === 0 || r.height === 0 || clippedByChart || r.left < panel.left - 0.5 || r.right > innerWidth + 0.5;
            }).map((el) => ({text: el.textContent, left: Math.round(el.getBoundingClientRect().left)})),
            texts: labels.map((el) => el.textContent.trim()),
          };
        });
        assert.ok(vis.maxScroll > 0, `the bars scroll: ${JSON.stringify(vis)}`);
        assert.equal((await monthPos(page))[0], 0, 'starts at the newest month');
        assert.ok(vis.count >= 2 && vis.texts.every((t) => /^\$/.test(t)), `dollar labels missing: ${JSON.stringify(vis)}`);
        assert.deepEqual(vis.offscreen, [], `dollar labels offscreen before swipe: ${JSON.stringify(vis)}`);
        assert.deepEqual(errors, []);
        await context.close();
      }
      // Rotating from landscape to portrait keeps the month chart scrolled to the newest months.
      {
        const {page, errors, context} = await open(browser, {
          viewport: {width: 852, height: 393}, hasTouch: true, isMobile: true,
          url: '/next?mock=1&scope=personal#history',
        });
        await page.waitForSelector('.mo-chart');
        const rotate = async (width, height) => { await page.setViewportSize({width, height}); await frames(page); };
        await rotate(393, 659);
        const [first, max] = await monthPos(page);
        assert.ok(max > 0 && first === 0, `after landscape-to-portrait rotation: ${first} of ${max}`);
        await rotate(852, 393);
        assert.equal((await monthPos(page))[1], 0, 'all the bars fit in landscape');
        await rotate(393, 659);
        assert.deepEqual(await monthPos(page), [0, max], 'after a round trip');
        // A wide layout can come and go inside one frame. The browser then sends only a
        // scroll event for the clamp: no resize event, and no ResizeObserver call.
        await page.evaluate(() => {
          const m = document.querySelector('.mo-chart');
          m.style.width = '800px';
          if (m.scrollWidth !== m.clientWidth) throw new Error('the wide layout must fit all the bars');
          m.style.width = '';
          return m.scrollWidth;
        });
        await frames(page);
        assert.deepEqual(await monthPos(page), [0, max], 'after a wide layout inside one frame');
        for (let i = 0; i < 10; i += 1) {
          await page.setViewportSize({width: 852, height: 393});
          await page.setViewportSize({width: 393, height: 659});
        }
        await frames(page);
        assert.deepEqual(await monthPos(page), [0, max], 'after 10 fast rotations');
        // A swipe to older months stays when the user selects a bar there.
        await page.evaluate(() => { document.querySelector('.mo-chart').scrollBy(-275, 0); });
        await frames(page);
        assert.deepEqual(await monthPos(page), [275, max], 'a swipe moves to older months');
        await page.locator('.mo-col').nth(2).tap();
        await frames(page);
        assert.equal(await page.locator('.mo-col').nth(2).getAttribute('aria-pressed'), 'true');
        assert.deepEqual(await monthPos(page), [275, max], 'a tap on a bar must keep the swipe');
        assert.deepEqual(errors, []);
        await context.close();
      }
      // A new range starts at its newest month again, also after a swipe.
      {
        const {page, errors, context} = await open(browser, {...phone, url: '/next?mock=1&scope=personal#history',
          fixtureOverride: (name, data) => (name === 'spend-history'
            ? {...data, months: [...data.months.map((m) => ({...m, month: `${+m.month.slice(0, 4) - 1}${m.month.slice(4)}`, partial: false})), ...data.months]} : null)});
        await page.waitForSelector('.mo-chart');
        for (const range of ['all', 'recent']) {
          await page.evaluate(() => { document.querySelector('.mo-chart').scrollBy(-150, 0); });
          await frames(page);
          assert.equal((await monthPos(page))[0], 150, `swiped before the range ${range}`);
          await page.locator(`.p-history-months .seg [data-value="${range}"]`).tap();
          await frames(page);
          assert.equal((await monthPos(page))[0], 0, `the range ${range} starts at the newest month`);
        }
        assert.deepEqual(errors, []);
        await context.close();
      }
    });
  } finally {
    await browser.close();
  }
  finish();
})().catch(error => { console.error(error); process.exit(1); });
