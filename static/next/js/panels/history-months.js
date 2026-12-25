// Monthly spend (/api/spend-history): one stacked bar per UTC month, by
// model, with a legend grouped by provider. In the work scope a line marks
// the monthly budget. The browser only adds and draws server values.
import { h, patch, approx, panelHead, segmented } from '../dom.js';
import * as f from '../format.js';
import { dataOf, nowFrom } from '../select.js';
import { feedLine, staleNote, stateLine } from '../panel.js';
import { buildSeries, niceScale, API_NOTE, changed } from './history-common.js';

const RECENT = 12;

function budgetOf(s) {
  if (s.scope !== 'enterprise') return null;
  const stats = dataOf(s.stats);
  const hero = stats && stats.month_hero;
  if (hero && typeof hero.limit_usd === 'number' && hero.limit_usd > 0) return hero.limit_usd;
  const b = dataOf(s.enterpriseBudget);
  return b && typeof b.budget_usd === 'number' && b.budget_usd > 0 ? b.budget_usd : null;
}

function legend(providers) {
  return h('div', { class: 'mo-legend', 'aria-label': 'Models by provider' }, providers.map((p) =>
    h('div', { class: 'mo-lg', 'data-key': p.name },
      h('div', { class: 'mo-lg-p' }, p.name, h('span', null, [' ', approx(), f.usdShort(p.total)])),
      h('ul', null, p.series.map((s) => h('li', { 'data-key': s.id },
        h('span', { class: `swatch${s.hatch ? ' hatch' : ''}`, style: { background: s.color } }),
        h('span', { class: 'mo-lg-n' }, s.model)))))));
}

function readout(row, series, budget) {
  if (!row) return h('div', { class: 'mo-read' });
  const items = series.map((s) => ({ s, v: row.values.get(s.id) || 0 })).filter((x) => x.v > 0)
    .sort((a, b) => b.v - a.v);
  const sum = items.reduce((a, x) => a + x.v, 0) || 1;
  return h('div', { class: 'mo-read', 'aria-live': 'polite' },
    h('div', { class: 'kicker' }, row.partial ? `${row.label.long} · to date` : row.label.long),
    h('div', { class: 'mo-read-v' }, approx(), f.usd(row.total, { cents: false })),
    budget ? h('p', { class: 'mo-read-sub' }, `${Math.round(row.total / budget * 100)}% of the ${f.usd(budget, { cents: false })} budget`) : null,
    h('ul', { class: 'mo-read-list' }, items.slice(0, 8).map(({ s, v }) => h('li', { 'data-key': s.id },
      h('span', { class: `swatch${s.hatch ? ' hatch' : ''}`, style: { background: s.color } }),
      h('span', { class: 'rn', title: `${s.provider} · ${s.model}` }, s.other ? `${s.provider} · other` : s.model),
      h('span', { class: 'rv' }, f.usd(v, { cents: false })),
      h('span', { class: 'rp' }, `${Math.round(v / sum * 100)}%`)))),
    items.length > 8 ? h('p', { class: 'mo-read-sub' }, `${items.length - 8} more models · ${f.usd(items.slice(8).reduce((a, x) => a + x.v, 0), { cents: false })}`) : null);
}

function chart(rows, series, budget, picked, onPick) {
  const max = Math.max(budget || 0, ...rows.map((r) => r.total || 0));
  const { top, step } = niceScale(max * 1.04);
  const axisTicks = [];
  const grid = [];
  for (let v = 0; v <= top + 1e-9; v += step) {
    const bottom = `${v / top * 100}%`;
    axisTicks.push(h('em', { class: 'mo-y', style: { bottom } }, f.usdShort(v)));
    grid.push(h('span', { class: 'mo-gl', style: { bottom } }));
  }
  const cols = rows.map((r, i) => {
    const segs = series.map((s) => ({ s, v: r.values.get(s.id) || 0 })).filter((x) => x.v > 0);
    return h('button', {
      type: 'button', class: 'mo-col', 'data-key': r.month, 'aria-pressed': String(i === picked), 'data-partial': r.partial ? '1' : null,
      'aria-label': `${r.label.long}${r.partial ? ', to date' : ''}: about ${f.usd(r.total, { cents: false })}`,
      onclick: () => onPick(i),
    },
    h('span', { class: 'mo-stack', style: { height: `${(r.total || 0) / top * 100}%` } },
      h('span', { class: 'mo-total' }, f.usdShort(r.total)),
      segs.map(({ s, v }) => h('i', { 'data-key': s.id, class: s.hatch ? 'hatch' : null, style: { flex: `${v} 1 0`, background: s.color } }))),
    h('span', { class: 'mo-x' }, r.label.short, r.partial ? h('small', null, 'to date') : null));
  });
  return h('div', { class: 'mo-frame' },
    h('div', { class: 'mo-axis', 'aria-hidden': 'true' },
      h('div', { class: 'mo-axis-plot' }, axisTicks)),
    h('div', { class: 'mo-chart' },
      h('div', { class: 'mo-plot', style: { '--n': String(rows.length) } }, grid,
        budget ? h('span', { class: 'mo-budget', style: { bottom: `${budget / top * 100}%` } }, h('em', null, `Budget ${f.usdShort(budget)}`)) : null,
        h('div', { class: 'mo-cols', 'data-dense': rows.length > 7 ? '1' : null, style: { '--n': String(rows.length) } }, cols))));
}

export default {
  id: 'history-months',
  label: 'Spend by month',
  mount(el, ctx) {
    const head = panelHead('Spend by month');
    el.setAttribute('aria-labelledby', head.id);
    const range = segmented('Months shown', [['recent', `${RECENT} months`], ['all', 'All']], 'recent', (v) => { span = v; picked = null; seen = null; update(ctx.store.get()); });
    head.el.append(range.el);
    const lead = h('p', { class: 'panel-sub hl-lead' });
    const state = h('div');
    const body = h('div', { class: 'mo-body' });
    el.append(head.el, lead, state, body);
    let span = 'recent', picked = null, seen = null, scrolledKey = null;
    let pinnedToEnd = true, boundMc = null, lastMaxScroll = 0, lastLeft = 0;

    function syncScroll(mc) {
      if (!mc) return;
      const max = Math.max(0, mc.scrollWidth - mc.clientWidth);
      if (pinnedToEnd && max > 0) mc.scrollLeft = max;
      lastMaxScroll = max;
      lastLeft = Math.min(mc.scrollLeft, max);
    }

    const onScroll = () => {
      if (!boundMc) return;
      const max = Math.max(0, boundMc.scrollWidth - boundMc.clientWidth);
      // Only the user's scrolls move the pin. A layout also moves the chart when it clamps
      // the scroll. Its event can come before syncScroll has the new width, or after it
      // with the position that syncScroll already stored.
      if (max !== lastMaxScroll || Math.abs(boundMc.scrollLeft - lastLeft) < 1) return;
      lastLeft = boundMc.scrollLeft;
      if (max > 0) pinnedToEnd = boundMc.scrollLeft >= max - 4;
    };

    const resize = new ResizeObserver(() => syncScroll(boundMc));
    // A rotation can lay the chart out wide and narrow again inside one frame. That
    // clamps scrollLeft to 0, but the size ends unchanged, so the observer stays quiet.
    // The window's resize event comes before the clamp's scroll event: pin again here,
    // or onScroll reads the clamp as a swipe.
    const onResize = () => syncScroll(boundMc);
    window.addEventListener('resize', onResize);

    function bindChart(mc) {
      if (mc === boundMc) return;
      if (boundMc) {
        boundMc.removeEventListener('scroll', onScroll);
        resize.unobserve(boundMc);
      }
      boundMc = mc || null;
      lastMaxScroll = 0;
      if (boundMc) {
        boundMc.addEventListener('scroll', onScroll, { passive: true });
        resize.observe(boundMc);
      }
    }

    function update(s) {
      const budget = budgetOf(s);
      const key = [s.spendHistory, s.scope, budget, span, picked];
      if (!changed(seen, key)) return;
      seen = key;
      const work = s.scope === 'enterprise';
      patch(lead, `API-equivalent spend per calendar month (UTC), stacked by model. ${API_NOTE}`,
        work ? ' The billing meter has the billed amount.' : '');
      const line = feedLine(s.spendHistory, 'the monthly spend');
      patch(state, line, staleNote(s.spendHistory, nowFrom(s)));
      if (line) { patch(body); bindChart(null); scrolledKey = null; pinnedToEnd = true; return; }
      const months = (dataOf(s.spendHistory).months || []).filter((m) => m && m.month);
      if (!months.length) { patch(body, stateLine('No spend is recorded yet.')); bindChart(null); scrolledKey = null; pinnedToEnd = true; return; }
      range.el.hidden = months.length <= RECENT;
      const shown = span === 'all' ? months : months.slice(-RECENT);
      const { series, providers, rows } = buildSeries(shown);
      // Default pick: the newest full month (the current one is still running).
      const def = rows.length > 1 && rows[rows.length - 1].partial ? rows.length - 2 : rows.length - 1;
      const pick = picked === null || picked >= rows.length ? def : picked;
      patch(body,
        h('div', { class: 'mo-main' }, chart(rows, series, budget, pick, (i) => {
          // patch() keeps the bar buttons, so the keyboard stays on the picked bar.
          picked = i;
          update(ctx.store.get());
        }),
          readout(rows[pick], series, budget)),
        legend(providers),
        h('p', { class: 'hl-note' }, 'Select a bar to see its models.'));
      // When touch layout scrolls the month bars horizontally, start at the newest months
      // and keep them in view after rotating from landscape to portrait.
      const mc = body.querySelector('.mo-chart');
      const sk = `${s.scope}|${span}|${rows.length}`;
      if (sk !== scrolledKey) {
        pinnedToEnd = true;
        scrolledKey = sk;
      }
      bindChart(mc);
      syncScroll(mc);
    }
    return { update, destroy: () => { bindChart(null); resize.disconnect(); window.removeEventListener('resize', onResize); } };
  },
};
