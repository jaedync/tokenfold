// The History picker includes closed streams, even after their live gauges expire.
import { h, patch } from '../dom.js';
import * as f from '../format.js';
import { providerName } from '../palette.js';
import { feedLine, staleNote, stateLine } from '../panel.js';
import { dataOf, nowFrom } from '../select.js';
import { svg } from './ledger-kit.js';

const stamp = (t) => `${f.dateShort(t)} ${f.clock(t)}`;
const idOf = (s) => `${s.provider}:${s.bucket}`;

export function providerOptions(pick, s) {
  const streams = dataOf(s.windowHistory)?.provider_streams || [];
  pick.hidden = !streams.length;
  const current = streams.find((stream) => idOf(stream) === s.historyStream);
  const windows = dataOf(s.runway)?.windows || [];
  const names = { five_hour: '5-hour', seven_day: '7-day' };
  const labels = new Map([['claude', 'Claude']]);
  for (const stream of streams) {
    const id = idOf(stream);
    const live = windows.find((w) => w.id === id);
    const name = Object.hasOwn(names, stream.bucket) ? names[stream.bucket] : stream.bucket.replaceAll('_', ' ');
    labels.set(id, live?.label || `${providerName(stream.provider)} · ${name}`);
  }
  const selected = current ? s.historyStream : 'claude';
  patch(pick, h('summary', null, labels.get(selected)),
    h('div', { role: 'group', 'aria-label': 'Limit history' }, [...labels].map(([id, label]) =>
      h('button', { type: 'button', 'data-stream': id, 'data-key': id, 'aria-pressed': String(id === selected) }, label))));
  return current;
}

function chart({ series, resets, early_only: earlyOnly }) {
  const first = series[0].fetched_epoch, last = series.at(-1).fetched_epoch;
  if (first === last) return h('p', null, stamp(first));
  const x = (t) => 1000 * (t - first) / (last - first);
  // Only the server can distinguish an outage from a sampling interval.
  const segments = [[]];
  for (const r of series) {
    if (r.gap_before) segments.push([]);
    segments.at(-1).push(`${x(r.fetched_epoch).toFixed(2)},${100 - r.utilization}`);
  }
  const label = earlyOnly ? 'Early resets' : 'Resets';
  return h('div', null,
    h('div', { class: 'ph-axis' }, '100%'),
    svg('svg', { class: 'ph-plot', viewBox: '0 0 1000 100', preserveAspectRatio: 'none',
      role: 'img', 'aria-label': `Usage from ${stamp(first)} to ${stamp(last)}. ${label}: ${resets.length}.` },
    segments.map((points) => svg('polyline', { points: points.join(' ') })),
    resets.map((e) => svg('line', {
      class: 'ph-reset', x1: x(e.at_epoch), x2: x(e.at_epoch), y1: 0, y2: 100,
    }))),
    h('div', { class: 'ph-axis' }, h('span', null, stamp(first)), h('span', null, stamp(last))));
}

export function renderProvider(state, body, s, stream) {
  const data = dataOf(s.providerHistory);
  // The feed retains the previous answer while the next selection loads.
  const match = data?.scope === s.scope && idOf(data) === idOf(stream);
  const feed = match || !data ? s.providerHistory
    : { status: s.providerHistory.error ? 'error' : 'loading', error: s.providerHistory.error };
  const line = feedLine(feed, 'the provider history');
  patch(state, line, staleNote(feed, nowFrom(s)));
  if (!match) return patch(body);
  if (!data.series.length) return patch(body, stateLine('No readings in the last 30 days.'));
  const fact = (k, v) => h('div', null, h('dt', null, k), h('dd', null, v));
  const summary = data.summary;
  patch(body, h('dl', { class: 'wsum' },
    fact('Latest', f.pct(summary.latest_pct, 1)), fact('Peak', f.pct(summary.peak_pct, 1)),
    fact(data.early_only ? 'Early resets' : 'Resets', f.int(summary.reset_count))), chart(data),
  data.resets.length ? h('ol', { class: 'ph-events', 'aria-label': 'Resets, newest first' },
    data.resets.slice().reverse().map((e) => h('li', null,
      h('span', null, stamp(e.at_epoch), e.early ? ' · Early reset' : ' · Expiry'),
      h('b', null, `${f.pct(e.utilization_before, 1)} to ${f.pct(e.utilization_after, 1)}`)))) : null);
}
