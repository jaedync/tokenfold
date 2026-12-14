// Ledger model colours, from the shared provider/family registry (palette.js).
// Each family (and provider distinction, e.g. Antigravity vs Google AI Ultra)
// gets its own base pigment; additional models in the same family get tonal
// steps toward paper so a migration reads as one hue shifting shade.
// Colours always resolve from CSS variables, never from server-supplied strings.

import {
  FAMILY_ORDER,
  familyOf,
  familyVar,
  groupRank,
  providerColor,
  providerGroup,
  resolveCssVar,
  themeColors,
} from '../palette.js';

export { providerGroup, groupRank };

const LIGHT_TINTS = [0, 0.36, 0.56, 0.72];
const DARK_TINTS = [0, 0.30, 0.52, 0.68];
const DARK_MID_SLATE = '#6f7782';

// Static light fallbacks only for headless Node tests without a DOM.
const VAR_FALLBACK = {
  '--m-opus': '#1d4f91', '--m-fable': '#d2342a', '--m-sonnet': '#f2c230', '--m-haiku': '#f7e3a1',
  '--m-gpt': '#161616', '--m-gemini': '#b5386d', '--m-antigravity': '#0e7c86', '--m-antigravity-3p': '#4c9ea8',
  '--m-deepseek': '#267352', '--m-glm': '#6ea88c', '--m-qwen': '#6c449e', '--m-inkling': '#c86222',
  '--m-other': '#8f887b',
  '--m-fb-0': '#3b6e8c', '--m-fb-1': '#a84a28', '--m-fb-2': '#4e7a48', '--m-fb-3': '#8c3b68',
  '--m-fb-4': '#2c7a7b', '--m-fb-5': '#6b5299', '--m-fb-6': '#b07c1f', '--m-fb-7': '#5b6d82',
};

function rgb(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || '').trim());
  if (!m) return [143, 136, 123];
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
const toHex = (c) => `#${c.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('')}`;
const mix = (a, b, t) => toHex(rgb(a).map((v, i) => v + (rgb(b)[i] - v) * t));

function luminance(hex) {
  const [r, g, b] = rgb(hex).map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
export const contrast = (a, b) => {
  const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
};

const rank = (fam) => { const i = FAMILY_ORDER.indexOf(fam); return i < 0 ? FAMILY_ORDER.length : i; };

// costs: {model: usd}, providers?: {model: providerName}
// -> {order: [model], color(model) -> {fill, text, line, family}}
export function modelColors(costs, providers = null) {
  const tc = themeColors();
  const byBucket = new Map();
  for (const [model, usd] of Object.entries(costs || {})) {
    const prov = providers && providers[model];
    const fam = familyOf(model, prov);
    const cssVar = familyVar(fam, model, prov);
    const bucketKey = `${fam}|${cssVar}`;
    if (!byBucket.has(bucketKey)) byBucket.set(bucketKey, { fam, cssVar, models: [] });
    byBucket.get(bucketKey).models.push([model, usd || 0]);
  }
  const map = new Map();
  const order = [];
  const buckets = [...byBucket.values()].sort((a, b) => rank(a.fam) - rank(b.fam) || a.cssVar.localeCompare(b.cssVar));
  for (const { fam, cssVar, models } of buckets) {
    const base = resolveCssVar(cssVar, VAR_FALLBACK[cssVar] || tc.other);
    const tints = tc.dark ? DARK_TINTS : LIGHT_TINTS;
    const tintTarget = tc.dark ? (luminance(base) > 0.55 ? DARK_MID_SLATE : tc.ink) : tc.paper;
    models.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    models.forEach(([model], i) => {
      const step = tints[Math.min(i, tints.length - 1)] + Math.max(0, i - 3) * 0.04;
      const fill = mix(base, tintTarget, Math.min(0.82, step));
      const text = contrast(fill, '#ffffff') >= contrast(fill, '#161616') ? '#ffffff' : '#161616';
      // Thin lines on paper need more contrast than a filled bar.
      const line = contrast(fill, tc.paper) < 2.2 ? mix(fill, tc.ink, 0.45) : fill;
      map.set(model, { fill, text, line, family: fam });
      order.push(model);
    });
  }
  const fbFill = tc.other;
  const fallback = {
    fill: fbFill,
    text: contrast(fbFill, '#ffffff') >= contrast(fbFill, '#161616') ? '#ffffff' : '#161616',
    line: contrast(fbFill, tc.paper) < 2.2 ? mix(fbFill, tc.ink, 0.45) : fbFill,
    family: 'other',
  };
  return { order, color: (m) => map.get(m) || fallback };
}

export const groupColor = (group) => providerColor(group);

export const GROUP_COLOR = Object.freeze({
  Anthropic: 'var(--p-anthropic)',
  OpenAI: 'var(--p-openai)',
  'OpenCode Go': 'var(--p-opencode-go)',
  'OpenCode Zen': 'var(--p-opencode-zen)',
  'Google AI Ultra': 'var(--p-google-ultra)',
  Antigravity: 'var(--p-antigravity)',
  'Local GPU': 'var(--p-local-gpu)',
  Google: 'var(--p-google)',
  OpenRouter: 'var(--p-openrouter)',
  'Hugging Face': 'var(--p-huggingface)',
  Other: 'var(--m-other)',
});
