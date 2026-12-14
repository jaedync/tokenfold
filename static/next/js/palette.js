// Single declarative provider & model-family palette registry for /next.
// Mirrors app/providers.py; test_provider_registry_parity enforces lockstep
// parity across Python, /next JS, tokenfold.css (light + dark), and /classic.
// Colours always come from CSS variables, never from server-supplied strings.

export const PROVIDERS = Object.freeze({
  claude:                   { id: 'claude', name: 'Claude', group: 'Anthropic', colorVar: '--p-anthropic', quota: true },
  anthropic:                { id: 'anthropic', name: 'Anthropic', group: 'Anthropic', colorVar: '--p-anthropic', quota: false },
  codex:                    { id: 'codex', name: 'Codex', group: 'OpenAI', colorVar: '--p-openai', quota: true },
  'openai-codex':           { id: 'openai-codex', name: 'OpenAI Codex', group: 'OpenAI', colorVar: '--p-openai', quota: false },
  openai:                   { id: 'openai', name: 'OpenAI', group: 'OpenAI', colorVar: '--p-openai', quota: false },
  'opencode-go':            { id: 'opencode-go', name: 'OpenCode Go', group: 'OpenCode Go', colorVar: '--p-opencode-go', quota: true },
  'opencode-zen':           { id: 'opencode-zen', name: 'OpenCode Zen', group: 'OpenCode Zen', colorVar: '--p-opencode-zen', quota: false },
  opencode:                 { id: 'opencode', name: 'OpenCode Zen', group: 'OpenCode Zen', colorVar: '--p-opencode-zen', quota: false },
  'google-ai-ultra':        { id: 'google-ai-ultra', name: 'Google AI Ultra', group: 'Google AI Ultra', colorVar: '--p-google-ultra', quota: true },
  'antigravity-gemini':     { id: 'antigravity-gemini', name: 'Antigravity Gemini', group: 'Antigravity', colorVar: '--p-antigravity', quota: true },
  'antigravity-claude-gpt': { id: 'antigravity-claude-gpt', name: 'Antigravity Claude/GPT', group: 'Antigravity', colorVar: '--p-antigravity-3p', quota: true },
  antigravity:              { id: 'antigravity', name: 'Antigravity', group: 'Antigravity', colorVar: '--p-antigravity', quota: false },
  fw01:                     { id: 'fw01', name: 'Local GPU (Kiln)', group: 'Local GPU', colorVar: '--p-local-gpu', quota: false },
  kiln:                     { id: 'kiln', name: 'Local GPU (Kiln)', group: 'Local GPU', colorVar: '--p-local-gpu', quota: false },
  'redarch-local':          { id: 'redarch-local', name: 'RedArch Local', group: 'Local GPU', colorVar: '--p-redarch-local', quota: false },
  google:                   { id: 'google', name: 'Google', group: 'Google', colorVar: '--p-google', quota: false },
  openrouter:               { id: 'openrouter', name: 'OpenRouter', group: 'OpenRouter', colorVar: '--p-openrouter', quota: false },
  huggingface:              { id: 'huggingface', name: 'Hugging Face', group: 'Hugging Face', colorVar: '--p-huggingface', quota: false },
});

export const PROVIDER_ORDER = Object.freeze(
  Object.values(PROVIDERS).filter((p) => p.quota).map((p) => p.id),
);

export const GROUP_ORDER = Object.freeze([
  'Anthropic',
  'OpenAI',
  'OpenCode Go',
  'OpenCode Zen',
  'Google AI Ultra',
  'Antigravity',
  'Local GPU',
  'Google',
  'OpenRouter',
  'Hugging Face',
  'Other',
]);

export const FAMILY_VAR = Object.freeze({
  opus: '--m-opus',
  fable: '--m-fable',
  sonnet: '--m-sonnet',
  haiku: '--m-haiku',
  gpt: '--m-gpt',
  codex: '--m-gpt',
  gemini: '--m-gemini',
  antigravity: '--m-antigravity',
  'antigravity-3p': '--m-antigravity-3p',
  deepseek: '--m-deepseek',
  glm: '--m-glm',
  qwen: '--m-qwen',
  inkling: '--m-inkling',
});

export const FAMILY_ORDER = Object.freeze([
  'opus', 'fable', 'sonnet', 'haiku',
  'gpt', 'gemini', 'antigravity', 'antigravity-3p',
  'deepseek', 'glm', 'qwen', 'inkling',
]);

export const FAMILY_NAME = Object.freeze({
  opus: 'Opus',
  fable: 'Fable',
  sonnet: 'Sonnet',
  haiku: 'Haiku',
  gpt: 'GPT',
  gemini: 'Gemini',
  antigravity: 'Antigravity',
  'antigravity-3p': 'Antigravity 3p',
  deepseek: 'DeepSeek',
  glm: 'GLM',
  qwen: 'Qwen',
  inkling: 'Inkling',
});

const FALLBACK_COUNT = 8;
const GENERIC_KEYS = new Set(['', 'other', 'unknown', 'other models', 'unknown model']);
const GPT_RE = /(?:gpt|codex|chatgpt|\bo[134](?:\b|-)|\b(?:astra|luna|sol)\b)/;

// Lookup maps by lowercase id, display name, and group name.
const BY_KEY = new Map();
const GROUP_COLOR_VAR = new Map();
for (const spec of Object.values(PROVIDERS)) {
  BY_KEY.set(spec.id.toLowerCase(), spec);
  if (!BY_KEY.has(spec.name.toLowerCase())) BY_KEY.set(spec.name.toLowerCase(), spec);
  if (!GROUP_COLOR_VAR.has(spec.group.toLowerCase())) GROUP_COLOR_VAR.set(spec.group.toLowerCase(), spec.colorVar);
}

function hashKey(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function deterministicFallbackVar(key) {
  const norm = String(key || '').trim().toLowerCase();
  if (GENERIC_KEYS.has(norm)) return '--m-other';
  return `--m-fb-${hashKey(norm) % FALLBACK_COUNT}`;
}

function titleFallback(raw) {
  const s = String(raw || '').trim();
  if (!s) return '';
  return s.replace(/[_-]+/g, ' ').replace(/\b[a-z]/g, (ch) => ch.toUpperCase());
}

export function providerName(p) {
  const raw = String(p || '').trim();
  if (!raw) return '';
  const hit = BY_KEY.get(raw.toLowerCase());
  return hit ? hit.name : titleFallback(raw);
}

export function familyOf(model, provider = null) {
  const raw = String(model || '').trim();
  const low = raw.toLowerCase();
  let prov = String(provider || '').trim().toLowerCase();
  if (!prov && raw.includes(' / ')) prov = raw.split(' / ', 1)[0].trim().toLowerCase();
  else if (!prov && raw.includes('/')) prov = raw.split('/', 1)[0].trim().toLowerCase();

  if (prov.startsWith('antigravity')) return low.includes('gemini') ? 'antigravity' : 'antigravity-3p';
  if (low.includes('opus')) return 'opus';
  if (low.includes('fable')) return 'fable';
  if (low.includes('sonnet')) return 'sonnet';
  if (low.includes('haiku')) return 'haiku';
  if (low.includes('deepseek')) return 'deepseek';
  if (low.includes('glm')) return 'glm';
  if (low.includes('gemini')) return 'gemini';
  if (low.includes('qwen')) return 'qwen';
  if (low.includes('inkling')) return 'inkling';
  if (GPT_RE.test(low)) return 'gpt';
  if (prov === 'google-ai-ultra' || prov === 'google ai ultra' || prov === 'google') return 'gemini';
  if (prov === 'openai-codex' || prov === 'openai codex' || prov === 'openai' || prov === 'codex') return 'gpt';
  if (prov === 'opencode-go' || prov === 'opencode go') return 'deepseek';
  if (prov === 'fw01' || prov === 'kiln' || prov === 'local gpu (kiln)' || prov === 'local gpu' || prov === 'redarch-local' || prov === 'redarch local') return 'qwen';
  return 'other';
}

export function familyVar(family, model = null, provider = null) {
  const key = String(family || '').trim().toLowerCase();
  if (key && key !== 'other' && key !== 'unknown' && FAMILY_VAR[key]) return FAMILY_VAR[key];
  if (model || provider) {
    const inferred = familyOf(model, provider);
    if (FAMILY_VAR[inferred]) return FAMILY_VAR[inferred];
    const seed = provider && !GENERIC_KEYS.has(String(provider).trim().toLowerCase())
      ? `${provider}:${model || ''}` : String(model || '');
    return deterministicFallbackVar(seed);
  }
  return '--m-other';
}

export const familyColor = (family, model = null, provider = null) => `var(${familyVar(family, model, provider)})`;
export const modelColor = (model, family = null, provider = null) => familyColor(family, model, provider);

const ANTHROPIC_FAMS = new Set(['opus', 'fable', 'sonnet', 'haiku']);

export function providerGroup(model, providers = null) {
  const fromMap = providers && model ? providers[model] : null;
  let raw = String(fromMap || '').trim();
  if (!raw && typeof model === 'string' && model.includes(' / ')) {
    raw = model.split(' / ', 1)[0].trim();
  }
  if (raw) {
    const low = raw.toLowerCase();
    const hit = BY_KEY.get(low);
    if (hit) return hit.group;
    if (low === 'other' || low === 'unknown') return 'Other';
    if (low.includes('antigravity')) return 'Antigravity';
    if (low.includes('google') && low.includes('ultra')) return 'Google AI Ultra';
    if (low.includes('openai') || low.includes('codex')) return 'OpenAI';
    if (low.includes('opencode')) return low.includes('zen') ? 'OpenCode Zen' : 'OpenCode Go';
    if (low.includes('kiln') || low.includes('local gpu') || low === 'fw01' || low.includes('redarch')) return 'Local GPU';
    if (low === 'anthropic' || low === 'claude') return 'Anthropic';
    return raw;
  }
  const fam = familyOf(model);
  if (ANTHROPIC_FAMS.has(fam)) return 'Anthropic';
  if (fam === 'gpt') return 'OpenAI';
  if (fam === 'antigravity' || fam === 'antigravity-3p') return 'Antigravity';
  if (fam === 'gemini') return 'Google AI Ultra';
  if (fam === 'deepseek' || fam === 'glm') return 'OpenCode Go';
  if (fam === 'qwen' || fam === 'inkling') return 'Local GPU';
  return 'Other';
}

export function groupRank(g) {
  const i = GROUP_ORDER.indexOf(g);
  if (i >= 0) return i;
  // Unknown named providers sort before 'Other'.
  return GROUP_ORDER.length - 1.5;
}

export function providerColorVar(providerOrGroup) {
  const raw = String(providerOrGroup || '').trim();
  const low = raw.toLowerCase();
  if (GENERIC_KEYS.has(low)) return '--m-other';
  const hit = BY_KEY.get(low);
  if (hit) return hit.colorVar;
  if (GROUP_COLOR_VAR.has(low)) return GROUP_COLOR_VAR.get(low);
  return deterministicFallbackVar(low);
}

export const providerColor = (providerOrGroup) => `var(${providerColorVar(providerOrGroup)})`;

// ---------------------------------------------------------------- theme helpers
const LIGHT_FALLBACK = {
  paper: '#f3eee3', paper2: '#e8e1d2', ink: '#161616', ruleInk: '#161616',
  muted: '#5d5950', hair: 'rgba(22, 22, 22, .14)', grid: 'rgba(22, 22, 22, .12)',
  red: '#d2342a', redInk: '#b3261e', redBg: '#b3261e', blue: '#1d4f91', blueTint: '#cdd8e8',
  yellow: '#f2c230', ochre: '#7d6000', other: '#8f887b', dark: false,
};

export function resolveCssVar(expr, fallback = '#8f887b') {
  const m = /var\((--[\w-]+)\)/.exec(String(expr || ''));
  const name = m ? m[1] : (String(expr || '').startsWith('--') ? String(expr) : null);
  if (!name || typeof document === 'undefined' || typeof getComputedStyle !== 'function') return fallback;
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

export function themeColors() {
  if (typeof document === 'undefined' || typeof getComputedStyle !== 'function') return LIGHT_FALLBACK;
  const cs = getComputedStyle(document.documentElement);
  const g = (v, fb) => cs.getPropertyValue(v).trim() || fb;
  const dark = typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches;
  return {
    paper: g('--paper', LIGHT_FALLBACK.paper),
    paper2: g('--paper-2', LIGHT_FALLBACK.paper2),
    ink: g('--ink', LIGHT_FALLBACK.ink),
    ruleInk: g('--rule-ink', LIGHT_FALLBACK.ruleInk),
    muted: g('--muted', LIGHT_FALLBACK.muted),
    hair: g('--hair', LIGHT_FALLBACK.hair),
    grid: g('--grid', LIGHT_FALLBACK.grid),
    red: g('--red', LIGHT_FALLBACK.red),
    redInk: g('--red-ink', LIGHT_FALLBACK.redInk),
    redBg: g('--red-bg', LIGHT_FALLBACK.redBg),
    blue: g('--blue', LIGHT_FALLBACK.blue),
    blueTint: g('--blue-tint', LIGHT_FALLBACK.blueTint),
    yellow: g('--yellow', LIGHT_FALLBACK.yellow),
    ochre: g('--ochre', LIGHT_FALLBACK.ochre),
    other: g('--m-other', LIGHT_FALLBACK.other),
    dark,
  };
}

export function onThemeChange(fn) {
  if (typeof matchMedia !== 'function') return () => {};
  const mq = matchMedia('(prefers-color-scheme: dark)');
  const handler = () => fn(mq.matches);
  if (typeof mq.addEventListener === 'function') {
    mq.addEventListener('change', handler);
    return () => mq.removeEventListener('change', handler);
  }
  return () => {};
}

// "Claude · 7-day" -> {prov: "Claude", name: "7-day"}
export function splitLabel(w) {
  const label = String(w.label || w.key || '');
  const i = label.indexOf(' · ');
  return i >= 0 ? { prov: label.slice(0, i), name: label.slice(i + 3) } : { prov: providerName(w.provider), name: label };
}

// Short window tag for the tab title and live bar: 7d, 5h, 1d, 30d, budget.
const KEY_TAG = { seven_day: '7d', five_hour: '5h', weekly: '7d', daily: '1d', monthly: '30d' };
export function windowTag(w) {
  if (!w) return '';
  if (w.kind === 'month') return 'budget';
  if (KEY_TAG[w.key]) return KEY_TAG[w.key];
  if (typeof w.window_s === 'number' && w.window_s > 0) {
    if (w.window_s === 18000) return '5h';
    if (w.window_s === 86400) return '1d';
    if (w.window_s >= 5 * 86400 && w.window_s <= 8 * 86400) return '7d';
    if (w.window_s >= 27 * 86400 && w.window_s <= 32 * 86400) return '30d';
  }
  return splitLabel(w).name.toLowerCase();
}
