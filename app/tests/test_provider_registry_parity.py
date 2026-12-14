"""Backend <-> frontend provider registry and color parity tests.

These tests enforce a single source of truth for providers and model families
so adding a new subscription plan or model cannot silently drift between
Python pricing/windows, /next ES modules, CSS light/dark tokens, and /classic.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEXT_CSS = ROOT / "static" / "next" / "css" / "tokenfold.css"
PALETTE_JS = ROOT / "static" / "next" / "js" / "palette.js"
PIN_JS = ROOT / "static" / "next" / "js" / "pin.js"
HISTORY_COMMON_JS = ROOT / "static" / "next" / "js" / "panels" / "history-common.js"
LEDGER_COLORS_JS = ROOT / "static" / "next" / "js" / "panels" / "ledger-colors.js"
CLASSIC_HTML = ROOT / "templates" / "dashboard.html"


def _parse_css_vars(css_text: str) -> tuple[dict[str, str], dict[str, str]]:
    """Extract custom properties from :root (light) and prefers-color-scheme: dark."""
    root_match = re.search(r":root\s*\{([^}]+)\}", css_text)
    light = dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", root_match.group(1))) if root_match else {}
    dark_blocks = re.findall(
        r"@media\s*\(\s*prefers-color-scheme\s*:\s*dark\s*\)\s*\{(.*?)\n\}",
        css_text,
        re.S,
    )
    dark: dict[str, str] = {}
    for block in dark_blocks:
        rm = re.search(r":root\s*\{([^}]+)\}", block)
        if rm:
            dark.update(re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;]+);", rm.group(1)))
    return {k: v.strip() for k, v in light.items()}, {k: v.strip() for k, v in dark.items()}


def _rel_luminance(hex_color: str) -> float:
    m = re.fullmatch(r"#([0-9a-f]{6})", hex_color.strip(), re.I)
    if not m:
        raise ValueError(f"not a 6-digit hex color: {hex_color!r}")
    val = int(m.group(1), 16)
    ch = [((val >> s) & 255) / 255.0 for s in (16, 8, 0)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in ch]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a: str, b: str) -> float:
    la, lb = sorted((_rel_luminance(a), _rel_luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


class ProviderRegistryTest(unittest.TestCase):
    def test_backend_registry_exports_all_active_providers_and_families(self):
        from app import providers

        for pid in (
            "claude", "anthropic", "codex", "openai-codex", "openai",
            "opencode-go", "opencode-zen", "google-ai-ultra", "google",
            "antigravity", "antigravity-gemini", "antigravity-claude-gpt",
            "fw01", "redarch-local", "openrouter", "huggingface",
        ):
            with self.subTest(provider=pid):
                self.assertIn(pid, providers.PROVIDERS)
                spec = providers.PROVIDERS[pid]
                self.assertTrue(spec.display_name)
                self.assertTrue(spec.group)
                self.assertTrue(spec.color_token.startswith("--"))

        for qid in ("claude", "codex", "opencode-go", "google-ai-ultra",
                    "antigravity-gemini", "antigravity-claude-gpt"):
            self.assertIn(qid, providers.QUOTA_PROVIDER_IDS)

    def test_model_family_covers_all_active_providers(self):
        from app.providers import model_family

        cases = {
            ("Opus 5.5", "anthropic"): "opus",
            ("Fable 5.2", "anthropic"): "fable",
            ("Sonnet 5.5", "anthropic"): "sonnet",
            ("Haiku 5.5", "anthropic"): "haiku",
            ("GPT-6.3 Astra", "openai-codex"): "gpt",
            ("GPT-6.2 Sol", "openai-codex"): "gpt",
            ("GPT-6 Luna", "openai-codex"): "gpt",
            ("o3", "openai-codex"): "gpt",
            ("o4-mini", "openai"): "gpt",
            ("Gemini 4 Neon", "google-ai-ultra"): "gemini",
            ("Gemini 4 Hydrogen", "google-ai-ultra"): "gemini",
            ("Gemini 4 Carbon", "google-ai-ultra"): "gemini",
            ("gemini-4-neon-xhigh", "antigravity"): "antigravity",
            ("Antigravity / gemini-4-neon-low", None): "antigravity",
            ("claude-opus-4-6", "antigravity"): "antigravity-3p",
            ("DeepSeek V4.1 Flash", "opencode-go"): "deepseek",
            ("GLM-5.3", "opencode-go"): "glm",
            ("Qwen3.8-Flash-Next", "fw01"): "qwen",
            ("Qwen4-35B-A3B", "fw01"): "qwen",
            ("Inkling-2-Mini", "fw01"): "inkling",
        }
        for (model, prov), want in cases.items():
            with self.subTest(model=model, provider=prov):
                self.assertEqual(model_family(model, prov), want)

    def test_pricing_display_formats_local_gpu_and_non_claude_models(self):
        from app.pricing import display_model_for_row

        cases = {
            ("fw01", "Qwen3.8-Flash-Next"): "Local GPU (Kiln) / Qwen3.8 Flash Next",
            ("fw01", "Qwen4-35B-A3B"): "Local GPU (Kiln) / Qwen4 35B A3B",
            ("fw01", "Inkling-2-Mini"): "Local GPU (Kiln) / Inkling 2 Mini",
            ("openai-codex", "gpt-6.3-astra"): "OpenAI Codex / GPT-6.3 Astra",
            ("openai-codex", "gpt-6.2-sol"): "OpenAI Codex / GPT-6.2 Sol",
            ("openai-codex", "gpt-6-luna"): "OpenAI Codex / GPT-6 Luna",
            ("opencode-go", "deepseek-v4.1-flash"): "OpenCode Go / DeepSeek V4.1 Flash",
            ("google-ai-ultra", "gemini-4-neon"): "Google AI Ultra / Gemini 4 Neon",
            ("google-ai-ultra", "gemini-4-hydrogen"): "Google AI Ultra / Gemini 4 Hydrogen",
            ("google-ai-ultra", "gemini-4-carbon"): "Google AI Ultra / Gemini 4 Carbon",
        }
        for (provider, model), want in cases.items():
            with self.subTest(provider=provider, model=model):
                self.assertEqual(display_model_for_row(model, provider, "pi-agent"), want)


class FrontendParityTest(unittest.TestCase):
    def test_every_quota_provider_matches_runway_pin_palette_and_classic(self):
        from app import providers, runway

        pin_text = PIN_JS.read_text()
        classic_text = CLASSIC_HTML.read_text()
        for qid in providers.QUOTA_PROVIDER_IDS:
            sample_id = f"{qid}:seven_day"
            self.assertRegex(sample_id, runway._WINDOW_ID_RE, f"runway regex missing {qid}")
            pin_re_match = re.search(r"const ID_RE = /([^/]+)/;", pin_text)
            self.assertIsNotNone(pin_re_match)
            self.assertRegex(sample_id, pin_re_match.group(1), f"pin.js missing {qid}")
            if qid != "claude":
                self.assertIn(f"'{qid}'", classic_text, f"classic dashboard missing {qid}")

    def test_css_defines_light_and_dark_tokens_with_accessible_contrast(self):
        from app import providers

        css = NEXT_CSS.read_text()
        light, dark = _parse_css_vars(css)
        self.assertTrue(dark, "tokenfold.css must define @media (prefers-color-scheme: dark) :root tokens")

        # Core text, badge, and UI-outline contrast checks (WCAG AA / 1.4.11) in BOTH light and dark themes.
        for mode, tokens in (("light", light), ("dark", dark)):
            paper = tokens["--paper"]
            self.assertGreaterEqual(_contrast(tokens["--ink"], paper), 7.0, f"{mode} ink/paper")
            self.assertGreaterEqual(_contrast(tokens["--muted"], paper), 4.5, f"{mode} muted/paper")
            self.assertGreaterEqual(_contrast(tokens["--rule-ink"], paper), 3.0, f"{mode} rule-ink/paper")
            self.assertGreaterEqual(_contrast(tokens["--red-ink"], paper), 4.5, f"{mode} red-ink/paper")
            self.assertGreaterEqual(_contrast(tokens["--ochre"], paper), 4.5, f"{mode} ochre/paper")
            self.assertGreaterEqual(_contrast("#ffffff", tokens["--red-bg"]), 4.5, f"{mode} white/red-bg")
            self.assertGreaterEqual(_contrast("#ffffff", tokens["--blue-bg"]), 4.5, f"{mode} white/blue-bg")
            self.assertGreaterEqual(_contrast(tokens["--on-yellow"], tokens["--yellow"]), 7.0, f"{mode} on-yellow/yellow")

        # Every family, provider, and fallback color token exists in BOTH light and dark.
        needed_vars = {
            *(f"--m-{fam}" for fam in providers.MODEL_FAMILIES),
            "--m-other",
            *(f"--m-fb-{i}" for i in range(8)),
            *(spec.color_token for spec in providers.PROVIDERS.values()),
        }
        for var in sorted(needed_vars):
            with self.subTest(var=var):
                self.assertIn(var, light, f"missing light CSS var {var}")
                self.assertIn(var, dark, f"missing dark CSS var {var}")
                self.assertRegex(light[var], r"^#[0-9a-fA-F]{6}$")
                self.assertRegex(dark[var], r"^#[0-9a-fA-F]{6}$")

    def test_no_duplicate_family_color_maps_in_history_common(self):
        text = HISTORY_COMMON_JS.read_text()
        self.assertNotIn("const FAMILY_VAR", text, "history-common.js must read family colors from palette.js")

    def test_frontend_registry_colors_all_providers_models_and_unknowns(self):
        if not shutil.which("node"):
            self.skipTest("node unavailable")
        from app import providers

        light, dark = _parse_css_vars(NEXT_CSS.read_text())
        script = f"""
import * as pal from {json.dumps(str(PALETTE_JS))};
import * as lc from {json.dumps(str(LEDGER_COLORS_JS))};
import * as hc from {json.dumps(str(HISTORY_COMMON_JS))};

const LIGHT = {json.dumps(light)};
const DARK = {json.dumps(dark)};
const BACKEND_QUOTA = {json.dumps(list(providers.QUOTA_PROVIDER_IDS))};
const BACKEND_DISPLAY = {json.dumps(providers.PROVIDER_DISPLAY)};

// Every backend quota provider must be ordered & named in palette.js.
for (const q of BACKEND_QUOTA) {{
  if (!pal.PROVIDER_ORDER.includes(q)) throw new Error('PROVIDER_ORDER missing ' + q);
  if (!pal.providerName(q) || pal.providerName(q) === q) throw new Error('providerName missing ' + q);
}}

// Every backend display provider must resolve to a non-empty group & non-grey color var.
for (const [pid, dname] of Object.entries(BACKEND_DISPLAY)) {{
  if (pid === 'unknown') continue;
  const g = lc.providerGroup('Some Model', {{ 'Some Model': dname }});
  const col = pal.providerColor(dname);
  if (!col || col === 'var(--m-other)') throw new Error('providerColor grey for ' + pid + ' (' + dname + ') -> ' + col);
  if (g === 'Other') throw new Error('providerGroup Other for ' + pid + ' (' + dname + ')');
}}

// Check every active model + unknown future model resolves to a distinct non-grey CSS var.
const cases = [
  ['Opus 5.5', 'Anthropic'],
  ['Fable 5.2', 'Anthropic'],
  ['Sonnet 5.5', 'Anthropic'],
  ['Haiku 5.5', 'Anthropic'],
  ['GPT-6.3 Astra', 'OpenAI Codex'],
  ['GPT-6.2 Sol', 'OpenAI Codex'],
  ['GPT-6 Luna', 'OpenAI Codex'],
  ['o3', 'OpenAI Codex'],
  ['o4-mini', 'OpenAI'],
  ['Gemini 4 Neon', 'Google AI Ultra'],
  ['Gemini 4 Hydrogen', 'Google AI Ultra'],
  ['Gemini 4 Carbon', 'Google AI Ultra'],
  ['Antigravity / gemini-4-neon-xhigh', 'Antigravity'],
  ['Antigravity / claude-opus-4-6', 'Antigravity'],
  ['DeepSeek V4.1 Flash', 'OpenCode Go'],
  ['GLM-5.3', 'OpenCode Go'],
  ['Qwen3.8-Flash-Next', 'Local GPU (Kiln)'],
  ['Qwen4-35B-A3B', 'Local GPU (Kiln)'],
  ['Inkling-2-Mini', 'Local GPU (Kiln)'],
  ['FutureCorp / Nova-9', 'FutureCorp'],
];

const resolved = {{}};
for (const [model, prov] of cases) {{
  const expr = pal.modelColor(model, null, prov);
  const m = /var\\((--[a-z0-9-]+)\\)/.exec(expr);
  if (!m) throw new Error('not a CSS var for ' + model + ': ' + expr);
  const v = m[1];
  if (v === '--m-other') throw new Error('grey fallback --m-other for ' + model + ' (' + prov + ')');
  if (!LIGHT[v] || !DARK[v]) throw new Error('CSS token missing for ' + v);
  resolved[model + '|' + prov] = v;
}}

// Antigravity Gemini and Google AI Ultra Gemini MUST have distinct colors!
if (resolved['Antigravity / gemini-4-neon-xhigh|Antigravity'] === resolved['Gemini 4 Neon|Google AI Ultra']) {{
  throw new Error('Antigravity Gemini and Google AI Ultra Gemini share the same color token!');
}}

// Legacy /api/today & /api/now family='codex' or 'unknown' must still resolve cleanly.
if (pal.familyColor('codex', 'GPT-6.3 Astra') === 'var(--m-other)') {{
  throw new Error('codex alias resolved to grey');
}}
if (pal.familyColor('unknown', 'Gemini 4 Neon', 'google-ai-ultra') === 'var(--m-other)') {{
  throw new Error('unknown family failed to fall back to model/provider');
}}

// History buildSeries must color Gemini, Qwen, Inkling, Antigravity non-grey
// and merge legacy pre-deploy prefixes (Opencode -> OpenCode Zen, Fw01 -> Local GPU (Kiln)).
const hist = hc.buildSeries([{{
  month: '2026-12', total: 120, partial: true,
  by_model: {{
    'Opus 5.5': 30,
    'OpenAI Codex / GPT-6.3 Astra': 20,
    'Google AI Ultra / Gemini 4 Neon': 20,
    'Antigravity / gemini-4-neon-xhigh': 10,
    'OpenCode Go / DeepSeek V4.1 Flash': 10,
    'Opencode / DeepSeek V4': 5,
    'OpenCode Zen / DeepSeek V4': 5,
    'Fw01 / Qwen4 35B A3B': 10,
    'Local GPU (Kiln) / Qwen4 35B A3B': 10,
  }},
}}]);
for (const s of hist.series) {{
  if (s.color.includes('--m-other')) throw new Error('history grey series: ' + JSON.stringify(s));
}}
const provNames = hist.providers.map((p) => p.name);
if (provNames.includes('Opencode') || provNames.includes('Fw01')) {{
  throw new Error('legacy provider prefixes not merged: ' + JSON.stringify(provNames));
}}
const qwenSeries = hist.series.filter((s) => s.model === 'Qwen4 35B A3B');
if (qwenSeries.length !== 1 || qwenSeries[0].total !== 20) {{
  throw new Error('Fw01 and Local GPU (Kiln) Qwen did not merge: ' + JSON.stringify(qwenSeries));
}}
console.log('OK');
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_runway_windows_ignores_non_quota_providers(self):
        from app.runway_windows import provider_windows
        now = 1_750_000_000.0
        wins = provider_windows({
            "opencode-zen": {
                "updated_at_epoch": now - 60,
                "windows": [{"key": "weekly", "label": "Weekly", "pct": 12.0,
                             "resets_at": "2025-06-20T00:00:00Z", "window_seconds": 604800}],
            },
            "google-ai-ultra": {
                "updated_at_epoch": now - 60,
                "windows": [{"key": "weekly", "label": "Weekly", "pct": 40.0,
                             "resets_at": "2025-06-20T00:00:00Z", "window_seconds": 604800}],
            },
        }, now)
        self.assertEqual([w["id"] for w in wins], ["google-ai-ultra:weekly"])

    def test_classic_dashboard_model_colors_cover_active_models(self):
        if not shutil.which("node"):
            self.skipTest("node unavailable")
        html = CLASSIC_HTML.read_text()
        start = html.index("function hashStr(")
        end = html.index("function buildMachineColors(")
        snippet = html[start:end]
        check = snippet + """
const assert = require('node:assert/strict');
const models = [
  'Fable 5.2', 'Fable 5.1', 'Opus 5.5', 'Sonnet 5.5', 'Haiku 5.5',
  'GPT-6.3 Astra', 'GPT-6.2 Sol', 'GPT-6 Luna', 'o3', 'o4-mini',
  'Gemini 4 Neon', 'Gemini 4 Hydrogen', 'Gemini 4 Carbon',
  'Antigravity / gemini-4-neon-xhigh', 'Antigravity / claude-opus-4-6',
  'DeepSeek V4.1 Flash', 'GLM-5.3',
  'Qwen3.8-Flash-Next', 'Qwen4-35B-A3B', 'Inkling-2-Mini',
  'FutureCorp / Nova-9',
];
const GREYS = new Set(['#8b8680', '#6b6860', '#d8d4cc', '#9a9385', '#8f887b']);
const seen = {};
for (const m of models) {
  const c = mColor(m);
  assert.match(c, /^#[0-9a-f]{6}$/i, m + ' -> ' + c);
  assert.equal(GREYS.has(c.toLowerCase()), false, m + ' resolved to grey ' + c);
  seen[m] = c.toLowerCase();
}
for (const req of ['Fable 5.2', 'Fable 5.1', 'Opus 5.5', 'Sonnet 5.5', 'Haiku 5.5', 'GPT-6.3 Astra', 'Gemini 4 Neon', 'Qwen4-35B-A3B', 'Inkling-2-Mini']) {
  assert.ok(MODEL_COLORS[req], 'MODEL_COLORS missing explicit entry for ' + req);
}
assert.notEqual(seen['Antigravity / gemini-4-neon-xhigh'], seen['Gemini 4 Neon'],
  'Antigravity Gemini and Google AI Ultra Gemini must differ in /classic');
assert.notEqual(seen['Opus 5.5'], seen['Fable 5.2']);
assert.notEqual(seen['DeepSeek V4.1 Flash'], seen['GLM-5.3']);
assert.notEqual(seen['Qwen3.8-Flash-Next'], seen['Inkling-2-Mini']);
console.log('OK');
"""
        proc = subprocess.run(["node", "-e", check], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
