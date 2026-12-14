"""Centralized provider and model-family registry. No I/O, no DB imports.

One declarative entry per provider defines its canonical id, display name,
legend group, quota-window semantics, event-table provider aliases, sort order,
and frontend color token. Backend routes (pricing, provider_usage, runway,
binding_rate, now, today) read from this module; test_provider_registry_parity
enforces parity with static/next/js/palette.js, tokenfold.css, and /classic.
"""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    display_name: str
    group: str
    color_token: str
    sort_order: int
    quota_provider: str | None = None
    event_providers: tuple[str, ...] = ()
    auto_binds: bool = True
    reportable_snapshot: bool = False
    is_antigravity: bool = False


_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        id="claude",
        display_name="Claude",
        group="Anthropic",
        color_token="--p-anthropic",
        sort_order=10,
        quota_provider="claude",
        event_providers=("anthropic",),
        auto_binds=True,
    ),
    ProviderSpec(
        id="anthropic",
        display_name="Anthropic",
        group="Anthropic",
        color_token="--p-anthropic",
        sort_order=11,
        quota_provider="claude",
    ),
    ProviderSpec(
        id="codex",
        display_name="Codex",
        group="OpenAI",
        color_token="--p-openai",
        sort_order=20,
        quota_provider="codex",
        event_providers=("openai-codex",),
        auto_binds=True,
        reportable_snapshot=True,
    ),
    ProviderSpec(
        id="openai-codex",
        display_name="OpenAI Codex",
        group="OpenAI",
        color_token="--p-openai",
        sort_order=21,
        quota_provider="codex",
    ),
    ProviderSpec(
        id="openai",
        display_name="OpenAI",
        group="OpenAI",
        color_token="--p-openai",
        sort_order=22,
    ),
    ProviderSpec(
        id="opencode-go",
        display_name="OpenCode Go",
        group="OpenCode Go",
        color_token="--p-opencode-go",
        sort_order=30,
        quota_provider="opencode-go",
        event_providers=("opencode-go",),
        auto_binds=True,
        reportable_snapshot=True,
    ),
    ProviderSpec(
        id="opencode-zen",
        display_name="OpenCode Zen",
        group="OpenCode Zen",
        color_token="--p-opencode-zen",
        sort_order=31,
        event_providers=("opencode", "opencode-zen"),
        auto_binds=False,
        reportable_snapshot=True,
    ),
    ProviderSpec(
        id="opencode",
        display_name="OpenCode Zen",
        group="OpenCode Zen",
        color_token="--p-opencode-zen",
        sort_order=32,
    ),
    ProviderSpec(
        id="google-ai-ultra",
        display_name="Google AI Ultra",
        group="Google AI Ultra",
        color_token="--p-google-ultra",
        sort_order=40,
        quota_provider="google-ai-ultra",
        event_providers=("google-ai-ultra",),
        auto_binds=True,
        reportable_snapshot=True,
    ),
    ProviderSpec(
        id="antigravity-gemini",
        display_name="Antigravity Gemini",
        group="Antigravity",
        color_token="--p-antigravity",
        sort_order=50,
        quota_provider="antigravity-gemini",
        auto_binds=False,
        is_antigravity=True,
    ),
    ProviderSpec(
        id="antigravity-claude-gpt",
        display_name="Antigravity Claude/GPT",
        group="Antigravity",
        color_token="--p-antigravity-3p",
        sort_order=51,
        quota_provider="antigravity-claude-gpt",
        auto_binds=False,
        is_antigravity=True,
    ),
    ProviderSpec(
        id="antigravity",
        display_name="Antigravity",
        group="Antigravity",
        color_token="--p-antigravity",
        sort_order=52,
        auto_binds=False,
        is_antigravity=True,
    ),
    ProviderSpec(
        id="fw01",
        display_name="Local GPU (Kiln)",
        group="Local GPU",
        color_token="--p-local-gpu",
        sort_order=60,
        auto_binds=False,
    ),
    ProviderSpec(
        id="kiln",
        display_name="Local GPU (Kiln)",
        group="Local GPU",
        color_token="--p-local-gpu",
        sort_order=61,
        auto_binds=False,
    ),
    ProviderSpec(
        id="redarch-local",
        display_name="RedArch Local",
        group="Local GPU",
        color_token="--p-redarch-local",
        sort_order=62,
        auto_binds=False,
    ),
    ProviderSpec(
        id="google",
        display_name="Google",
        group="Google",
        color_token="--p-google",
        sort_order=70,
        auto_binds=False,
    ),
    ProviderSpec(
        id="openrouter",
        display_name="OpenRouter",
        group="OpenRouter",
        color_token="--p-openrouter",
        sort_order=80,
        auto_binds=False,
    ),
    ProviderSpec(
        id="huggingface",
        display_name="Hugging Face",
        group="Hugging Face",
        color_token="--p-huggingface",
        sort_order=81,
        auto_binds=False,
    ),
    ProviderSpec(
        id="unknown",
        display_name="Unknown",
        group="Other",
        color_token="--m-other",
        sort_order=99,
        auto_binds=False,
    ),
)

PROVIDERS: dict[str, ProviderSpec] = {spec.id: spec for spec in _SPECS}

# Canonical display names used when qualifying Pi / Antigravity rows.
PROVIDER_DISPLAY: dict[str, str] = {spec.id: spec.display_name for spec in _SPECS}

# Quota providers that may appear in /api/runway windows[] and /api/runway/trajectory.
QUOTA_PROVIDER_SPECS: tuple[ProviderSpec, ...] = tuple(
    spec for spec in _SPECS if spec.quota_provider == spec.id
)
QUOTA_PROVIDER_IDS: tuple[str, ...] = tuple(spec.id for spec in QUOTA_PROVIDER_SPECS)
QUOTA_PROVIDER_LABELS: dict[str, str] = {
    spec.id: spec.display_name for spec in QUOTA_PROVIDER_SPECS if spec.id != "claude"
}

# Providers accepted by POST /api/provider-usage (non-Antigravity shape).
REPORTABLE_SNAPSHOT_PROVIDERS: tuple[str, ...] = tuple(
    spec.id for spec in _SPECS if spec.reportable_snapshot
)

# Event-table provider ids that count toward each reportable provider's spend.
PROVIDER_EVENT_IDS: dict[str, tuple[str, ...]] = {
    spec.id: spec.event_providers
    for spec in _SPECS
    if spec.reportable_snapshot and spec.event_providers
}

# Antigravity quota provider id -> display name.
ANTIGRAVITY_PROVIDERS: dict[str, str] = {
    spec.id: spec.display_name
    for spec in _SPECS
    if spec.is_antigravity and spec.quota_provider == spec.id
}

# Reverse map from display name (lowercase) -> canonical provider id.
_DISPLAY_TO_ID: dict[str, str] = {}
for _spec in _SPECS:
    _DISPLAY_TO_ID.setdefault(_spec.display_name.lower(), _spec.id)
    _DISPLAY_TO_ID.setdefault(_spec.id.lower(), _spec.id)

# Canonical model families shared with static/next/js/palette.js.
MODEL_FAMILIES: tuple[str, ...] = (
    "opus",
    "fable",
    "sonnet",
    "haiku",
    "gpt",
    "gemini",
    "antigravity",
    "antigravity-3p",
    "deepseek",
    "glm",
    "qwen",
    "inkling",
)

_GPT_RE = re.compile(r"(?:gpt|codex|chatgpt|\bo[134](?:\b|-)|\b(?:astra|luna|sol)\b)")


def provider_id(display_or_id: str | None) -> str:
    """Resolve a provider display name or raw id to its canonical lowercase id."""
    low = (display_or_id or "").strip().lower()
    if not low:
        return "unknown"
    return _DISPLAY_TO_ID.get(low, low.replace(" ", "-"))


def provider_display(raw_id: str | None) -> str:
    """Human-readable display name for a provider id."""
    low = (raw_id or "").strip().lower()
    if not low:
        return "Unknown"
    spec = PROVIDERS.get(low)
    if spec is not None:
        return spec.display_name
    return low.replace("_", "-").replace("-", " ").title()


def quota_provider_for_event(source_client: str | None, provider: str | None) -> str | None:
    """Map an events row's (source_client, provider) to its quota provider id."""
    if source_client == "antigravity":
        return "antigravity"
    if source_client != "pi-agent":
        return "claude"
    low = (provider or "").strip().lower()
    if low == "anthropic":
        return "claude"
    if low in ("openai-codex", "codex"):
        return "codex"
    if low == "opencode-go":
        return "opencode-go"
    if low == "google-ai-ultra":
        return "google-ai-ultra"
    return None


def auto_binds(provider: str | None) -> bool:
    """True when a provider's long windows may take the Runway hero automatically."""
    low = (provider or "").strip().lower()
    if not low:
        return True
    if low.startswith("antigravity"):
        return False
    spec = PROVIDERS.get(low)
    return True if spec is None else spec.auto_binds


def window_id_pattern() -> re.Pattern:
    """Regex matching every valid /api/runway/trajectory window id."""
    escaped = "|".join(re.escape(pid) for pid in QUOTA_PROVIDER_IDS)
    return re.compile(rf"^(?:{escaped}):[a-z0-9_:\-]{{1,64}}$")


def model_family(model: str | None, provider: str | None = None) -> str:
    """Classify a model name (+ optional provider) into a canonical color family."""
    raw = (model or "").strip()
    low = raw.lower()
    prov = (provider or "").strip().lower()
    if not prov and " / " in raw:
        prov = raw.split(" / ", 1)[0].strip().lower()
    elif not prov and "/" in raw:
        prov = raw.split("/", 1)[0].strip().lower()

    if prov.startswith("antigravity"):
        return "antigravity" if "gemini" in low else "antigravity-3p"
    if "opus" in low:
        return "opus"
    if "fable" in low:
        return "fable"
    if "sonnet" in low:
        return "sonnet"
    if "haiku" in low:
        return "haiku"
    if "deepseek" in low:
        return "deepseek"
    if "glm" in low:
        return "glm"
    if "gemini" in low:
        return "gemini"
    if "qwen" in low:
        return "qwen"
    if "inkling" in low:
        return "inkling"
    if _GPT_RE.search(low):
        return "gpt"
    if prov in ("google-ai-ultra", "google"):
        return "gemini"
    if prov in ("openai-codex", "openai", "codex"):
        return "gpt"
    if prov == "opencode-go":
        return "deepseek"
    if prov in ("fw01", "kiln", "local gpu (kiln)", "local gpu", "redarch-local"):
        return "qwen"
    return "unknown"
