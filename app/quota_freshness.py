"""Shared inference policy; receipt success is never a quota observation."""
import math

QUOTA_STALE_AFTER_S = 3600
MAX_OBSERVATION_AGE_S = 24 * 3600
MAX_CLOCK_SKEW_S = 300


def _finite_pos(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0)


def fresh_observation(observed, now):
    return (_finite_pos(observed)
            and 0 <= now - observed <= QUOTA_STALE_AFTER_S)


def quota_window_valid(observed, now, reset, start):
    """Only a current window containing a recent observation supports inference."""
    return (fresh_observation(observed, now)
            and all(not isinstance(v, bool) and isinstance(v, (int, float))
                    and math.isfinite(v) for v in (reset, start))
            and reset > now and start < observed < reset)


def quota_window_state(observed, now, reset, duration):
    """Canonical window validity status shared by all OAuth read surfaces.

    Returns one of:
      'valid'   current window with a fresh observation (<= QUOTA_STALE_AFTER_S)
      'stale'   current window with an aged observation (<= MAX_OBSERVATION_AGE_S)
      'expired' window already reset (reset <= now) or observation > MAX_OBSERVATION_AGE_S
      'invalid' missing/non-finite timestamps, future observation, or outside window
    """
    has_reset = _finite_pos(reset)
    has_duration = _finite_pos(duration)
    if has_reset and reset <= now:
        return "expired"
    if not _finite_pos(observed):
        return "invalid"
    age = now - observed
    if age < 0:
        return "invalid"
    if age > MAX_OBSERVATION_AGE_S:
        return "expired"
    if not (has_reset and has_duration):
        return "invalid"
    start = reset - duration
    if not (start < observed < reset):
        return "invalid"
    if age <= QUOTA_STALE_AFTER_S:
        return "valid"
    return "stale"
