"""Shared display rules for provider history and Runway. Claude has its own rules."""
from bisect import bisect_left, bisect_right
from decimal import Decimal
from operator import itemgetter

from .limit_compaction import ANCHOR_JITTER_S
from .limit_readings import RESET_JUMP_S, _floor_to_minute_or_none as _floor, detect_resets
from .limit_trends import downsample

TRAJECTORY_MAX_POINTS = 400
MIN_DROP = Decimal("0.1")
# Six missing ten-minute heartbeats indicate a break in coverage. Check the
# original rows, not the larger distances between sampled chart points.
GAP_S = 3600
_FETCHED = itemgetter("fetched_epoch")


def provider_resets(rows, *, early_only):
    """Require a visible fall. Classify and merge at full precision before rounding."""
    resets = []
    for event in detect_resets(rows):
        before, after = event["utilization_before"], event["utilization_after"]
        # A moving idle anchor can jump at each poll. Decimal subtraction keeps
        # an exact tenth such as 10.1 to 10.0 on the visible side of the cutoff.
        if Decimal(str(before)) - Decimal(str(after)) < MIN_DROP:
            continue
        t = event["at_epoch"]
        if resets and t - resets[-1]["at_epoch"] <= RESET_JUMP_S:
            # Keep the time of the first drop and the lowest reported level.
            first = resets[-1]
            if after < first["utilization_after"]:
                first["utilization_after"] = after
                first["resets_at_epoch_after"] = event["resets_at_epoch_after"]
            continue
        # detect_resets already floors the anchor in its public event fields.
        previous = rows[bisect_left(rows, t, key=_FETCHED) - 1]
        early = t < previous["resets_at_epoch"] - ANCHOR_JITTER_S
        resets.append({**event, "early": early})
    return [e for e in resets if not early_only or e["early"]]


def _sample_indices(rows, resets, gaps=()):
    if len(rows) <= TRAJECTORY_MAX_POINTS:
        return range(len(rows))
    keep = {0, len(rows) - 1}
    for event in resets:
        i = bisect_left(rows, event["at_epoch"], key=_FETCHED)
        keep.update((max(0, i - 1), i))
    for i in gaps:
        keep.update((i - 1, i))
    if len(keep) >= TRAJECTORY_MAX_POINTS - 1:
        return downsample(sorted(keep), TRAJECTORY_MAX_POINTS)
    others = [i for i in range(len(rows)) if i not in keep]
    keep.update(downsample(others, TRAJECTORY_MAX_POINTS - len(keep)))
    return sorted(keep)


def history_series(rows, resets):
    gaps = [i for i in range(1, len(rows))
            if _FETCHED(rows[i]) - _FETCHED(rows[i - 1]) > GAP_S]
    series = []
    gaps_seen = 0
    for i in _sample_indices(rows, resets, gaps):
        row = rows[i]
        point = {"fetched_epoch": _floor(row["fetched_epoch"]),
                 "utilization": row["utilization"],
                 "resets_at_epoch": _floor(row["resets_at_epoch"])}
        # Even when the chart cannot keep every gap edge, never bridge a gap.
        gap_count = bisect_right(gaps, i)
        if gap_count > gaps_seen:
            point["gap_before"] = True
            gaps_seen = gap_count
        series.append(point)
    return series


def trajectory_points(rows, resets):
    # uPlot needs increasing x values. Keep the last poll per minute only
    # after detection. Each event still maps to its own minute for sampling.
    by_minute = {_floor(_FETCHED(row)): row for row in rows}
    points = list(by_minute.values())
    return [[_floor(_FETCHED(points[i])), points[i]["utilization"]]
            for i in _sample_indices(points, resets)]
