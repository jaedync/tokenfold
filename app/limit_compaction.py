"""Shared policy for OAuth, provider snapshots and offline imports."""

HISTORY_HEARTBEAT_S = 600
ANCHOR_JITTER_S = 60.0
RETENTION_DAYS = 400


def _same_reading(util, reset, row):
    if util != row[1]:
        return False
    if reset is None or row[2] is None:
        return reset is None and row[2] is None
    return abs(reset - row[2]) <= ANCHOR_JITTER_S


def can_move_tail(tail, fetched, util, reset):
    """Compare the two newest (time, utilization, reset, ...) rows, latest first.

    The first and last polls bound a step. Keep both, and retain intermediate
    heartbeats so gaps longer than the poll cadence stay visible.
    """
    return (len(tail) == 2 and fetched > tail[0][0]
            and fetched - tail[1][0] <= HISTORY_HEARTBEAT_S
            and all(_same_reading(util, reset, row) for row in tail))
