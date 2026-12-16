"""Finite-horizon preprocessing candidate for historical Scania labels."""
from math import isfinite
from bisect import bisect_right


def administrative_label(elapsed, event, horizon):
    """Elapsed and horizon use the same time origin. An event at H is observed."""
    if not (isfinite(horizon) and horizon > 0 and isfinite(elapsed) and elapsed > 0):
        raise ValueError("Expected positive finite duration and horizon")
    if event not in (0, 1):
        raise ValueError("Expected a binary event indicator")
    return min(elapsed, horizon), int(event and elapsed <= horizon)


def absolute_target(vehicle, edges, horizon):
    """For archived absolute-time labels only. Do not infer follow-up from row count."""
    if len(edges)<2 or edges[0]!=0 or not edges[-2]<horizon<=edges[-1]:
        raise ValueError("The saved study horizon must lie in the final bin")
    y,d=administrative_label(vehicle['tte'],vehicle['repair_flag'],horizon)
    # Preserve the archived convention at interior boundaries and close the last bin.
    j=min(bisect_right(edges,y)-1,len(edges)-2)
    return y,d,j
