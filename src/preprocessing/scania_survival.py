"""Finite-horizon labels for Scania's legacy quantile-bin survival datasets."""
from bisect import bisect_right
from math import isfinite


def saved_horizon(state, edges):
    """The last numerical bin edge can include 0.001 of search padding."""
    h = state.get("T_max", state.get("global_T_max", edges[-1]))
    if "global_T_max" in state and float(state["global_T_max"]) != float(h):
        raise ValueError("Conflicting Scania label horizons in preprocessor state")
    return float(h)


def administrative_label(elapsed, event, horizon):
    """Decide whether repair was observed BEFORE bounding the time."""
    if not (isfinite(horizon) and horizon > 0 and isfinite(elapsed) and elapsed > 0):
        raise ValueError("Expected positive finite duration and horizon")
    if event not in (0, 1):
        raise ValueError("Expected a binary event indicator")
    return min(elapsed, horizon), int(event and elapsed <= horizon)


def survival_target(elapsed, event, edges, horizon):
    if len(edges) < 2 or edges[0] != 0 or not edges[-2] < horizon <= edges[-1]:
        raise ValueError("Label horizon must lie in the last bin")
    y, d = administrative_label(elapsed, event, horizon)
    # Retain the original interior boundary convention and close the last bin.
    return y, d, min(bisect_right(edges, y) - 1, len(edges) - 2)


def followup(vehicle, landmark=None, origin=0.0):
    """Return the unbounded duration on the requested clock for fitting or labeling."""
    times = vehicle.get("time_raw", ())
    event = vehicle.get("repair_flag", 0)
    end = vehicle.get("tte")
    if landmark is None:
        # The study endpoint includes follow-up after the last sensor reading.
        if end is None:
            end = vehicle.get("T_observed")
        if end is None:
            raise ValueError("Missing study endpoint. Row count is not a duration.")
        return float(end) - origin, event

    # Keep the sampled-landmark protocol's censoring at the last recorded reading.
    if not len(times) or (event and end is None):
        raise ValueError("Missing landmark timestamps or repair time")
    stop = float(end) if event else float(times[-1])
    elapsed = stop - float(times[landmark])
    # Preserve the legacy zero-duration convention on very short histories.
    return (1e-5 if elapsed == 0 else elapsed), event


def absolute_target(vehicle, edges, horizon, origin=0.0):
    return survival_target(*followup(vehicle, origin=origin), edges, horizon)


def absolute_prefix(vehicle, stop, horizon, origin=0.0):
    """Keep only records up to both the selected observation and absolute horizon."""
    times = vehicle.get("time_raw", ())
    if len(times):
        stop = min(stop, bisect_right(times, origin + horizon))
        if not stop:
            raise ValueError("No observations by the study horizon")
    elif followup(vehicle, origin=origin)[0] > horizon:
        raise ValueError("Need timestamps to restrict an out-of-horizon history")
    return vehicle["seq"][:stop]
