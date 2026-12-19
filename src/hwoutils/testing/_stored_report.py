"""Worst stored-reference ratios of a session, for the pytest terminal summary."""

_WORST: dict[tuple[str, str], tuple[float, str]] = {}


def record(path: str, lane: str | None, ratios: dict[str, float]) -> None:
    """Keep the worst ratio of each stored file and lane.

    Args:
        path: Stored file, as given to ``stored_reference``.
        lane: Lane name, or None for a single-lane file.
        ratios: Each key's worst difference in units of its bound.
    """
    for key, ratio in sorted(ratios.items()):
        slot = (path, lane or "-")
        if slot not in _WORST or ratio > _WORST[slot][0]:
            _WORST[slot] = (float(ratio), key)


def export() -> list[list]:
    """Export the registry as plain lists.

    Returns:
        One ``[path, lane, ratio, key]`` list per stored file and lane.
    """
    return [[p, lane, r, key] for (p, lane), (r, key) in sorted(_WORST.items())]


def merge(rows: list[list]) -> None:
    """Fold exported rows (from an xdist worker) into the registry.

    Args:
        rows: Output of :func:`export` from another process.
    """
    for path, lane, ratio, key in rows:
        if (path, lane) not in _WORST or ratio > _WORST[(path, lane)][0]:
            _WORST[(path, lane)] = (ratio, key)


def lines() -> list[str]:
    """Format the registry for the terminal summary.

    Returns:
        One aligned line per stored file and lane; empty when none ran.
    """
    rows = export()
    if not rows:
        return []
    width = max(len(r[0]) for r in rows)
    return [
        f"{path:<{width}}  {lane:<8}  worst {ratio:.3g} of bound  (key {key})"
        for path, lane, ratio, key in rows
    ]
