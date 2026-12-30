"""Small label-free distribution summaries with a fixed historical reference."""

import numpy as np

from stale.data import AMOUNT, CATS


def frequencies(series):
    # Missingness has its own signal. Compare observed values only.
    return series.dropna().value_counts(normalize=True).to_dict()


def tv(left, right):
    if not left or not right:
        return None
    return float(sum(abs(left.get(k, 0) - right.get(k, 0)) for k in left.keys() | right.keys()) / 2)


def bins(x):
    # Use right-closed bins. Constant references retain bins on both sides.
    edges = np.unique(np.quantile(x, np.arange(1, 10) / 10))
    if len(edges) == 1:
        edges = np.array([np.nextafter(float(edges[0]), -np.inf), edges[0]])
    return edges


def proportions(x, edges):
    counts = np.bincount(np.searchsorted(edges, x, side="left"), minlength=len(edges) + 1)
    p = counts / counts.sum()
    p = np.maximum(p, 1e-6)
    return p / p.sum()


def psi(ref, new):
    return float(np.sum((new - ref) * np.log(new / ref)))


class Monitor:
    def __init__(self, frame, scores, settings):
        self.cfg = settings
        self.numeric = {}
        for name, x in [(AMOUNT, frame[AMOUNT].to_numpy()), ("frozen_score", scores)]:
            edges = bins(x)
            self.numeric[name] = edges, proportions(x, edges)
        self.categorical = {k: frequencies(frame[k]) for k in CATS}
        self.missing = {k: float(frame[k].isna().mean()) for k in CATS}

    def compare(self, frame, frozen_scores):
        if not len(frame):
            return []
        rows = []

        def add(field, stat, value, **extra):
            limit = self.cfg[stat]
            rows.append(
                dict(
                    field=field,
                    statistic=stat,
                    value=value,
                    limit=limit,
                    alert=bool(
                        len(frame) >= self.cfg["min_rows"] and value is not None and value >= limit
                    ),
                    **extra,
                )
            )

        for name, x in [(AMOUNT, frame[AMOUNT].to_numpy()), ("frozen_score", frozen_scores)]:
            edges, ref = self.numeric[name]
            add(name, "psi", psi(ref, proportions(x, edges)))
        for col, ref in self.categorical.items():
            add(col, "total_variation", tv(ref, frequencies(frame[col])))
            rate = float(frame[col].isna().mean())
            add(
                col,
                "missing_delta",
                abs(rate - self.missing[col]),
                reference_rate=self.missing[col],
                current_rate=rate,
            )
        return rows
