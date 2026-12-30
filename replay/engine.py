"""Separate the online replay from retrospective scoring and cost accounting."""

import math

import numpy as np

from stale.data import DAY, FEATURES, TIME, Y
from stale.splits import chronological

from .drift import Monitor
from .learning import WEEK, slice_time
from .policies import Track, choose, evaluate, loss, validate

POLICIES = ("static", "periodic", "adaptive")


def simulate(df, initial, meta, cfg, fast=False):
    validate(cfg)
    parts, cuts = chronological(df, meta["config"])
    deploy = cuts["deployment_start"]
    lag = math.ceil(meta["config"]["label_delay_days"] * DAY / WEEK)
    val = df.iloc[parts["validation"]]
    scores = initial.score(val[FEATURES])
    reference = evaluate(val[Y].to_numpy(), scores, initial.cutoff)
    monitor = Monitor(val[FEATURES], scores, cfg["drift"])
    tracks = [Track(s, p, initial) for s in cfg["scenarios"] for p in POLICIES]
    released = {}
    drift = []
    windows = []
    previous_alert = False
    timeline = df[TIME].to_numpy()
    unique_fits = []
    for week, now in enumerate(range(deploy, int(timeline[-1]) + 1, WEEK), 1):
        end = now + WEEK
        print(f"Replay week {week}, start {now}", flush=True)
        eligible = now - lag * WEEK
        history = df.iloc[: timeline.searchsorted(eligible)]
        # Score stored predictions only when the entire window's labels have matured.
        index = week - lag - 1
        shared = {}
        if index >= 1:
            start = deploy + (index - 1) * WEEK
            observed = slice_time(history, start, start + WEEK)[Y].to_numpy()
        for track in tracks:
            matured = released.setdefault((track.scenario, track.policy), {})
            if index >= 1:
                version, cutoff, pred = track.predictions[index - 1]
                if version not in shared:
                    shared[version] = dict(
                        week=index, version=version, **evaluate(observed, pred, cutoff)
                    )
                matured[index] = shared[version]
            choose(
                track,
                week,
                now,
                history,
                lag,
                previous_alert,
                matured,
                reference,
                cfg,
                meta,
                shared,
                fast,
            )
        if "candidate" in shared:
            unique_fits.append(shared["candidate"][1])
        # Current-window features arrive after decisions. No labels in this interface.
        features = slice_time(df, now, end)[FEATURES]
        live = {}
        for track in tracks:
            m = track.model
            if m.version not in live:
                live[m.version] = m.score(features)
            track.predictions.append((m.version, m.cutoff, live[m.version]))
        signals = monitor.compare(features, live[initial.version])
        previous_alert = any(x["alert"] for x in signals)
        drift.extend(dict(week=week, start=now, rows=len(features), **x) for x in signals)
        windows.append(
            {
                "week": week,
                "start": now,
                "end_exclusive": end,
                "drift_alert": previous_alert,
                "alerts": sum(x["alert"] for x in signals),
                "mean_frozen_score": float(live[initial.version].mean()) if len(features) else None,
            }
        )
    return tracks, windows, drift, reference, unique_fits


def retrospective(df, simulation, cfg):
    tracks, windows, drift, reference, unique_fits = simulation
    y = [slice_time(df, w["start"], w["end_exclusive"])[Y].to_numpy() for w in windows]
    actual = np.concatenate(y)
    rows, decisions, totals = [], [], []
    for tr in tracks:
        cost = cfg["scenarios"][tr.scenario]
        tags = {"scenario": tr.scenario, "policy": tr.policy}
        scores, flags = [], []
        for w, labels, (version, threshold, pred), dec in zip(
            windows, y, tr.predictions, tr.decisions, strict=True
        ):
            m = evaluate(labels, pred, threshold)
            errors = loss(m, cost)
            rows.append(
                dict(
                    **tags,
                    **w,
                    version=version,
                    **m,
                    error_cost=errors,
                    fit_cost=dec["fit_cost"],
                    total_cost=errors + dec["fit_cost"],
                )
            )
            decisions.append(
                dict(
                    **dec,
                    retrospective_error_cost=errors,
                    retrospective_total_cost=errors + dec["fit_cost"],
                )
            )
            scores.append(pred)
            flags.append(pred >= threshold)
        # Thresholds can differ by week. Pool decisions for the confusion matrix,
        # and unthresholded scores for ranking metrics.
        pooled = evaluate(actual, np.concatenate(scores), 0.5)
        binary = evaluate(actual, np.concatenate(flags).astype(float), 0.5)
        for k in ("tn", "fp", "fn", "tp", "precision", "recall", "f1"):
            pooled[k] = binary[k]
        del pooled["threshold"]
        fits = sum(d["attempt"] for d in tr.decisions)
        fit_cost = fits * cost["fit"]
        total = loss(pooled, cost) + fit_cost
        totals.append(
            dict(
                **tags,
                **pooled,
                attempts=fits,
                replacements=sum(d["adopted"] for d in tr.decisions),
                fit_seconds=sum(d["fit_seconds"] for d in tr.decisions),
                fn_cost=pooled["fn"] * cost["miss"],
                fp_cost=pooled["fp"] * cost["alert"],
                fit_cost=fit_cost,
                total_cost=total,
            )
        )
    baseline = {t["scenario"]: t["total_cost"] for t in totals if t["policy"] == "static"}
    for t in totals:
        t["savings_vs_static"] = baseline[t["scenario"]] - t["total_cost"]
    return {
        "windows": rows,
        "decisions": decisions,
        "drift": drift,
        "policies": totals,
        "reference": reference,
        "unique_fits": len(unique_fits),
        "unique_fit_seconds": sum(unique_fits),
    }


def verify(result, expected):
    for t in result["policies"]:
        rows = [
            r
            for r in result["windows"]
            if (r["scenario"], r["policy"]) == (t["scenario"], t["policy"])
        ]
        for k in ("rows", "fraud", "tp", "tn", "fp", "fn", "total_cost"):
            if not math.isclose(sum(r[k] for r in rows), t[k]):
                raise ValueError(f"Weekly totals disagree for {k}")
        if t["rows"] != expected["rows"] or t["fraud"] != expected["fraud"]:
            raise ValueError("Replay population mismatch with Batch A")
        if t["policy"] == "static":
            for k in ("tp", "tn", "fp", "fn", "average_precision", "roc_auc"):
                if t[k] == expected[k]:
                    continue
                if None in (t[k], expected[k]) or not math.isclose(t[k], expected[k], abs_tol=1e-7):
                    raise ValueError(f"Frozen model mismatch with Batch A for {k}")
