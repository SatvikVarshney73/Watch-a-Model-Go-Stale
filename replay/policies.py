"""Decisions use only past drift and predictions with released labels."""

import math
from dataclasses import dataclass, field

from sklearn.metrics import auc, precision_recall_curve

from stale.data import FEATURES, Y
from stale.model import metrics

from .learning import WEEK, fit_candidate, portions


def evaluate(y, score, cutoff):
    if not len(y):
        return {
            "rows": 0,
            "fraud": 0,
            "tn": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "threshold": cutoff,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "average_precision": None,
            "pr_auc": None,
            "status": "empty",
        }
    result = metrics(y, score, cutoff)
    if result["fraud"] in (0, len(y)):
        result.update(status="no_positives" if not result["fraud"] else "no_negatives", pr_auc=None)
    else:
        precision, recall, _ = precision_recall_curve(y, score)
        result.update(status="ok", pr_auc=float(auc(recall, precision)))
    return result


def loss(m, cost):
    return m["fn"] * cost["miss"] + m["fp"] * cost["alert"]


def reason_to_fit(policy, week, last_attempt, signal, reference, drift, cost, cfg):
    if policy == "static":
        return False, "frozen"
    if policy == "periodic":
        due = week > 1 and (week - 1) % cfg["period_weeks"] == 0
        return due, "scheduled" if due else "between_intervals"
    if week - last_attempt < cfg["cooldown_weeks"]:
        return False, "cooldown"
    if not signal or not signal["rows"]:
        return False, "waiting_for_mature_history"
    recent = loss(signal, cost)
    if (
        not drift
        and recent / signal["rows"]
        <= cfg["error_ratio"] * loss(reference, cost) / reference["rows"]
    ):
        return False, "no_signal"
    if recent * cfg["recoverable_share"] * cfg["horizon_weeks"] <= cost["fit"]:
        return False, "estimated_recovery_below_cost"
    return True, "drift" if drift else "delayed_loss"


@dataclass
class Track:
    scenario: str
    policy: str
    model: object
    last_attempt: int = -100000
    predictions: list = field(default_factory=list)
    decisions: list = field(default_factory=list)


def choose(
    track, week, now, history, lag, previous_drift, matured, reference, cfg, meta, shared, fast
):
    # The latest released week is held back for comparing challenger and incumbent.
    # Use only the previous eligible week of live errors in the pre-screen.
    cost = cfg["scenarios"][track.scenario]
    signal = matured.get(week - lag - 2)
    latest = matured.get(week - lag - 1)
    before = track.model
    if signal and signal["version"] != before.version:
        signal = None
    fit, trigger = reason_to_fit(
        track.policy, week, track.last_attempt, signal, reference, previous_drift, cost, cfg
    )
    row = {
        "policy": track.policy,
        "scenario": track.scenario,
        "week": week,
        "asof": now,
        "history_end_exclusive": now - lag * WEEK,
        "incumbent": before.version,
        "previous_drift": previous_drift,
        "signal_week": signal["week"] if signal else None,
        "signal_cost": loss(signal, cost) if signal else None,
        "reference_cost_per_row": loss(reference, cost) / reference["rows"],
        "projected_recovery": loss(signal, cost) * cfg["recoverable_share"] * cfg["horizon_weeks"]
        if signal
        else None,
        "trigger": trigger,
        "attempt": False,
        "adopted": False,
        "fit_seconds": 0.0,
        "fit_cost": 0,
        "reason": trigger,
    }
    for stat in (
        "week",
        "version",
        "rows",
        "fraud",
        "fn",
        "fp",
        "recall",
        "precision",
        "average_precision",
        "f1",
    ):
        row["released_" + stat] = latest[stat] if latest else None
    if fit:
        train, tune, audit, bounds = portions(history, now, lag * WEEK, cfg["rolling_weeks"])
        row.update(bounds)
        if any(f[Y].nunique() != 2 for f in (train, tune, audit)):
            row["reason"] = "insufficient_classes_in_history"
        else:
            # Same dated fit for every scenario. Charge it to each independent policy.
            if "candidate" not in shared:
                shared["candidate"] = fit_candidate(train, tune, week, meta, fast)
            candidate, seconds = shared["candidate"]

            def audit_loss(model):
                k = ("audit", model.version)
                if k not in shared:
                    shared[k] = evaluate(
                        audit[Y].to_numpy(), model.score(audit[FEATURES]), model.cutoff
                    )
                return loss(shared[k], cost)

            old, new = audit_loss(before), audit_loss(candidate)
            benefit = (old - new) * cfg["gain_discount"] * cfg["horizon_weeks"]
            take = track.policy == "periodic" or benefit > cost["fit"]
            row.update(
                attempt=True,
                fit_cost=cost["fit"],
                fit_seconds=seconds,
                candidate=candidate.version,
                candidate_rounds=candidate.rounds,
                candidate_threshold=candidate.cutoff,
                incumbent_audit_cost=old,
                challenger_audit_cost=new,
                expected_gross_gain=benefit,
                adopted=take,
                reason="scheduled_replacement"
                if track.policy == "periodic"
                else ("expected_gain_covers_fit" if take else "rejected_after_audit"),
            )
            track.last_attempt = week
            if take:
                track.model = candidate
    row.update(version=track.model.version, threshold=track.model.cutoff, rounds=track.model.rounds)
    track.decisions.append(row)


def validate(cfg):
    for k in ("rolling_weeks", "period_weeks", "cooldown_weeks", "horizon_weeks"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"Expected a positive integer for {k}")
    if not (
        0 <= cfg["recoverable_share"] <= 1
        and 0 <= cfg["gain_discount"] <= 1
        and math.isfinite(cfg["error_ratio"])
        and cfg["error_ratio"] > 0
    ):
        raise ValueError("Invalid gain or signal assumptions")
    if "base" not in cfg["scenarios"]:
        raise ValueError("A base scenario is required")
    for cost in cfg["scenarios"].values():
        if any(not math.isfinite(cost[k]) or cost[k] < 0 for k in ("miss", "alert", "fit")):
            raise ValueError("Costs must be finite and nonnegative")
    for k in ("psi", "total_variation", "missing_delta", "min_rows"):
        if not math.isfinite(cfg["drift"][k]) or cfg["drift"][k] <= 0:
            raise ValueError(f"Invalid drift setting {k}")
