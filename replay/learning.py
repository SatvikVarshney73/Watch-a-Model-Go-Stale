"""A candidate uses only the prefix of transactions with released labels."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import xgboost as xgb

from stale.data import DAY, TIME, Y
from stale.model import fit_encoder, threshold, transform

WEEK = DAY * 7


@dataclass
class Model:
    version: str
    encoder: object
    booster: object
    cutoff: float
    rounds: int

    def score(self, features):
        if not len(features):
            return np.empty(0, dtype=np.float32)
        return self.booster.inplace_predict(transform(features, self.encoder))


def slice_time(history, start, end):
    lo, hi = history[TIME].to_numpy().searchsorted([start, end], side="left")
    return history.iloc[lo:hi]


def portions(history, asof, delay, weeks):
    # Only released labels, including those used for tuning and the final audit.
    end = asof - delay
    if len(history) and int(history[TIME].iloc[-1]) >= end:
        raise ValueError("Unreleased labels supplied to challenger")
    audit_start = end - WEEK
    tune_end = audit_start - delay
    tune_start = tune_end - WEEK
    train_end = tune_start - delay
    train_start = train_end - weeks * WEEK
    bounds = {
        "train_start": train_start,
        "train_end": train_end,
        "tune_start": tune_start,
        "tune_end": tune_end,
        "audit_start": audit_start,
        "audit_end": end,
    }
    train = slice_time(history, train_start, train_end)
    tune = slice_time(history, tune_start, tune_end)
    audit = slice_time(history, audit_start, end)
    bounds.update(train_rows=len(train), tune_rows=len(tune), audit_rows=len(audit))
    return train, tune, audit, bounds


def fit_candidate(train, tune, week, meta, fast):
    t = perf_counter()
    cfg = meta["config"]
    params = dict(meta["xgb_params"])
    threads = cfg["threads"]
    params["nthread"] = threads
    if fast:
        params["max_depth"] = 3
    enc = fit_encoder(train, cfg["max_categories"])

    def matrix(frame):
        return xgb.DMatrix(transform(frame, enc), label=frame[Y].to_numpy(), nthread=threads)

    dt, dv = matrix(train), matrix(tune)
    booster = xgb.train(
        params,
        dt,
        num_boost_round=12 if fast else cfg["rounds"],
        evals=[(dv, "tune")],
        early_stopping_rounds=4 if fast else cfg["patience"],
        verbose_eval=False,
    )
    best = booster.best_iteration + 1
    booster = booster[:best]
    cutoff = threshold(tune[Y].to_numpy(), booster.predict(dv))
    return Model(f"week_{week}", enc, booster, cutoff, best), perf_counter() - t
