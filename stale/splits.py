"""Strict relative-time holdout and an isolated random diagnostic."""

import numpy as np
from sklearn.model_selection import train_test_split

from .data import DAY, TIME, Y, counts


def chronological(df, cfg):
    ts = df[TIME].to_numpy()
    if len(ts) == 0 or (np.diff(ts) < 0).any():
        raise ValueError("Expected nonempty transactions sorted by time")
    delay = cfg["label_delay_days"] * DAY
    end_train = int(ts[0]) + cfg["train_days"] * DAY
    start_val = end_train + delay
    end_val = start_val + cfg["validation_days"] * DAY
    deploy = end_val + delay
    cuts = [end_train, start_val, end_val, deploy]
    parts = np.split(np.arange(len(ts)), np.searchsorted(ts, cuts, side="left"))
    split = dict(zip(["train", "train_gap", "validation", "validation_gap", "evaluation"], parts))
    for name in ("train", "validation", "evaluation"):
        if not len(split[name]):
            raise ValueError(f"Empty {name}. Check time span, dataset and config.toml.")
    for name in ("train", "validation"):
        if df[Y].iloc[split[name]].nunique() != 2:
            raise ValueError(f"{name} needs both classes for fitting and threshold selection")
    return split, {
        "train_end_exclusive": end_train,
        "validation_start": start_val,
        "validation_end_exclusive": end_val,
        "deployment_start": deploy,
    }


def random_diagnostic(df, chrono, seed):
    # Exactly the same eligible rows and partition sizes. Never feed results back.
    idx = np.concatenate([chrono[s] for s in ("train", "validation", "evaluation")])
    y = df[Y].to_numpy()
    dev, test = train_test_split(
        idx, test_size=len(chrono["evaluation"]), random_state=seed, stratify=y[idx]
    )
    train, val = train_test_split(
        dev, test_size=len(chrono["validation"]), random_state=seed + 1, stratify=y[dev]
    )
    if min(len(np.unique(y[train])), len(np.unique(y[val]))) < 2:
        raise ValueError("Too few examples for the stratified diagnostic")
    return {"train": train, "validation": val, "evaluation": test}


def describe(df, split):
    total = len(df)
    return {
        s: dict(**counts(df.iloc[ix]), fraction_of_all=len(ix) / total) for s, ix in split.items()
    }
