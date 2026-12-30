"""Train one pair of baselines, choose validation cutoffs and verify disk reloads."""

import time
import warnings

import joblib
import numpy as np
import xgboost as xgb
from scipy.sparse import csr_matrix, hstack
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder

from .data import AMOUNT, CATS, FEATURES, Y
from .io import commit, read, save, valid, writing

BUNDLE = ["encoding.joblib", "logistic.joblib", "booster.json", "metadata.json"]


def categorical(frame):
    # Keep nulls distinct from previously unseen ordinary values.
    return frame[CATS].fillna("<MISSING>").to_numpy(dtype=object)


def fit_encoder(train, cap):
    encoder = OneHotEncoder(
        max_categories=cap, handle_unknown="ignore", sparse_output=True, dtype=np.float32
    )
    return encoder.fit(categorical(train))


def transform(frame, encoder):
    # log1p is fixed. +1 keeps zero-valued amounts explicit for sparse XGBoost.
    amount = np.log1p(frame[AMOUNT].to_numpy(dtype=np.float64)).astype("float32") + 1
    return hstack(
        (csr_matrix(amount[:, None]), encoder.transform(categorical(frame))),
        format="csr",
        dtype=np.float32,
    )


def threshold(y, score):
    if np.unique(y).size != 2:
        raise ValueError("Need both classes to choose a threshold")
    p, r, t = precision_recall_curve(y, score)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-15)
    # Highest threshold wins an exact tie.
    return float(t[np.flatnonzero(f == f.max())[-1]])


def metrics(y, score, cutoff):
    if not np.isfinite(score).all():
        raise ValueError("Non-finite probability")
    tn, fp, fn, tp = map(int, confusion_matrix(y, score >= cutoff, labels=[0, 1]).ravel())
    both = np.unique(y).size == 2
    return {
        "rows": len(y),
        "fraud": tp + fn,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "threshold": cutoff,
        "average_precision": float(average_precision_score(y, score)) if both else None,
        "roc_auc": float(roc_auc_score(y, score)) if both else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def predict(model, x):
    if isinstance(model, xgb.Booster):
        return model.inplace_predict(x)
    return model.predict_proba(x)[:, 1]


def fit_pair(train, val, cfg, folder):
    enc = fit_encoder(train, cfg["max_categories"])
    x, xv = transform(train, enc), transform(val, enc)
    y, yv = train[Y].to_numpy(), val[Y].to_numpy()
    seed, threads = cfg["seed"], cfg["threads"]
    print(f"  Logistic regression on {x.shape} sparse features ...", flush=True)
    t = time.perf_counter()
    lr = LogisticRegression(solver="liblinear", max_iter=150, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        lr.fit(x, y)
    elapsed_lr = time.perf_counter() - t
    print("  XGBoost CPU hist with validation early stopping ...", flush=True)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "nthread": threads,
        "max_depth": cfg["max_depth"],
        "max_bin": cfg["max_bin"],
        "eta": cfg["learning_rate"],
        "seed": seed,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
    }
    t = time.perf_counter()
    dtrain = xgb.DMatrix(x, label=y, nthread=threads)
    dval = xgb.DMatrix(xv, label=yv, nthread=threads)
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=cfg["rounds"],
        evals=[(dval, "validation")],
        early_stopping_rounds=cfg["patience"],
        verbose_eval=False,
    )
    best = model.best_iteration + 1
    # Save only the best prefix. Native Booster.predict otherwise uses all rounds.
    model = model[:best]
    elapsed_xgb = time.perf_counter() - t
    del dtrain, dval
    scores = {"logistic": predict(lr, xv), "xgboost": predict(model, xv)}
    metadata = {
        "features": FEATURES,
        "categorical": CATS,
        "encoded_width": x.shape[1],
        "encoding": "1+log1p(amount), sparse train-only capped one-hot, unknown ignored",
        "selection": "max validation F1 per model, highest threshold on ties",
        "config": cfg,
        "xgb_params": params,
        "best_rounds": best,
        "thresholds": {m: threshold(yv, s) for m, s in scores.items()},
        "fit_seconds": {"logistic": elapsed_lr, "xgboost": elapsed_xgb},
    }
    for name, obj in [("encoding.joblib", enc), ("logistic.joblib", lr)]:
        with writing(folder / name) as tmp:
            joblib.dump(obj, tmp)
    with writing(folder / "booster.json") as tmp:
        model.save_model(str(tmp))
    save(folder / "metadata.json", metadata)
    return scores


def load_pair(folder, threads):
    # Only load artifacts produced in this local project. joblib requires trusted files.
    enc = joblib.load(folder / "encoding.joblib")
    lr = joblib.load(folder / "logistic.joblib")
    model = xgb.Booster()
    model.load_model(str(folder / "booster.json"))
    model.set_param({"nthread": threads})
    return enc, {"logistic": lr, "xgboost": model}, read(folder / "metadata.json")


def benchmark(df, split, cfg, folder, identity, force=False):
    cache_hit = not force and valid(folder, identity, BUNDLE)
    if cache_hit:
        print("  Verified model cache hit.", flush=True)
    else:
        original = fit_pair(df.iloc[split["train"]], df.iloc[split["validation"]], cfg, folder)
    enc, models, meta = load_pair(folder, cfg["threads"])
    report = {}
    for part in ("validation", "evaluation"):
        frame = df.iloc[split[part]]
        x = transform(frame, enc)
        report[part] = {}
        for name, model in models.items():
            score = predict(model, x)
            if not cache_hit and part == "validation":
                np.testing.assert_allclose(score, original[name], rtol=1e-6, atol=1e-7)
            report[part][name] = metrics(frame[Y].to_numpy(), score, meta["thresholds"][name])
    if not cache_hit:
        commit(folder, identity, BUNDLE)
    return {
        "cache_hit": cache_hit,
        "best_rounds": meta["best_rounds"],
        "fit_seconds": meta["fit_seconds"],
        "encoded_width": meta["encoded_width"],
        "metrics": report,
    }
