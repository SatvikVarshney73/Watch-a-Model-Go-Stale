"""Replay the cached Batch A chronological XGBoost baseline without refitting it."""

import argparse
import sys
import time
import tomllib
import zipfile
from pathlib import Path

from batch_a import ROOT, configure, environment
from stale.io import commit, digest, key, read, save, valid, writing

TABLES = ("windows", "decisions", "drift", "policies")
FILES = ["summary.json"] + [name + ".csv" for name in TABLES]


def inputs(root, baseline):
    from stale.data import CACHE_FILES, FEATURES
    from stale.model import BUNDLE

    cache = root / "data" / "processed"
    model = root / "artifacts" / "batch_a" / "full" / "chronological"
    if not valid(cache, baseline["data_key"], CACHE_FILES):
        raise ValueError(
            "Batch A prepared cache missing, changed or corrupt. Run python batch_a.py run"
        )
    if not valid(model, key([baseline["run_key"], "chronological"]), BUNDLE):
        raise ValueError("Chronological bundle missing or changed. Run python batch_a.py run")
    if baseline["mode"] != "full" or FEATURES != baseline["features"]:
        raise ValueError("Expected matching full Batch A schema")
    return cache, model


def profile(result):
    # Report levels and changes without inferring a trend from one split.
    frozen = [r for r in result["windows"] if r["scenario"] == "base" and r["policy"] == "static"]
    for r in result["windows"]:
        for stat in ("average_precision", "roc_auc", "recall", "precision", "f1"):
            ref = result["reference"][stat]
            r[stat + "_minus_initial_validation"] = (
                None if None in (r[stat], ref) else r[stat] - ref
            )
    return [
        {
            "week": r["week"],
            "fraud": r["fraud"],
            "rows": r["rows"],
            "ap": r["average_precision"],
            "ap_delta": r["average_precision_minus_initial_validation"],
            "alerts": r["alerts"],
        }
        for r in frozen
    ]


def review(out):
    # Explicit aggregate-only allowlist. No model files or row-level predictions.
    with (
        writing(out / "review.zip") as tmp,
        zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z,
    ):
        for name in FILES:
            z.write(out / name, name)
    print("Local review file:", out / "review.zip")


def execute(root=ROOT, fast=False, force=False, check=False):
    start = time.perf_counter()
    settings = configure(root, False)
    versions, _ = environment(root)
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from replay.engine import retrospective, simulate, verify
    from replay.learning import Model
    from replay.policies import validate
    from stale.model import load_pair
    from stale.splits import chronological

    cfg = tomllib.loads((root / "replay.toml").read_text(encoding="utf8"))
    validate(cfg)
    path = root / "results" / "batch_a" / "full" / "summary.json"
    if not path.exists():
        raise ValueError(
            "No full Batch A report. Restore local project or run python batch_a.py run"
        )
    base = read(path)
    cache, folder = inputs(root, base)
    if settings != base["config"]:
        raise ValueError(
            "config.toml differs from Batch A. Restore it or rerun Batch A for a new delay."
        )
    for dep in ("python", "scikit-learn", "xgboost", "numpy", "joblib", "pandas", "pyarrow"):
        if versions[dep] != base["versions"][dep]:
            raise ValueError(
                f"{dep} differs from Batch A. Use the same environment or rebuild Batch A."
            )
    mode = "fast" if fast else "full"
    out = root / "results" / "batch_b" / mode
    expected = base["experiments"]["chronological"]["metrics"]["evaluation"]["xgboost"]
    print(
        base["source"],
        "| Verified full Batch A inputs, deployment",
        base["boundaries"]["deployment_start"],
    )
    if check:
        return
    sources = [
        Path(__file__),
        ROOT / "batch_a.py",
        *sorted((ROOT / "replay").glob("*.py")),
        *sorted((ROOT / "stale").glob("*.py")),
    ]
    identity = key(
        [
            base["run_key"],
            expected,
            base["source"],
            base["boundaries"],
            cfg,
            mode,
            versions,
            digest(folder / "manifest.json"),
            digest(cache / "manifest.json"),
            [digest(p) for p in sources],
        ]
    )
    if not force and valid(out, identity, FILES):
        print("Replay cache verified. Reusing completed results.")
        review(out)
        return read(out / "summary.json")
    with (
        threadpool_limits(limits=settings["threads"]),
        pd.option_context("mode.string_storage", "pyarrow"),
    ):
        df = pd.read_parquet(cache / "transactions.parquet", engine="pyarrow")
        if chronological(df, settings)[1] != base["boundaries"]:
            raise ValueError("Unexpected deployment boundary")
        enc, models, meta = load_pair(folder, settings["threads"])
        if meta["config"] != settings or meta["thresholds"]["xgboost"] != expected["threshold"]:
            raise ValueError("Model settings or threshold mismatch")
        initial = Model(
            "initial", enc, models["xgboost"], meta["thresholds"]["xgboost"], meta["best_rounds"]
        )
        result = retrospective(df, simulate(df, initial, meta, cfg, fast), cfg)
        verify(result, expected)
    series = profile(result)
    summary = {
        "source": base["source"],
        "mode": mode,
        "replay_key": identity,
        "batch_a_run_key": base["run_key"],
        "settings": cfg,
        "versions": versions,
        "delay_days": settings["label_delay_days"],
        "deployment": base["boundaries"]["deployment_start"],
        "windows": len(series),
        "frozen_matches_batch_a": True,
        "static_weekly": series,
        "initial_validation": result["reference"],
        "unique_fits": result["unique_fits"],
        "unique_fit_seconds": result["unique_fit_seconds"],
        "policies": result["policies"],
        "elapsed_seconds": time.perf_counter() - start,
        "units": "Illustrative cost units. Positive savings mean lower cost than static.",
        "timing": "Only completed weeks with released labels inform decisions. Retrospective metrics use eventual labels.",
    }
    for name in TABLES:
        table = pd.DataFrame(result[name])
        table.insert(0, "source", base["source"])
        table.insert(1, "mode", mode)
        with writing(out / (name + ".csv")) as tmp:
            table.to_csv(tmp, index=False)
    save(out / "summary.json", summary)
    commit(out, identity, FILES)
    print("Frozen model matches Batch A. Base scenario in illustrative cost units:")
    for p in result["policies"]:
        if p["scenario"] == "base":
            print(
                p["policy"],
                "attempts",
                p["attempts"],
                "replacements",
                p["replacements"],
                "total",
                p["total_cost"],
                "savings vs static",
                p["savings_vs_static"],
            )
    print(f"Completed in {summary['elapsed_seconds']:.1f}s")
    review(out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "check"])
    parser.add_argument(
        "--fast", action="store_true", help="Short candidate fits. Uses same full initial model."
    )
    parser.add_argument("--force", action="store_true", help="Recompute replay only")
    args = parser.parse_args()
    try:
        execute(fast=args.fast, force=args.force, check=args.command == "check")
    except (OSError, ValueError, KeyError, ImportError, MemoryError) as exc:
        sys.exit(f"Batch B stopped ({type(exc).__name__}): {exc}")
