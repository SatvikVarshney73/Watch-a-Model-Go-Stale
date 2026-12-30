"""Run from the project root with the existing Python environment."""

import argparse
import importlib.metadata
import os
import platform
import shutil
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def environment(root):
    print(f"Python {platform.python_version()} | {platform.system()} | {sys.executable}")
    free = shutil.disk_usage(root).free
    print(f"{free / 2**30:.2f} GiB free | virtual environment: {sys.prefix != sys.base_prefix}")
    versions = {"python": platform.python_version(), "os": platform.system()}
    missing = []
    for name in [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "pyarrow",
        "xgboost",
        "joblib",
        "threadpoolctl",
        "pytest",
        "evidently",
        "plotly",
        "streamlit",
    ]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name == "xgboost":
                try:
                    versions[name] = importlib.metadata.version("xgboost-cpu")
                    continue
                except importlib.metadata.PackageNotFoundError:
                    pass
            if name not in ("evidently", "plotly", "streamlit", "pytest"):
                missing.append(name)
            versions[name] = None
    print(" | ".join(f"{n} {v or 'absent'}" for n, v in versions.items()))
    if missing:
        raise ValueError("Missing Batch A dependencies: " + ", ".join(missing))
    return versions, free


def configure(root, fast):
    cfg = tomllib.loads((root / "config.toml").read_text(encoding="utf8"))
    if not 1 <= cfg["threads"] <= 4 or cfg["label_delay_days"] < 0:
        raise ValueError("Use 1-4 CPU threads and nonnegative label delay")
    if any(
        type(cfg[k]) is not int or cfg[k] < 1
        for k in ("train_days", "validation_days", "rounds", "patience", "max_depth", "threads")
    ):
        raise ValueError("Time windows, thread and tree settings must be positive integers")
    if type(cfg["label_delay_days"]) is not int:
        raise ValueError("Use whole days for label delay")
    if fast:
        cfg.update(rounds=12, patience=4, max_depth=3)
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = str(cfg["threads"])
    return cfg


def run(root, command, fast=False, force=False, synthetic=False):
    start = time.perf_counter()
    mode = "fast" if fast else "full"
    cfg = configure(root, fast)
    versions, free = environment(root)
    import pandas as pd
    from threadpoolctl import threadpool_limits

    from stale.data import prepare
    from stale.io import digest, key, save, writing
    from stale.model import benchmark
    from stale.splits import chronological, describe, random_diagnostic

    out = root / "results" / "batch_a"
    cache = root / "data" / "processed"
    source = (
        "SYNTHETIC TEST ONLY" if synthetic else "Local training CSVs (provenance supplied by owner)"
    )
    print(source, flush=True)
    with threadpool_limits(limits=cfg["threads"]):
        df, eda, data_key = prepare(root / "data" / "raw", cache, force)
        print("Transactions:", eda["totals"], "| matched identities:", eda["matched_identity"])
        print(
            "Time originally sorted:",
            eda["raw_time_sorted"],
            "| selected data %.1f MiB" % (eda["memory_bytes"] / 2**20),
        )
        chrono, boundaries = chronological(df, cfg)
        partitions = describe(df, chrono)
        print("Chronological rows:", {k: p["rows"] for k, p in partitions.items()})
        save(out / "eda.json", dict(source=source, **eda))
        check = {
            "source": source,
            "versions": versions,
            "free_bytes_at_start": free,
            "data_key": data_key,
            "boundaries": boundaries,
            "chronological": partitions,
        }
        save(out / "check.json", check)
        if command == "check":
            print("Input checks passed. No training requested.")
            return check

        code = {
            p.name: digest(p)
            for p in [Path(__file__), *sorted((Path(__file__).parent / "stale").glob("*.py"))]
        }
        run_key = key([data_key, code, cfg, versions, source, mode])
        report = dict(
            **check,
            mode=mode,
            run_key=run_key,
            config=cfg,
            totals=eda["totals"],
            matched_identity=eda["matched_identity"],
            raw_time_sorted=eda["raw_time_sorted"],
            features=eda["features"],
            selected_memory_bytes=eda["memory_bytes"],
            note="Random diagnostic mixes time. Only chronological artifacts may seed replay.",
            experiments={},
        )
        rows = []
        for name in ("chronological", "random_diagnostic"):
            print(f"Running {name} ({mode})", flush=True)
            split = (
                chrono if name == "chronological" else random_diagnostic(df, chrono, cfg["seed"])
            )
            folder = root / "artifacts" / "batch_a" / mode / name
            result = benchmark(df, split, cfg, folder, key([run_key, name]), force)
            result["split"] = describe(df, split)
            report["experiments"][name] = result
            for part, models in result["metrics"].items():
                for model, values in models.items():
                    rows.append(
                        dict(
                            source=source,
                            mode=mode,
                            experiment=name,
                            part=part,
                            model=model,
                            **values,
                        )
                    )
                    if part == "evaluation":
                        print(f"  {model} evaluation:", values)
        report["elapsed_seconds"] = time.perf_counter() - start
        with writing(out / mode / "metrics.csv") as tmp:
            pd.DataFrame(rows).to_csv(tmp, index=False)
        save(out / mode / "summary.json", report)
        print(
            f"Finished in {report['elapsed_seconds']:.1f}s. Summary: {out / mode / 'summary.json'}"
        )
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "run"])
    parser.add_argument("--fast", action="store_true", help="All rows, short training")
    parser.add_argument("--force", action="store_true", help="Rebuild the selected caches")
    args = parser.parse_args()
    try:
        run(ROOT, args.command, args.fast, args.force)
    except (OSError, ValueError, ImportError, MemoryError) as exc:
        sys.exit(f"Batch A stopped ({type(exc).__name__}): {exc}")


if __name__ == "__main__":
    main()
