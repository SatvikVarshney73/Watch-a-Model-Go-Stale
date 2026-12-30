"""Only read the fields used in the experiment. No fitted features in Parquet."""

import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from .io import commit, digest, key, read, save, valid, writing

ID, TIME, Y, AMOUNT = "TransactionID", "TransactionDT", "isFraud", "TransactionAmt"
TX_CAT = [
    "ProductCD",
    "card3",
    "card4",
    "card6",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
] + [f"M{i}" for i in range(1, 10)]
CATS = TX_CAT + ["DeviceType"]
FEATURES = [AMOUNT] + CATS
DAY = 86400
SOURCES = {
    "train_transaction.csv": [ID, TIME, Y, AMOUNT] + TX_CAT,
    "train_identity.csv": [ID, "DeviceType"],
}
CACHE_FILES = ["transactions.parquet", "eda.json"]


def inspect(raw):
    info = {}
    for name, selected in SOURCES.items():
        path = raw / name
        if not path.is_file():
            raise ValueError(f"Missing {path}. Extract the two labeled training CSVs into {raw}.")
        with path.open(encoding="utf-8-sig", newline="") as f:
            header = next(csv.reader(f), [])
        if len(header) != len(set(header)):
            raise ValueError(f"Duplicate CSV header in {name}")
        missing = sorted(set(selected) - set(header))
        if missing:
            raise ValueError(f"{name} lacks {missing}. Use the original training CSVs.")
        info[name] = {
            "bytes": path.stat().st_size,
            "columns": len(header),
            "selected": selected,
            "sha256": digest(path),
        }
    return info


def load_csv(raw, name):
    cols = SOURCES[name]
    # Wide CSV, narrow projection. Validate before integer downcasting.
    types = {c: "string[pyarrow]" if c in CATS else "int64" for c in cols}
    if AMOUNT in cols:
        types[AMOUNT] = "float64"
    df = pd.read_csv(
        raw / name,
        usecols=cols,
        dtype=types,
        encoding="utf-8-sig",
        keep_default_na=False,
        na_values=["", "NaN", "nan", "NULL"],
    )
    if df.empty or df[ID].isna().any() or not df[ID].is_unique:
        raise ValueError(f"{name} requires nonempty, unique, non-null {ID}")
    if df[ID].min() < 0:
        raise ValueError(f"Negative {ID} in {name}")
    return df


def counts(df):
    n = len(df)
    fraud = int(df[Y].sum())
    return {
        "rows": n,
        "fraud": fraud,
        "legitimate": n - fraud,
        "fraud_rate": fraud / n if n else None,
        "first_second": int(df[TIME].min()) if n else None,
        "last_second": int(df[TIME].max()) if n else None,
    }


def prepare(raw, folder, force=False):
    sources = inspect(raw)
    identity = key([sources, pd.__version__, pa.__version__, digest(Path(__file__))])
    parquet = folder / CACHE_FILES[0]
    if not force and valid(folder, identity, CACHE_FILES):
        print("Verified Parquet cache hit.", flush=True)
        # Arrow-backed strings also on reload. Pandas defaults may inflate memory.
        with pd.option_context("mode.string_storage", "pyarrow"):
            df = pd.read_parquet(parquet, engine="pyarrow")
        return df, read(folder / "eda.json"), identity
    estimated = sum(s["bytes"] for s in sources.values()) // 10
    if shutil.disk_usage(folder.parent if folder.parent.exists() else raw).free < estimated:
        raise ValueError("Low free disk space for Parquet and temporary writes.")
    print("Reading selected CSV columns and validating keys ...", flush=True)
    tx, ids = [load_csv(raw, name) for name in SOURCES]
    if set(tx[Y].unique()) != {0, 1}:
        raise ValueError("isFraud must contain both 0 and 1 only")
    if tx[TIME].min() < 0:
        raise ValueError("Negative TransactionDT")
    if not np.isfinite(tx[AMOUNT]).all() or tx[AMOUNT].min() < 0:
        raise ValueError("Amounts must be finite and nonnegative")
    if not ids[ID].isin(tx[ID]).all():
        raise ValueError(
            "Orphan identity keys. Check that both CSVs are from the same training set."
        )
    tx[Y] = tx[Y].astype("int8")
    ordered = bool(tx[TIME].is_monotonic_increasing)
    df = tx.merge(ids, how="left", on=ID, sort=False, validate="one_to_one")
    if len(df) != len(tx):
        raise ValueError("Join changed the transaction count")
    matched = len(ids)
    del tx, ids
    df.sort_values([TIME, ID], inplace=True, ignore_index=True)
    week = (df[TIME] - df[TIME].iloc[0]) // (7 * DAY)
    if week.max() > 5200:
        raise ValueError("Implausible time span. Check that TransactionDT is in seconds.")
    groups = df.groupby(week)[Y].agg(["size", "sum"])
    weeks = [
        {"week": i + 1, "rows": int(n), "fraud": int(f), "fraud_rate": float(f / n) if n else None}
        for i, (n, f) in enumerate(
            groups.reindex(range(int(week.max()) + 1), fill_value=0).to_numpy()
        )
    ]
    eda = {
        "inputs": sources,
        "raw_time_sorted": ordered,
        "tied_time_rows": int(df[TIME].duplicated(keep=False).sum()),
        "totals": counts(df),
        "matched_identity": matched,
        "unmatched_identity": len(df) - matched,
        "unique_join_keys": True,
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "missing": {
            c: {"count": int(v), "fraction": float(v / len(df))} for c, v in df.isna().sum().items()
        },
        "amount_quantiles": {
            str(p): float(v) for p, v in df[AMOUNT].quantile([0, 0.5, 0.95, 0.99, 1]).items()
        },
        "features": FEATURES,
        "weeks": weeks,
    }
    with writing(parquet) as tmp:
        df.to_parquet(tmp, engine="pyarrow", index=False, compression="snappy")
    save(folder / "eda.json", eda)
    commit(folder, identity, CACHE_FILES)
    return df, eda, identity
