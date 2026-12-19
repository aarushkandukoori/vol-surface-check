"""Load the raw Deribit snapshot and keep the quotes we can use."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
YEAR_MS = 365 * 24 * 3600 * 1000.0


def load_quotes():
    book = pd.DataFrame(json.load(open(RAW / "book_summary.json"))["result"])
    inst = pd.DataFrame(json.load(open(RAW / "instruments.json"))["result"])
    inst = inst[["instrument_name", "expiration_timestamp", "strike", "option_type"]]
    df = book.merge(inst, on="instrument_name")
    df["snapshot_ms"] = df["creation_timestamp"].max()
    df["is_call"] = df["option_type"] == "call"
    df["T"] = (df["expiration_timestamp"] - df["snapshot_ms"]) / YEAR_MS
    df["F"] = df.groupby("expiration_timestamp")["underlying_price"].transform("median")
    df["k"] = np.log(df["strike"] / df["F"])
    df = df.rename(columns={"bid_price": "bid", "ask_price": "ask", "mark_price": "mark"})
    return df


def usable_quotes(df, min_days=3, min_quotes=16, max_abs_k=1.0):
    """Two-sided out-of-the-money quotes with |k| <= 1, for expiries with enough of them.
    Also returns the counts of what was dropped, for the README."""
    counts = {"all_options": len(df)}
    two_sided = df["bid"].notna() & df["ask"].notna() & (df["bid"] > 0) & (df["ask"] > df["bid"])
    counts["two_sided"] = int(two_sided.sum())
    otm = df["is_call"] == (df["k"] >= 0)
    out = df[two_sided & otm].copy()
    counts["two_sided_otm"] = len(out)
    out = out[out["k"].abs() <= max_abs_k]
    counts["near_the_money"] = len(out)
    out["mid"] = (out["bid"] + out["ask"]) / 2
    out["half"] = (out["ask"] - out["bid"]) / 2
    counts["expiries_before_filter"] = int(df["expiration_timestamp"].nunique())
    n = out.groupby("expiration_timestamp")["mid"].transform("size")
    out = out[(out["T"] * 365 >= min_days) & (n >= min_quotes)]
    counts["used"] = len(out)
    out = out.sort_values(["expiration_timestamp", "strike"]).reset_index(drop=True)
    out["expiry"] = pd.to_datetime(out["expiration_timestamp"], unit="ms").dt.strftime("%Y-%m-%d")
    # every 4th strike in each expiry is held out and is not used for fitting.
    # The highest strike is never held out, so held-out strikes always sit between training strikes.
    out["rank"] = out.groupby("expiration_timestamp").cumcount()
    last = out.groupby("expiration_timestamp")["rank"].transform("max")
    out["holdout"] = (out["rank"] % 4 == 3) & (out["rank"] < last)
    counts["expiries"] = int(out["expiry"].nunique())
    return out, counts
