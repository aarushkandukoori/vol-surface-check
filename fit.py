"""Fit one SVI smile per expiry on the training strikes, then check arbitrage. Holdout strikes are not touched here."""
import json

import numpy as np
import pandas as pd

import data
import svi

OUT = data.ROOT / "results"
GRID = np.linspace(-1, 1, 401)


def mark_check(df):
    """Does Black-76 with the quoted forward reproduce Deribit's own mark price from its mark IV?"""
    d = df[df["mark_iv"].notna() & (df["mark"] > 0)]
    w = (d["mark_iv"] / 100) ** 2 * d["T"]
    model = svi.black(d["k"].to_numpy(), w.to_numpy(), d["is_call"].to_numpy())
    return float(np.median(np.abs(model - d["mark"].to_numpy())))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    raw = data.load_quotes()
    quotes, counts = data.usable_quotes(raw)
    counts["train"] = int((~quotes["holdout"]).sum())
    counts["median_abs_mark_price_gap_btc"] = mark_check(raw)
    counts["snapshot_utc"] = str(pd.to_datetime(raw["snapshot_ms"].iloc[0], unit="ms"))

    rows, fits = [], {}
    for exp_ms, g in quotes.groupby("expiration_timestamp"):
        tr = g[~g["holdout"]]
        k, is_call = tr["k"].to_numpy(), tr["is_call"].to_numpy()
        w_mid = np.array([svi.implied_w(m, kk, c) for m, kk, c in zip(tr["mid"], k, is_call)])
        p = svi.fit_svi(k, tr["mid"].to_numpy(), tr["half"].to_numpy(), is_call, w_mid)
        fits[exp_ms] = p
        price = svi.black(k, svi.svi(p, k), is_call)
        inside = (price >= tr["bid"].to_numpy()) & (price <= tr["ask"].to_numpy())
        flat_w = float(np.nanmedian(w_mid))  # baseline: one volatility for the whole expiry
        flat = svi.black(k, flat_w, is_call)
        q = svi.fit_quadratic(k, tr["mid"].to_numpy(), tr["half"].to_numpy(), is_call, w_mid)
        quad = svi.black(k, np.maximum(np.polyval(q[::-1], k), 1e-8), is_call)
        quad_in = (quad >= tr["bid"].to_numpy()) & (quad <= tr["ask"].to_numpy())
        flat_in = (flat >= tr["bid"].to_numpy()) & (flat <= tr["ask"].to_numpy())
        mark_in = (tr["mark"] >= tr["bid"]) & (tr["mark"] <= tr["ask"])
        butterfly = svi.butterfly_g(p, GRID)
        in_range = (GRID >= k.min()) & (GRID <= k.max())
        rows.append({
            "expiry": g["expiry"].iloc[0], "days": round(g["T"].iloc[0] * 365, 1), "n_train": len(tr),
            "a": p[0], "b": p[1], "rho": p[2], "m": p[3], "sigma": p[4],
            "flat_w": flat_w, "q0": q[0], "q1": q[1], "q2": q[2], "train_inside_quadratic": quad_in.mean(),
            "train_inside_svi": inside.mean(), "train_inside_mark": mark_in.mean(), "train_inside_flat_vol": flat_in.mean(),
            "butterfly_min_g_in_range": butterfly[in_range].min(),
            "butterfly_share_bad_in_range": (butterfly[in_range] < 0).mean(),
            "butterfly_share_bad_grid": (butterfly < 0).mean(),
            "k_min": k.min(), "k_max": k.max(),
        })
    params = pd.DataFrame(rows)
    params.to_csv(OUT / "svi_params.csv", index=False)

    cal = []
    keys = list(fits)
    for i in range(len(keys) - 1):
        a, b = params.iloc[i], params.iloc[i + 1]
        gap = svi.calendar_gap(fits[keys[i]], fits[keys[i + 1]], GRID)
        both = (GRID >= max(a.k_min, b.k_min)) & (GRID <= min(a.k_max, b.k_max))
        cal.append({
            "short": a.expiry, "long": b.expiry,
            "bad_in_range": int((gap[both] < 0).sum()), "points_in_range": int(both.sum()),
            "worst_gap_in_range": float(gap[both].min()) if both.any() else None,
            "bad_on_grid": int((gap < 0).sum()), "worst_gap_on_grid": float(gap.min()),
        })
    counts["train_inside_svi"] = float(params["train_inside_svi"].mul(params["n_train"]).sum() / counts["train"])
    counts["train_inside_flat_vol"] = float(params["train_inside_flat_vol"].mul(params["n_train"]).sum() / counts["train"])
    counts["train_inside_quadratic"] = float(params["train_inside_quadratic"].mul(params["n_train"]).sum() / counts["train"])
    json.dump({"counts": counts, "calendar": cal}, open(OUT / "in_sample.json", "w"), indent=1, default=float)
    print(json.dumps(counts, indent=1))
    pd.set_option("display.width", 250)
    print(params.round(4).to_string())
    print(pd.DataFrame(cal).to_string())
