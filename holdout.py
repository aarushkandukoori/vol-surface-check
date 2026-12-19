"""Score the fitted smiles on the held-out strikes. Run once, after fit.py is final."""
import json

import numpy as np
import pandas as pd

import data
import svi

OUT = data.ROOT / "results"
K_EDGES = [-1.0, -0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 1.0]


def score(rows, params):
    """Add the SVI price, whether it lies inside bid-ask, and the miss in units of half-spreads."""
    p = params.set_index("expiry")
    rows = rows.copy()
    rows["fit"] = np.nan
    rows["flat"] = np.nan
    rows["quad"] = np.nan
    for expiry, g in rows.groupby("expiry"):
        k, is_call = g["k"].to_numpy(), g["is_call"].to_numpy()
        w = svi.svi(p.loc[expiry, ["a", "b", "rho", "m", "sigma"]].to_numpy(), k)
        rows.loc[g.index, "fit"] = svi.black(k, w, is_call)
        rows.loc[g.index, "flat"] = svi.black(k, p.loc[expiry, "flat_w"], is_call)
        c = p.loc[expiry, ["q0", "q1", "q2"]].to_numpy()
        rows.loc[g.index, "quad"] = svi.black(k, np.maximum(np.polyval(c[::-1], k), 1e-8), is_call)
    rows["inside_svi"] = (rows["fit"] >= rows["bid"]) & (rows["fit"] <= rows["ask"])
    rows["inside_flat"] = (rows["flat"] >= rows["bid"]) & (rows["flat"] <= rows["ask"])
    rows["inside_quad"] = (rows["quad"] >= rows["bid"]) & (rows["quad"] <= rows["ask"])
    rows["inside_mark"] = (rows["mark"] >= rows["bid"]) & (rows["mark"] <= rows["ask"])
    rows["z"] = (rows["fit"] - rows["mid"]) / rows["half"]
    rows["side"] = np.where(rows["inside_svi"], "inside", np.where(rows["fit"] > rows["ask"], "above ask", "below bid"))
    labels = [f"{lo} to {hi}" for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])]
    rows["k_bucket"] = pd.cut(rows["k"], K_EDGES, labels=labels, include_lowest=True)
    rows["rel_half_spread"] = rows["half"] / rows["mid"]
    rows["spread_bucket"] = np.where(rows["rel_half_spread"] < 0.1, "half-spread < 10% of mid", "half-spread >= 10% of mid")
    return rows


def summarise(rows, by):
    g = rows.groupby(by, observed=True)
    return pd.DataFrame({
        "n": g.size(), "inside_svi": g["inside_svi"].mean(),
        "inside_quadratic": g["inside_quad"].mean(), "inside_flat_vol": g["inside_flat"].mean(), "inside_mark": g["inside_mark"].mean(),
        "above_ask": g["side"].apply(lambda s: (s == "above ask").mean()),
        "below_bid": g["side"].apply(lambda s: (s == "below bid").mean()),
        "median_abs_z": g["z"].apply(lambda s: s.abs().median()),
    }).reset_index().astype({by: str})


if __name__ == "__main__":
    quotes, _ = data.usable_quotes(data.load_quotes())
    test = score(quotes[quotes["holdout"]], pd.read_csv(OUT / "svi_params.csv"))
    test["all"] = "all holdout quotes"
    p = test["inside_svi"].mean()
    result = {
        "n": len(test), "inside_svi": p, "n_inside_svi": int(test["inside_svi"].sum()),
        "inside_quadratic": test["inside_quad"].mean(), "inside_flat_vol": test["inside_flat"].mean(), "inside_mark": test["inside_mark"].mean(),
        "naive_std_error": float(np.sqrt(p * (1 - p) / len(test))),
        "median_abs_z": test["z"].abs().median(),
        "by_expiry": summarise(test, "expiry").to_dict("records"),
        "by_moneyness": summarise(test, "k_bucket").to_dict("records"),
        "by_spread": summarise(test, "spread_bucket").to_dict("records"),
    }
    json.dump(result, open(OUT / "holdout.json", "w"), indent=1, default=float)
    cols = ["expiry", "strike", "is_call", "k", "fit", "inside_svi", "inside_mark", "side", "z"]
    test[cols].to_csv(OUT / "holdout_quotes.csv", index=False)
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("by_")}, indent=1))
    for key in ("by_expiry", "by_moneyness", "by_spread"):
        print(pd.DataFrame(result[key]).round(3).to_string())
