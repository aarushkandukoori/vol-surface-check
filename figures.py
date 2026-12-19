"""Make the two figures from the saved results and the local snapshot."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data
import svi

OUT = data.ROOT / "results"


def vol_pct(w, T):
    return 100 * np.sqrt(w / T)


if __name__ == "__main__":
    quotes, _ = data.usable_quotes(data.load_quotes())
    params = pd.read_csv(OUT / "svi_params.csv").set_index("expiry")
    expiries = sorted(quotes["expiry"].unique())
    shown = [expiries[i] for i in (1, 3, 5, 7)]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), facecolor="white")
    for ax, expiry in zip(axes.ravel(), shown):
        g = quotes[quotes["expiry"] == expiry]
        T = g["T"].iloc[0]
        p = params.loc[expiry, ["a", "b", "rho", "m", "sigma"]].to_numpy()
        grid = np.linspace(g["k"].min(), g["k"].max(), 200)
        ax.plot(grid, vol_pct(svi.svi(p, grid), T), color="black", label="SVI fit")
        for held, marker, color, name in ((False, "o", "tab:blue", "training quote"), (True, "x", "tab:red", "held-out quote")):
            h = g[g["holdout"] == held]
            lo = vol_pct(np.array([svi.implied_w(x, k, c) for x, k, c in zip(h["bid"], h["k"], h["is_call"])]), T)
            hi = vol_pct(np.array([svi.implied_w(x, k, c) for x, k, c in zip(h["ask"], h["k"], h["is_call"])]), T)
            ax.vlines(h["k"], lo, hi, color=color, lw=1)
            ax.scatter(h["k"], (lo + hi) / 2, marker=marker, s=14, color=color, label=name + " (bid to ask)")
        ax.set_title(f"expiry {expiry} ({T * 365:.0f} days)")
        ax.set_xlabel("log-moneyness ln(K / forward)")
        ax.set_ylabel("implied volatility (% per year)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "smiles.png", dpi=110)

    test = pd.read_csv(OUT / "holdout_quotes.csv")
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    for inside, name in ((True, "inside bid-ask"), (False, "outside bid-ask")):
        d = test[test["inside_svi"] == inside]
        ax.scatter(d["k"], d["z"], s=14, label=f"{name} (n={len(d)})")
    ax.axhline(1, color="black", lw=0.8)
    ax.axhline(-1, color="black", lw=0.8)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_yticks([-10, -3, -1, 0, 1, 3, 10])
    ax.set_yticklabels(["-10", "-3", "-1", "0", "1", "3", "10"])
    ax.set_xlabel("log-moneyness ln(K / forward)")
    ax.set_ylabel("(SVI price - mid) / half bid-ask spread (unitless)")
    ax.set_title("Held-out strikes: between the black lines = inside the quote")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "misses.png", dpi=110)
