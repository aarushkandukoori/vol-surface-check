"""Black-76 prices, SVI smiles and the two no-arbitrage checks."""
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import norm


def black(k, w, is_call):
    """Option price in units of the forward. k = log(K/F), w = total variance (vol^2 * T)."""
    sd = np.sqrt(w)
    d1 = -k / sd + sd / 2
    d2 = d1 - sd
    strike = np.exp(k)
    call = norm.cdf(d1) - strike * norm.cdf(d2)
    put = call - 1 + strike  # put-call parity
    return np.where(is_call, call, put)


def implied_w(price, k, is_call):
    """Total variance that reproduces a price, or nan if the price is outside no-arbitrage bounds."""
    try:
        return brentq(lambda w: black(k, w, is_call) - price, 1e-10, 10.0)
    except ValueError:
        return np.nan


def svi(p, k):
    """Raw SVI total variance. p = (a, b, rho, m, sigma)."""
    a, b, rho, m, s = p
    x = k - m
    return a + b * (rho * x + np.sqrt(x * x + s * s))


def butterfly_g(p, k):
    """Gatheral's g(k). The smile has no butterfly arbitrage if g(k) >= 0 for every k."""
    a, b, rho, m, s = p
    x = k - m
    r = np.sqrt(x * x + s * s)
    w = svi(p, k)
    w1 = b * (rho + x / r)
    w2 = b * s * s / r**3
    return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2


def calendar_gap(p_short, p_long, k):
    """w_long(k) - w_short(k). Negative values mean calendar arbitrage."""
    return svi(p_long, k) - svi(p_short, k)


def fit_svi(k, price, half_spread, is_call, w_mid):
    """Fit SVI by least squares on (model price - mid price) / half bid-ask spread.
    w_mid is the total variance implied by the mid price, only used for starting values."""
    lower = [-1.0, 0.0, -0.999, -1.0, 0.001]
    upper = [2.0, 5.0, 0.999, 1.0, 2.0]

    def resid(p):
        w = np.maximum(svi(p, k), 1e-8)
        return (black(k, w, is_call) - price) / half_spread

    best = None
    for rho in (-0.6, 0.0, 0.6):
        for s in (0.05, 0.3):
            start = [np.nanmin(w_mid) * 0.5, 0.1, rho, 0.0, s]
            sol = least_squares(resid, start, bounds=(lower, upper), x_scale=[0.1, 0.1, 0.5, 0.2, 0.1])
            if best is None or sol.cost < best.cost:
                best = sol
    return best.x


def fit_quadratic(k, price, half_spread, is_call, w_mid):
    """Baseline with 3 parameters: total variance w(k) = c0 + c1 k + c2 k^2, same loss as fit_svi.
    Starts from a least-squares parabola through the mid-implied variances."""
    good = ~np.isnan(w_mid)
    start = np.polyfit(k[good], w_mid[good], 2)[::-1]

    def resid(c):
        w = np.maximum(c[0] + c[1] * k + c[2] * k * k, 1e-8)
        return (black(k, w, is_call) - price) / half_spread

    return least_squares(resid, start, x_scale=np.maximum(np.abs(start), 1e-3)).x
