import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import svi


def test_black_at_the_money_matches_hand_calculation():
    # F = K, vol 20%, T = 1: call = F * (2 N(0.1) - 1) = 0.0796557 of the forward
    price = svi.black(0.0, 0.2**2, True)
    assert abs(price - 0.0796557) < 1e-6


def test_put_call_parity():
    k, w = 0.3, 0.09
    call = svi.black(k, w, True)
    put = svi.black(k, w, False)
    assert abs((call - put) - (1 - np.exp(k))) < 1e-12


def test_implied_w_roundtrip():
    k, w = -0.2, 0.05
    for is_call in (True, False):
        price = float(svi.black(k, w, is_call))
        assert abs(svi.implied_w(price, k, is_call) - w) < 1e-8


def test_implied_w_rejects_price_below_intrinsic():
    # a call with log-moneyness -0.5 is worth at least 1 - exp(-0.5)
    assert np.isnan(svi.implied_w(0.01, -0.5, True))


def test_svi_with_zero_slope_is_flat():
    p = (0.04, 0.0, 0.0, 0.0, 0.1)
    assert np.allclose(svi.svi(p, np.linspace(-1, 1, 5)), 0.04)


def test_svi_value_at_vertex():
    # at k = m: w = a + b * sigma
    p = (0.01, 0.2, -0.5, 0.1, 0.3)
    assert abs(svi.svi(p, 0.1) - (0.01 + 0.2 * 0.3)) < 1e-12


def test_flat_smile_has_g_equal_one():
    p = (0.04, 0.0, 0.0, 0.0, 0.1)
    assert np.allclose(svi.butterfly_g(p, np.linspace(-1, 1, 5)), 1.0)


def test_steep_wings_break_butterfly():
    # slope b = 5 is above the Lee bound of 2 in total variance, so g must go negative far out
    p = (0.0, 5.0, 0.0, 0.0, 0.1)
    assert svi.butterfly_g(p, np.array([3.0])).min() < 0


def test_g_matches_convexity_of_prices():
    # g >= 0 should go together with a convex price curve in strike
    p = (0.02, 0.15, -0.3, 0.0, 0.2)
    k = np.linspace(-0.5, 0.5, 201)
    assert svi.butterfly_g(p, k).min() > 0
    strike = np.exp(k)
    call = svi.black(k, svi.svi(p, k), True)
    slopes = np.diff(call) / np.diff(strike)
    assert (np.diff(slopes) > 0).all()


def test_calendar_gap_sign():
    short = (0.02, 0.1, 0.0, 0.0, 0.2)
    longer = (0.04, 0.1, 0.0, 0.0, 0.2)
    k = np.linspace(-1, 1, 11)
    assert (svi.calendar_gap(short, longer, k) > 0).all()
    assert (svi.calendar_gap(longer, short, k) < 0).all()


def test_fit_recovers_known_smile():
    true = np.array([0.02, 0.15, -0.3, 0.05, 0.2])
    k = np.linspace(-0.6, 0.6, 25)
    is_call = k >= 0
    price = svi.black(k, svi.svi(true, k), is_call)
    half = np.full(len(k), 1e-4)
    w_mid = np.array([svi.implied_w(x, kk, c) for x, kk, c in zip(price, k, is_call)])
    fitted = svi.fit_svi(k, price, half, is_call, w_mid)
    assert np.abs(svi.svi(fitted, k) - svi.svi(true, k)).max() < 1e-4


def test_quadratic_fit_recovers_known_parabola():
    c = np.array([0.03, -0.02, 0.1])
    k = np.linspace(-0.5, 0.5, 21)
    is_call = k >= 0
    price = svi.black(k, c[0] + c[1] * k + c[2] * k * k, is_call)
    w_mid = np.array([svi.implied_w(x, kk, cc) for x, kk, cc in zip(price, k, is_call)])
    fitted = svi.fit_quadratic(k, price, np.full(len(k), 1e-4), is_call, w_mid)
    assert np.abs(fitted - c).max() < 1e-4

