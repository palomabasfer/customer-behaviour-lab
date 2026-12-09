import numpy as np

from customer_lab.clv import A_MIN, BGNBD, GammaGamma


def simulate(n=6000, seed=0, r=0.8, alpha=8.0, a=1.6, b=4.0, T=60.0):
    """Draw customers from the BG/NBD process itself, with known parameters."""
    rng = np.random.default_rng(seed)
    lam = rng.gamma(r, 1 / alpha, n)
    p = rng.beta(a, b, n)
    x, tx = np.zeros(n), np.zeros(n)
    future = np.zeros(n)
    for i in range(n):
        t, alive = 0.0, True
        while True:
            t += rng.exponential(1 / lam[i])
            if t > T + 26:
                break
            if t <= T:
                if alive:
                    x[i] += 1
                    tx[i] = t
                    if rng.random() < p[i]:
                        alive = False
            elif alive:
                future[i] += 1
                if rng.random() < p[i]:
                    alive = False
    return x, tx, np.full(n, T), future


def test_bgnbd_recovers_parameters_and_predicts_the_future():
    x, tx, T, future = simulate()
    m = BGNBD.fit(x, tx, T)
    assert abs(m.r - 0.8) < 0.15 and abs(m.alpha - 8.0) < 2.0 and m.a >= A_MIN
    assert abs(m.b - 4.0) < 3.0
    pred = m.expected_purchases(26, x, tx, T)
    assert abs(pred.mean() - future.mean()) / future.mean() < 0.1
    for lo, hi in ((0, 1), (1, 3), (3, 100)):
        k = (x >= lo) & (x < hi)
        assert abs(pred[k].mean() - future[k].mean()) < 0.25 * max(future[k].mean(), 0.5)


def test_probability_alive_falls_with_time_since_last_purchase():
    m = BGNBD(0.8, 8.0, 1.6, 4.0)
    x, T = np.array([3.0, 3.0]), np.array([50.0, 50.0])
    alive = m.probability_alive(x, np.array([48.0, 5.0]), T)
    assert alive[0] > alive[1] and np.all((0 < alive) & (alive <= 1))
    assert m.probability_alive(np.array([0.0]), np.array([0.0]), np.array([10.0]))[0] == 1.0


def test_expected_purchases_grow_with_the_horizon():
    m = BGNBD(0.8, 8.0, 1.6, 4.0)
    args = (np.array([4.0]), np.array([30.0]), np.array([40.0]))
    values = [m.expected_purchases(t, *args)[0] for t in (4, 13, 26, 52)]
    assert all(b > a > 0 for a, b in zip(values, values[1:]))


def test_gamma_gamma_recovers_the_spend_distribution():
    rng = np.random.default_rng(1)
    p, q, g, n = 6.0, 4.0, 15.0, 4000
    nu = rng.gamma(q, 1 / g, n)  # per-customer rate; mean spend = p / nu
    x = rng.integers(2, 12, n)
    m = np.array([rng.gamma(p * xi, 1 / (nu_i * xi)) for xi, nu_i in zip(x, nu)])
    model = GammaGamma.fit(m, x)
    assert abs(model.p - p) / p < 0.2
    shrunk = model.expected_value(np.array([10.0 * p / (g / (q - 1)) * 3]), np.array([2.0]))
    assert shrunk[0] > 0
    # shrinkage: with few purchases the estimate sits between the observed value and the mean
    mean_spend = model.p * model.gamma / (model.q - 1)
    obs = np.array([mean_spend * 5])
    est = model.expected_value(obs, np.array([2.0]))
    assert mean_spend < est[0] < obs[0]
