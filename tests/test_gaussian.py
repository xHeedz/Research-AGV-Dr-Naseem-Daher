import numpy as np

from env.gaussian_ref import LOG_FLOOR, SIGMA_MAX, SIGMA_MIN, GaussianEnv, decode, gauss_loglik
from env.labeling_ref import STATE_FEATURES


def seq(z, T=20):
    return {"terms": np.full((T, 4), 0.3), "leader": np.ones(T), "label": "continuous", "environment": "highway",
            "group": 0, "scenario": "highway_medium", "trip": "x", "z": z}


def test_decode_range():
    mu, sd = decode(np.array([[-1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]))
    assert np.allclose(mu, [0.0, 1.0, 0.5])
    assert np.isclose(sd[0], SIGMA_MIN) and np.isclose(sd[1], SIGMA_MAX)
    assert SIGMA_MIN < sd[2] < SIGMA_MAX


def test_loglik_by_hand():
    # N(0.5; 0.5, 0.1): -log(0.1) - 0.5 log(2 pi) = 2.3026 - 0.9189
    assert np.isclose(gauss_loglik(0.5, 0.5, 0.1), 1.3836, atol=1e-4)


def test_reward_prefers_truth_and_honest_spread():
    env = GaussianEnv([seq(0.8)], STATE_FEATURES)
    env.reset(options={"seq": 0})
    _, r_right, _, _, _ = env.step(np.array([0.6, 0.5]))          # mu 0.8, sigma 0.22
    env.reset(options={"seq": 0})
    _, r_wrong, _, _, _ = env.step(np.array([-0.6, 0.5]))         # mu 0.2, same sigma: about -0.30
    assert r_right > r_wrong
    env.reset(options={"seq": 0})
    _, r_sure_wrong, _, _, _ = env.step(np.array([-0.6, -1.0]))   # mu 0.2, smallest sigma: floored
    assert np.isclose(r_sure_wrong, -1.0) and r_sure_wrong < r_wrong
    assert LOG_FLOOR > 0


def test_episode_runs_to_horizon():
    env = GaussianEnv([seq(0.3, T=12)], STATE_FEATURES, horizon=60)
    env.reset(options={"seq": 0})
    n, done = 0, False
    while not done:
        _, _, done, _, info = env.step(np.zeros(2))
        n += 1
    assert n == 12 and info["seconds"] == 12
