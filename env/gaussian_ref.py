"""
Gaussian output instead of wait / conservative / normal / aggressive: every second the agent reports a mean mu (how
aggressive the driver is, 0 to 1) and a spread sigma (how sure it is). No cut-offs and no wait button: the estimate is
there from the first second and should tighten as the agent watches longer.

Action: 2 numbers in [-1, 1] -> mu = (a0 + 1) / 2, sigma = exp of a1 mapped linearly onto [log SIGMA_MIN, log SIGMA_MAX].
Reward each second: Gaussian log likelihood of the true aggressiveness z under N(mu, sigma^2), floored at -LOG_FLOOR
and scaled by 1 / LOG_FLOOR. The log likelihood is a proper scoring rule: its expected value is highest when mu is the
mean and sigma the spread of z given what the agent has seen, so sigma becomes an honest confidence band (too narrow
is punished by misses, too wide by a low density).
State: env/labeling_ref.state_vector (same features as the label agents). Sequences: sequences_from_clean on a table
with a per car z column (data/clean/continuous.csv.gz, scripts/continuous_drivers.py).
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.labeling_ref import state_vector
from model.aggressiveness_model import REF_WEIGHTS

SIGMA_MIN, SIGMA_MAX = 0.02, 0.5
LOG_FLOOR = 10.0


def decode(action):
    a = np.clip(np.asarray(action, float), -1.0, 1.0)
    mu = (a[..., 0] + 1.0) / 2.0
    sigma = np.exp(np.log(SIGMA_MIN) + (a[..., 1] + 1.0) / 2.0 * (np.log(SIGMA_MAX) - np.log(SIGMA_MIN)))
    return mu, sigma


def gauss_loglik(z, mu, sigma):
    return -0.5 * ((z - mu) / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)


class GaussianEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sequences, features, horizon=60, weights=REF_WEIGHTS):
        self.weights = weights
        self.sequences = [s for s in sequences if "z" in s]
        self.features, self.horizon = list(features), int(horizon)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-2.0, 2.0, shape=(len(self.features),), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "seq" in options:
            self.i, self.t0 = int(options["seq"]), int(options.get("t0", 0))
        else:
            self.i = int(self.np_random.integers(len(self.sequences)))
            T = len(self.sequences[self.i]["terms"])
            self.t0 = int(self.np_random.integers(max(T - self.horizon, 0) + 1))
        s = self.sequences[self.i]
        self.n = 1
        self.max_n = min(self.horizon, len(s["terms"]) - self.t0)
        return self._obs(), {}

    def _obs(self):
        s = self.sequences[self.i]
        return state_vector(s["terms"][self.t0:], s["leader"][self.t0:], self.n, self.horizon, s["environment"],
                            self.features, weights=self.weights, ext=s["ext"][self.t0:] if "ext" in s else None,
                            country=s.get("country"),
                            ctx_ref=s.get("ctx_ref"))

    def step(self, action):
        s = self.sequences[self.i]
        mu, sigma = decode(action)
        ll = gauss_loglik(s["z"], mu, sigma)
        r = float(max(ll, -LOG_FLOOR) / LOG_FLOOR)
        info = {"mu": float(mu), "sigma": float(sigma), "z": float(s["z"]), "seconds": self.n}
        done = self.n >= self.max_n
        self.n += 1
        return self._obs(), r, done, False, info
