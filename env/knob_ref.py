"""
Labeling agent with tunable knobs (Dr. Daher, 11 Nov 2026): the reward settings and the formula weights are inputs of
the agent, drawn at random for every episode during training, so after training they can be turned without
retraining (one policy for every setting, as in reward conditioned or multi objective RL).

Knobs (default = the fixed risk reward of env/labeling_ref.py):
  wait_cost   cost of one second watched                       0.002   log uniform 0.0005 to 0.008
  danger      factor on that cost per unit of danger            5       uniform 0 to 10
  miss        extra cost per unit of danger for a missed aggressive driver   2   uniform 0 to 4
  speed_x     multiplier on the formula weight of speed         1       log uniform 0.25 to 4
  lane_x      multiplier on the formula weight of lane offset   1       log uniform 0.25 to 4
Reward per second watched: -wait_cost (1 + danger d_t); label: +1 right, -1 wrong; missed aggressive:
-(1 + miss max d_t). Formula weights: REF_WEIGHTS x (speed_x, 1, 1, lane_x), rescaled to sum to 1; they shape the
score features of the state (pts_*, score_*), not the reward.
The state gets five more inputs (KNOB_FEATURES), each about -1 to 1, so the policy knows the current setting.
"""
import numpy as np

from env.labeling_ref import LabelingRefEnv
from model.aggressiveness_model import REF_WEIGHTS

DEFAULT = {"wait_cost": 0.002, "danger": 5.0, "miss": 2.0, "speed_x": 1.0, "lane_x": 1.0}
KNOB_FEATURES = ["k_wait", "k_danger", "k_miss", "k_speed", "k_lane"]


def knob_vector(k):
    return np.array([np.log(k["wait_cost"] / 0.002) / np.log(4.0), k["danger"] / 5.0 - 1.0, k["miss"] / 2.0 - 1.0,
                     np.log(k["speed_x"]) / np.log(4.0), np.log(k["lane_x"]) / np.log(4.0)], dtype=np.float32)


def knob_weights(k):
    w = np.asarray(REF_WEIGHTS, float) * np.array([k["speed_x"], 1.0, 1.0, k["lane_x"]])
    return tuple(w / w.sum())


def sample_knobs(rng):
    return {"wait_cost": float(np.exp(rng.uniform(np.log(0.0005), np.log(0.008)))), "danger": float(rng.uniform(0, 10)),
            "miss": float(rng.uniform(0, 4)), "speed_x": float(np.exp(rng.uniform(np.log(0.25), np.log(4.0)))),
            "lane_x": float(np.exp(rng.uniform(np.log(0.25), np.log(4.0))))}


class KnobEnv(LabelingRefEnv):
    """knobs=None: drawn at random every episode (training); a dict: fixed (evaluation or a fixed agent).
    conditioned=False: the knob inputs are left out of the state (a plain agent trained at one fixed setting)."""

    def __init__(self, sequences, classes, features, knobs=None, conditioned=True, **kw):
        self.fixed = None if knobs is None else {**DEFAULT, **knobs}
        self.conditioned = conditioned
        self.knobs = dict(self.fixed or DEFAULT)
        super().__init__(sequences, classes, features=list(features), risk=True, **kw)
        if conditioned:
            from gymnasium import spaces
            self.observation_space = spaces.Box(-2.0, 2.0, shape=(len(self.features) + len(KNOB_FEATURES),),
                                                dtype=np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            super().reset(seed=seed)                     # seed the generator before drawing the knobs
        self.knobs = dict(self.fixed) if self.fixed else sample_knobs(self.np_random)
        self.weights = knob_weights(self.knobs)
        self.wait_cost = self.knobs["wait_cost"]
        return super().reset(seed=None, options=options)

    def _obs(self):
        o = super()._obs()
        return np.r_[o, knob_vector(self.knobs)].astype(np.float32) if self.conditioned else o

    def step(self, action):
        s = self.sequences[self.i]
        info = {"seconds": self.n, "true": s["label"]}
        k = self.knobs
        if action < len(self.waits):
            if self.n >= self.max_n:
                info["predicted"] = None
                return self._obs(), -1.0, True, False, info
            steps = min(self.waits[action], self.max_n - self.n)
            r = -sum(k["wait_cost"] * (1.0 + k["danger"] * self._danger(self.n + j)) for j in range(steps))
            self.n += steps
            return self._obs(), r, False, False, info
        pred = self.classes[action - len(self.waits)]
        info["predicted"] = pred
        r = 1.0 if pred == s["label"] else -1.0
        if s["label"] == "aggressive" and pred != "aggressive" and "ext" in s:
            r = -(1.0 + k["miss"] * float(np.max(s["ext"][self.t0:self.t0 + self.n, 3])))
        return self._obs(), r, True, False, info
