"""
The PPO agent that reads the complete model and decides when to give the label (Section VII of the paper).

State:   log odds, their change since the last look, seconds watched, 19 inputs of the model, highest danger of the last
         10 s, type of road.
Actions: watch 1, 5 or 15 more seconds, or answer "not aggressive" or "aggressive".
Reward:  +1 for a correct label, -1 for a wrong one, and for every second of watching a cost of 0.0002 (1 + 5 danger).
Limits:  no label before 5 s and none later than 60 s. At 60 s, or when the car leaves the view, the complete model gives
         the label.
"""
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv

FIRST, LAST, WAITS = 5, 60, np.array([1, 5, 15])
COST, DANGER_COST = 0.0002, 5.0
WATCH, NOT_AGGRESSIVE, AGGRESSIVE = 3, 3, 4          # actions 0 to 2 watch, 3 and 4 answer


class Recordings:
    """what the agent can look at: log odds (cars, seconds), inputs (cars, seconds, k), danger (cars, seconds)"""

    def __init__(self, odds, inputs, danger, aggressive, seconds, highway, pools=None):
        n = min(LAST, odds.shape[1])
        clip = lambda x: np.clip(x[:, :n], -6, 6).astype(np.float32)             # noqa: E731
        self.odds, self.inputs = clip(odds), clip(inputs)
        self.danger = np.nan_to_num(danger[:, :n]).astype(np.float32)
        self.aggressive, self.seconds = aggressive.astype(bool), np.minimum(seconds, n).astype(int)
        self.highway = highway.astype(np.float32)
        self.watched_danger = np.c_[np.zeros(len(odds)), np.cumsum(self.danger, 1)]
        self.recent_danger = np.stack([self.danger[:, max(0, t - 9):t + 1].max(1) for t in range(n)], 1)
        self.pools = pools                    # per class: groups of cars that are drawn with the same chance

    def state(self, car, n, last_odds):
        odds = self.odds[car, n - 1]
        x = np.c_[odds / 2, (odds - last_odds) / 2, n / 60, self.inputs[car, n - 1], self.recent_danger[car, n - 1],
                  self.highway[car]]
        return np.clip(x, -6, 6).astype(np.float32), odds


class WatchingEnv(VecEnv):
    """many cars watched in parallel; an episode is one car"""

    def __init__(self, recordings, parallel, seed):
        self.r, self.random = recordings, np.random.default_rng(seed)
        size = recordings.inputs.shape[2] + 5
        super().__init__(parallel, gym.spaces.Box(-6, 6, (size,), np.float32), gym.spaces.Discrete(5))
        self.car, self.n = np.zeros(parallel, int), np.ones(parallel, int)
        self.last_odds = np.zeros(parallel, np.float32)

    def _next_car(self, which):
        for j in which:                       # class, then data set, then car, each with the same chance
            groups = self.r.pools[self.random.integers(2)]
            cars = groups[self.random.integers(len(groups))]
            self.car[j] = cars[self.random.integers(len(cars))]
        self.n[which], self.last_odds[which] = 1, 0

    def _look(self):
        state, self.last_odds = self.r.state(self.car, self.n, self.last_odds)
        return state

    def reset(self):
        self._next_car(np.arange(self.num_envs))
        return self._look()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        r, car, n, action = self.r, self.car, self.n, self.actions
        reward = np.zeros(len(car), np.float32)
        wait = action < WATCH
        on = wait & (n < r.seconds[car])
        later = np.where(on, np.minimum(n + WAITS[np.minimum(action, 2)], r.seconds[car]), n)
        price = COST * ((later - n) + DANGER_COST * (r.watched_danger[car, later] - r.watched_danger[car, n]))
        reward[on] = -price[on]
        done = ~on
        label = np.where(wait, r.odds[car, n - 1] > 0, action == AGGRESSIVE)
        reward[done] = np.where(label == r.aggressive[car], 1.0, -1.0)[done]
        info = [{} for _ in car]
        self.n = later
        if done.any():
            last, _ = r.state(car, n, self.last_odds)
            for j in np.flatnonzero(done):
                info[j]["terminal_observation"] = last[j]
            self._next_car(np.flatnonzero(done))
        return self._look(), reward, done, info

    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [None] * self.num_envs

    def set_attr(self, name, value, indices=None):
        pass

    def env_method(self, name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        return [None] * self.num_envs


def train(recordings, seed, steps=1_000_000):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agent = PPO("MlpPolicy", WatchingEnv(recordings, 16, seed), seed=seed, ent_coef=0.003, n_steps=256, batch_size=512,
                gamma=1.0, device="cpu")
    with torch.no_grad():
        agent.policy.action_net.bias[:WATCH] += 2.0       # an untrained agent watches rather than answers
    agent.learn(steps)
    agent._last_obs = agent._last_episode_starts = None    # inputs of single cars are not stored with the agent
    return agent


def play(agent, recordings):
    """label and seconds watched for every car"""
    r = recordings
    cars = len(r.aggressive)
    n, last_odds, label = np.ones(cars, int), np.zeros(cars, np.float32), np.zeros(cars, bool)
    open_ = np.arange(cars)
    while len(open_):
        state, odds = r.state(open_, n[open_], last_odds[open_])
        last_odds[open_] = odds
        action = agent.predict(state, deterministic=True)[0]
        end = n[open_] >= r.seconds[open_]
        early = n[open_] < np.minimum(FIRST, r.seconds[open_])
        on = ~end & ((action < WATCH) | early)
        answered = open_[~on]
        label[answered] = np.where(action[~on] < WATCH, odds[~on] > 0, action[~on] == AGGRESSIVE)
        open_ = open_[on]
        step = np.where(action[on] < WATCH, WAITS[np.minimum(action[on], 2)], 1)       # too early to answer: one second
        n[open_] = np.minimum(n[open_] + step, r.seconds[open_])
    return label, n


def simple_limit(recordings, limit):
    """no learning: answer as soon as the log odds leave the band from -limit to limit"""
    r = recordings
    passed = np.abs(r.odds) > limit
    passed[:, :FIRST - 1] = False
    passed |= np.arange(r.odds.shape[1])[None] >= r.seconds[:, None] - 1
    n = passed.argmax(1) + 1
    return r.odds[np.arange(len(n)), n - 1] > 0, n


def fixed_time(recordings, n):
    """no learning: answer after n seconds"""
    n = np.minimum(n, recordings.seconds)
    return recordings.odds[np.arange(len(n)), n - 1] > 0, n
