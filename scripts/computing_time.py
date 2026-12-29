"""
Section VII: computing time of one score and of one decision of the agent, on one processor core.

    python scripts/computing_time.py
"""
import os
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from complete_model.inputs import INPUTS  # noqa: E402
from paths import AGENT_DIR  # noqa: E402


def median_ms(function, times):
    taken = []
    for _ in range(times):
        start = time.perf_counter()
        function()
        taken.append(time.perf_counter() - start)
    return 1000 * np.median(taken)


def main():
    torch.set_num_threads(1)
    random = np.random.default_rng(0)
    w, x = random.normal(size=len(INPUTS) + 1), random.normal(size=len(INPUTS))
    agent = PPO.load(os.path.join(AGENT_DIR, "all_0"), device="cpu")
    state = np.zeros((1, agent.observation_space.shape[0]), np.float32)
    print(f"score from the 22 inputs: {median_ms(lambda: 1 / (1 + np.exp(-(w[0] + x @ w[1:]))), 20000):.4f} ms")
    print(f"decision of the agent:    {median_ms(lambda: agent.predict(state, deterministic=True), 3000):.3f} ms")


if __name__ == "__main__":
    main()
