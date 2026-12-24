"""states of AI_opt: read from its own inputs, shown only above the level of normal driving"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from ai_opt_states import STATES, levels, signals  # noqa: E402


def test_states():
    normal = np.zeros((100, 9))
    normal[:, 2] = normal[:, 3] = np.linspace(0, 0.4, 100)
    lv = levels(normal)
    assert abs(lv[0] - 0.36) < 0.01 and lv[1] == lv[2] == 0
    x = np.zeros((3, 9))
    x[1, 3] = 0.5                      # drifts in the lane
    x[2, [2, 5, 7]] = 0.5, 0.2, 1      # close, over the limit, one harsh brake
    shown = [[q for q, o in zip(STATES, r) if o] for r in signals(x) > lv]
    assert shown == [[], ["drowsy"], ["following closely", "speeding", "harsh driving"]]
    assert not (signals(np.full((1, 9), np.nan)) > lv).any()
