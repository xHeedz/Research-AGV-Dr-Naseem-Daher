"""Parts of the additive network: the splines sum to 1, unknown inputs add nothing, and simple shapes are recognised."""
import numpy as np
import torch

from model.kan import AdditiveKAN, bspline_basis, symbolic_fit


def test_splines_sum_to_one_and_unknown_inputs_add_nothing():
    m = AdditiveKAN(2, grid_size=5, degree=3)
    x = torch.tensor([[-0.9, 0.3], [0.5, float("nan")]])
    assert torch.allclose(bspline_basis(x.nan_to_num(0.0), m.grid, 3).sum(-1), torch.ones(2, 2), atol=1e-5)
    with torch.no_grad():
        m.coef.fill_(1.0)
    assert m.curves(x)[1, 1] == 0.0


def test_a_square_is_recognised():
    x = np.linspace(0, 1, 50)
    name, a, c, r2 = symbolic_fit(x, 3 * x ** 2 + 1)
    assert name == "x^2" and np.isclose(a, 3) and np.isclose(c, 1) and r2 > 0.999
