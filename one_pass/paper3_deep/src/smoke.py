"""Run the exact independent and shared clients on a small synthetic problem."""

import numpy as np

from deep import forward
from environment import require_decoder
from lift import compile_bank, evaluate, ideal, py_one, zref
from mix import audit, signs


def main():
    require_decoder()
    rng = np.random.default_rng(42)
    x = rng.integers(-256, 257, size=(256, 16)) / 256
    # Use a fixed three-hidden-layer dyadic network with both coefficient signs.
    model = []
    for width in (16, 16, 16, 3):
        w = rng.integers(-16, 17, size=(width, 16)) / 64
        b = rng.integers(-16, 17, size=width) / 64
        if width <= 16 and len(model) >= 2:
            b.fill(0)
        model.append((w, b))
    z, _ = forward(x[:224], model)
    bank = compile_bank(model, z, (1, 4, 16, 64))
    signs_by_anchor = signs(z)
    first, reference, denominator = zref(x[224:], model)
    _, y = ideal(first, bank)
    pr, pm = audit(y, bank, signs_by_anchor, reference, denominator)
    assert np.all((pr < 0) | (pr == pm))
    _, independent = evaluate(y, bank)
    for i in range(len(y)):
        assert np.array_equal(py_one(y[i], bank), independent[i])
    assert 0 < (pr >= 0).sum() < (pm >= 0).sum() < len(y)
    print(
        f"Synthetic smoke test passed. {len(y)} inputs, {(pr >= 0).sum()} independent and {(pm >= 0).sum()} shared acceptances."
    )


if __name__ == "__main__":
    main()
