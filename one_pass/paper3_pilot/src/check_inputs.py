"""Smoke test for the training-only digit adapter. No refitting or test rows."""

import numpy as np

from exact import exact_hidden, exact_poly, exact_reference, inputs, model_for


def check():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for validation checks")
    ids = set()
    for dataset, sizes, agreement in (
        ("optdigits", (571, 580), 121),
        ("pendigits", (1120, 1132), 111),
    ):
        dev, val, scale, selected = inputs(dataset)
        assert (len(dev), len(val)) == sizes
        assert len(selected) == len(set(selected)) == 128
        for seed in (7, 8, 9):
            model, profile = model_for(dataset, seed)
            ids.add(model["model_id"])
            hidden = exact_hidden(model, val[selected], scale)
            ref = exact_reference(model, hidden, scale)
            approx = exact_poly(model, profile, hidden, scale)
            assert ref.shape == approx.shape == (128, 10)
            count = int(np.sum(ref.argmax(1) == approx.argmax(1)))
            if seed == 7:
                assert count == agreement
            print(dataset, seed, count, "of 128 validation decisions agree")
    assert len(ids) == 6
    print("Six distinct models and both validation roles verified.")


if __name__ == "__main__":
    check()
