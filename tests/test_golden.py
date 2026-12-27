"""Golden values of every exchange term and time derivative.

A refactor of the right-hand side must leave these unchanged to rounding. The file
is rewritten with ``GAS_REGULATOR_WRITE_GOLDEN=1 pytest tests/test_golden.py`` and
only when the physics is meant to change.
"""
import json
import os
import pathlib

import numpy as np
import pytest
from conftest import M_SUN, random_state, restrict, with_fountain

from gas_regulator.model import flux_function
from gas_regulator.parameters import split_params
from gas_regulator.physics import derivatives

GOLDEN = pathlib.Path(__file__).parent / "data" / "golden_fluxes.json"
FLAGS = {
    "baseline": dict(model="baseline"),
    "hybrid": dict(model="hybrid"),
    "turb": dict(enable_turbulence=True),
    "turbcr": dict(enable_turbulence=True, enable_cosmic_rays=True),
    "fire2": dict(model="fire2"),
    "fire2cr": dict(model="fire2", enable_cosmic_rays=True),
}
EVERYTHING = dict(f_fountain=0.2, f_fountain_wind=0.5, wind_escape=0.5, f_BH=1e-3,
                  kappa_CR_slope=0.5, fountain_energy_share=0.3)
CASES = [(m, on, i) for m in FLAGS for on in (False, True) for i in range(4)]


def evaluate(model, on, i):
    """Flux and derivative dicts of one case, as plain floats."""
    rng = np.random.default_rng(1000 * list(FLAGS).index(model) + 10 * on + i)
    z, s = random_state(rng)
    s = restrict(with_fountain(s, rng, model) if on else s, model)
    if on:
        s["M_BH"] = 1e-4 * s["M_star"]
    params = {**FLAGS[model], **(EVERYTHING if on else {})}
    if on and model in ("turb", "turbcr"):
        params["use_nfw_timescales"] = True
    theta, name, use_ts, cooling, table = split_params(params)
    assert name == model
    halo = (2.0 * M_SUN / 3.154e7, 7.0) if on and i % 2 else None    # tabulated history
    f = flux_function(name)(z, s, 3e11 * M_SUN, theta, model=name, use_nfw_ts=use_ts,
                            cooling=cooling, cooling_table=table, halo=halo)
    d = derivatives(f, theta, name)
    out = {f"f_{k}": float(v) for k, v in f.items()}
    out.update({f"d_{k}": float(v) for k, v in d.items()})
    return out


def key(model, on, i, name):
    return f"{model}|{int(on)}|{i}|{name}"


def test_write_golden_file():
    if not os.environ.get("GAS_REGULATOR_WRITE_GOLDEN"):
        pytest.skip("set GAS_REGULATOR_WRITE_GOLDEN=1 to rewrite the golden file")
    data = {key(m, on, i, ""): evaluate(m, on, i) for m, on, i in CASES}
    GOLDEN.write_text(json.dumps(data, indent=0, sort_keys=True) + "\n")


@pytest.mark.parametrize("model,on,i", CASES)
def test_fluxes_and_derivatives_match_the_golden_file(model, on, i):
    stored = json.loads(GOLDEN.read_text())[key(model, on, i, "")]
    got = evaluate(model, on, i)
    assert set(stored) == set(got)
    for k, v in got.items():
        # 1e-9: other library versions round differences of nearly equal terms
        # differently at the 1e-12 level
        assert abs(v - stored[k]) <= 1e-9 * abs(stored[k]), (k, v, stored[k])
