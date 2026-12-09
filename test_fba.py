import numpy as np
from fba import fba, fva, knockout_scan
from toy_model import build


def test_steady_state_and_bounds():
    m = build()
    s = fba(m)
    assert s.status == "optimal" and s.objective_value > 0
    v = np.array([s.fluxes[r] for r in m.reactions])
    assert np.allclose(m.S @ v, 0, atol=1e-7)          # mass balance
    assert np.all(v >= m.lb - 1e-7) and np.all(v <= m.ub + 1e-7)


def test_aerobic_beats_anaerobic():
    m = build()
    aer = fba(m).objective_value
    ana = fba(m.with_bounds(EX_o2=(0.0, 0.0))).objective_value
    assert aer > ana > 0


def test_growth_scales_with_glucose():
    m = build()
    g10 = fba(m.with_bounds(EX_glc=(-10, 0))).objective_value
    g5 = fba(m.with_bounds(EX_glc=(-5, 0))).objective_value
    assert g5 < g10                                      # maintenance cost makes it non-proportional


def test_knockouts_and_fva():
    m = build()
    scan = knockout_scan(m)
    assert scan["GLCt"]["essential"] and scan["GLYC"]["essential"]
    assert not scan["FERM"]["essential"]
    rng = fva(m, fraction=1.0)
    lo, hi = rng["BIOMASS"]
    assert abs(lo - hi) < 1e-6                           # objective pinned at optimum


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
