"""Growth as a function of nutrient availability (e.g. oxygen or glucose uptake limit).

    python sweep.py            # prints tables, saves sweep.png if matplotlib is installed
"""
from __future__ import annotations

import numpy as np

from fba import Model, fba


def sweep_uptake(model: Model, exchange: str, max_uptake: float, steps: int = 11) -> list:
    """Growth when the uptake of `exchange` is limited to 0..max_uptake (flux units)."""
    out = []
    for u in np.linspace(0.0, max_uptake, steps):
        s = fba(model.with_bounds(**{exchange: (-float(u), float(model.ub[model.idx(exchange)]))}))
        out.append((round(float(u), 4), round(s.objective_value, 4) if s.status == "optimal" else None))
    return out


def _ids(model: Model):
    for glc, o2 in (("EX_glc__D_e", "EX_o2_e"), ("EX_glc", "EX_o2")):   # COBRApy core / toy ids
        if glc in model.reactions and o2 in model.reactions:
            return glc, o2
    raise SystemExit("could not find glucose/oxygen exchange reactions")


def load_model() -> Model:
    try:
        import cobra.io
        from cobra_adapter import from_cobra
        return from_cobra(cobra.io.load_model("textbook"))
    except ImportError:
        from toy_model import build
        return build()


if __name__ == "__main__":
    m = load_model()
    glc, o2 = _ids(m)
    series = {"oxygen": (o2, 20.0), "glucose": (glc, 20.0)}
    results = {name: sweep_uptake(m, ex, mx) for name, (ex, mx) in series.items()}
    for name, rows in results.items():
        print(f"\nGrowth vs {name} uptake limit")
        for u, g in rows:
            print(f"  {u:7.2f}  {g}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
        for ax, (name, rows) in zip(axes, results.items()):
            ok = [(u, g) for u, g in rows if g is not None]
            bad = [u for u, g in rows if g is None]
            ax.plot([u for u, _ in ok], [g for _, g in ok], marker="o")
            if bad:  # infeasible: the cell cannot even meet its maintenance demand
                ax.plot(bad, [0] * len(bad), "x", color="tab:red", markersize=9, label="infeasible")
                ax.legend(frameon=False)
            ax.set_xlabel(f"{name} uptake limit"); ax.set_ylabel("growth (objective)"); ax.set_title(name)
        fig.tight_layout(); fig.savefig("sweep.png", dpi=150)
        print("\nsaved sweep.png")
    except ImportError:
        print("\n(install matplotlib to save sweep.png)")
