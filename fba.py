"""Minimal constraint-based modelling (FBA / FVA / knockouts) on scipy's HiGHS LP solver.

Deliberately dependency-light: numpy + scipy only. The same API shape is used by the
agent tools in tools.py, so the core can later be swapped for COBRApy on a real
genome-scale model.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Model:
    metabolites: tuple
    reactions: tuple
    S: np.ndarray          # metabolites x reactions
    lb: np.ndarray
    ub: np.ndarray
    objective: str
    gpr: dict = field(default_factory=dict)   # reaction id -> gene rule, e.g. "g1 and (g2 or g3)"

    @classmethod
    def from_reactions(cls, rxns: dict, objective: str, gpr: dict | None = None) -> "Model":
        """rxns: name -> (stoichiometry dict, lower bound, upper bound)."""
        mets = sorted({m for st, _, _ in rxns.values() for m in st})
        names = list(rxns)
        S = np.zeros((len(mets), len(names)))
        for j, n in enumerate(names):
            for m, c in rxns[n][0].items():
                S[mets.index(m), j] = c
        lb = np.array([rxns[n][1] for n in names], float)
        ub = np.array([rxns[n][2] for n in names], float)
        return cls(tuple(mets), tuple(names), S, lb, ub, objective, dict(gpr or {}))

    def idx(self, rxn: str) -> int:
        return self.reactions.index(rxn)

    def with_bounds(self, **bounds) -> "Model":
        lb, ub = self.lb.copy(), self.ub.copy()
        for r, (lo, hi) in bounds.items():
            lb[self.idx(r)], ub[self.idx(r)] = lo, hi
        return replace(self, lb=lb, ub=ub)

    def knockout(self, rxn: str) -> "Model":
        return self.with_bounds(**{rxn: (0.0, 0.0)})


@dataclass(frozen=True)
class Solution:
    status: str
    objective_value: float
    fluxes: dict


def _solve(model: Model, c: np.ndarray, lb=None, ub=None):
    lb = model.lb if lb is None else lb
    ub = model.ub if ub is None else ub
    return linprog(c, A_eq=model.S, b_eq=np.zeros(len(model.metabolites)),
                   bounds=list(zip(lb, ub)), method="highs")


def fba(model: Model) -> Solution:
    c = np.zeros(len(model.reactions))
    c[model.idx(model.objective)] = -1.0
    res = _solve(model, c)
    if not res.success:
        return Solution("infeasible", 0.0, {})
    v = {r: float(x) for r, x in zip(model.reactions, res.x)}
    return Solution("optimal", float(-res.fun), v)


def fva(model: Model, fraction: float = 1.0) -> dict:
    """Min/max flux of every reaction while keeping objective >= fraction * optimum."""
    opt = fba(model).objective_value
    lb = model.lb.copy()
    lb[model.idx(model.objective)] = max(lb[model.idx(model.objective)], fraction * opt)
    out = {}
    for j, r in enumerate(model.reactions):
        c = np.zeros(len(model.reactions))
        c[j] = 1.0
        lo = _solve(model, c, lb=lb).fun
        hi = -_solve(model, -c, lb=lb).fun
        out[r] = (round(float(lo), 9), round(float(hi), 9))
    return out


def knockout_scan(model: Model, threshold: float = 0.01) -> dict:
    """Growth after each single-reaction knockout, relative to wild type."""
    wt = fba(model).objective_value
    scan = {}
    for r in model.reactions:
        if r == model.objective:
            continue
        s = fba(model.knockout(r))
        ratio = s.objective_value / wt if wt > 0 else 0.0
        scan[r] = {"growth_ratio": round(ratio, 4), "essential": ratio < threshold}
    return scan
