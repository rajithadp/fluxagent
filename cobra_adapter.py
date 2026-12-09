"""Convert a COBRApy model into the lightweight fba.Model so the same tools run on real models.

Untested in the sandbox (cobra is not installed there): run test_cobra_adapter.py locally.
"""
import numpy as np

from fba import Model


def from_cobra(cm) -> Model:
    from cobra.util.array import create_stoichiometric_matrix

    S = np.asarray(create_stoichiometric_matrix(cm), dtype=float)
    objective = next(r.id for r in cm.reactions if r.objective_coefficient != 0)
    return Model(
        metabolites=tuple(m.id for m in cm.metabolites),
        reactions=tuple(r.id for r in cm.reactions),
        S=S,
        lb=np.array([r.lower_bound for r in cm.reactions], float),
        ub=np.array([r.upper_bound for r in cm.reactions], float),
        objective=objective,
        gpr={r.id: r.gene_reaction_rule for r in cm.reactions if r.gene_reaction_rule},
    )
