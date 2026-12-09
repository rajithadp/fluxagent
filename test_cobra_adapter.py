"""Run locally (needs `pip install cobra`): checks the scipy FBA core against COBRApy on E. coli core."""
import cobra.io

from cobra_adapter import from_cobra
from fba import fba, knockout_scan


def test_matches_cobrapy_growth():
    cm = cobra.io.load_model("textbook")
    ref = cm.optimize().objective_value
    mine = fba(from_cobra(cm)).objective_value
    assert abs(ref - mine) < 1e-6, (ref, mine)           # about 0.8739 on glucose + oxygen


def test_anaerobic_matches_cobrapy():
    cm = cobra.io.load_model("textbook")
    cm.reactions.EX_o2_e.lower_bound = 0
    ref = cm.optimize().objective_value
    mine = fba(from_cobra(cm).with_bounds(EX_o2_e=(0.0, 1000.0))).objective_value
    assert abs(ref - mine) < 1e-6, (ref, mine)           # about 0.2117


def test_essential_reaction_count_is_sane():
    ess = [r for r, v in knockout_scan(from_cobra(cobra.io.load_model("textbook"))).items() if v["essential"]]
    assert 10 < len(ess) < 60, len(ess)


def test_gene_knockouts_match_cobrapy():
    from cobra.flux_analysis import single_gene_deletion
    from genes import gene_knockout_scan

    cm = cobra.io.load_model("textbook")
    mine = gene_knockout_scan(from_cobra(cm))
    ref = single_gene_deletion(cm)
    ref_growth = {next(iter(ids)): g for ids, g in zip(ref["ids"], ref["growth"])}
    wt = cm.optimize().objective_value
    mismatches = [g for g in mine if g in ref_growth
                  and abs(mine[g]["growth_ratio"] - (0.0 if ref_growth[g] != ref_growth[g] else ref_growth[g] / wt)) > 1e-3]
    assert not mismatches, mismatches[:10]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
