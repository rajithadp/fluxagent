"""Tiny hand-built central-carbon network for testing (not a curated metabolic reconstruction)."""
from fba import Model

INF = 1000.0


def build() -> Model:
    rxns = {
        # exchanges: negative flux = uptake
        "EX_glc": ({"glc_e": -1}, -10.0, 0.0),
        "EX_o2": ({"o2_e": -1}, -20.0, 0.0),
        "EX_co2": ({"co2_e": -1}, 0.0, INF),
        "EX_lac": ({"lac_e": -1}, 0.0, INF),
        # transport + central metabolism
        "GLCt": ({"glc_e": -1, "glc": 1}, 0.0, INF),
        "GLYC": ({"glc": -1, "pyr": 2, "atp": 2, "nadh": 2}, 0.0, INF),
        "PDH": ({"pyr": -1, "accoa": 1, "co2_e": 1, "nadh": 1}, 0.0, INF),
        "TCA": ({"accoa": -1, "co2_e": 2, "nadh": 3, "atp": 1}, 0.0, INF),
        "RESP": ({"nadh": -1, "o2_e": -0.5, "atp": 2.5}, 0.0, INF),
        "FERM": ({"pyr": -1, "nadh": -1, "lac_e": 1}, 0.0, INF),
        "ETOH": ({"accoa": -1, "nadh": -2, "etoh_e": 1}, 0.0, INF),
        "EX_etoh": ({"etoh_e": -1}, 0.0, INF),
        # hydrogenase: vents surplus reducing equivalents when O2 is absent
        "HYD": ({"nadh": -1, "h2_e": 1}, 0.0, INF),
        "EX_h2": ({"h2_e": -1}, 0.0, INF),
        # maintenance and biomass
        "ATPM": ({"atp": -1}, 1.0, INF),
        "BIOMASS": ({"accoa": -1, "pyr": -2, "atp": -10}, 0.0, INF),
    }
    gpr = {
        "GLCt": "g_glc",
        "GLYC": "g_pgi and g_pfk",
        "PDH": "g_pdh1 or g_pdh2",          # isozymes
        "TCA": "g_tca",
        "RESP": "g_nuo or g_cyo",           # two alternative complexes
        "FERM": "g_ldh",
        "ETOH": "g_adh",
    }
    return Model.from_reactions(rxns, objective="BIOMASS", gpr=gpr)
