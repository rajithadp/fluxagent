"""Agent-facing tools for metabolic modelling.

Each tool is a plain function on a Session, returns JSON-serialisable data, and never
raises: bad input comes back as {"error": ...} so an LLM can correct itself.
TOOL_SPECS follows the Anthropic tool-use schema (name, description, input_schema).
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field

from fba import Model, fba, fva, knockout_scan
from genes import gene_knockout, gene_knockout_scan, genes_of


@dataclass
class Session:
    base: Model
    current: Model = field(init=False)
    changes: list = field(default_factory=list)

    def __post_init__(self):
        self.current = self.base
        self._wt = fba(self.base)

    def _check(self, rxn: str):
        if rxn in self.current.reactions:
            return None
        close = difflib.get_close_matches(rxn, self.current.reactions, n=5, cutoff=0.5)
        return {"error": f"unknown reaction '{rxn}'", "did_you_mean": close}


def _r(x, nd=4):
    return round(float(x), nd) + 0.0  # + 0.0 turns -0.0 into 0.0


def list_reactions(s: Session, contains: str = "", limit: int = 30) -> dict:
    hits = [r for r in s.current.reactions if contains.lower() in r.lower()]
    return {"total_matches": len(hits), "reactions": hits[:limit], "objective": s.current.objective}


def get_bounds(s: Session, reaction: str) -> dict:
    if (e := s._check(reaction)):
        return e
    j = s.current.idx(reaction)
    return {"reaction": reaction, "lower": _r(s.current.lb[j]), "upper": _r(s.current.ub[j])}


def set_bounds(s: Session, reaction: str, lower: float, upper: float) -> dict:
    if (e := s._check(reaction)):
        return e
    if lower > upper:
        return {"error": "lower bound exceeds upper bound"}
    lower, upper = float(lower), float(upper)
    s.current = s.current.with_bounds(**{reaction: (lower, upper)})
    s.changes.append(f"bounds {reaction} = [{lower}, {upper}]")
    return {"ok": True, "active_changes": s.changes}


def knockout(s: Session, reaction: str) -> dict:
    if (e := s._check(reaction)):
        return e
    s.current = s.current.knockout(reaction)
    s.changes.append(f"knockout {reaction}")
    return {"ok": True, "active_changes": s.changes}


def knockout_gene(s: Session, gene: str) -> dict:
    known = genes_of(s.current)
    if gene not in known:
        return {"error": f"unknown gene '{gene}'",
                "did_you_mean": difflib.get_close_matches(gene, known, n=5, cutoff=0.5)}
    s.current, blocked = gene_knockout(s.current, gene)
    s.changes.append(f"gene knockout {gene}")
    return {"ok": True, "blocked_reactions": blocked,
            "note": "" if blocked else "no reaction is blocked (isozymes or other genes cover it)",
            "active_changes": s.changes}


def run_gene_knockout_scan(s: Session, threshold: float = 0.01) -> dict:
    scan = gene_knockout_scan(s.current, threshold)
    ess = sorted(g for g, v in scan.items() if v["essential"])
    sev = sorted(((g, v["growth_ratio"]) for g, v in scan.items() if not v["essential"] and v["growth_ratio"] < 0.99),
                 key=lambda kv: kv[1])[:10]
    return {"genes_tested": len(scan), "essential_genes": ess, "strongest_non_essential_effects": sev}


def reset(s: Session) -> dict:
    s.current, s.changes = s.base, []
    return {"ok": True, "active_changes": []}


def run_fba(s: Session, top_n: int = 8) -> dict:
    sol = fba(s.current)
    if sol.status != "optimal":
        return {"status": sol.status, "active_changes": s.changes,
                "note": "no feasible steady state: the constraints cannot satisfy mandatory fluxes "
                        "(e.g. maintenance ATP demand), so the cell cannot live, not just grow slowly"}
    wt = s._wt
    ratio = sol.objective_value / wt.objective_value if wt.objective_value else None
    top = sorted(sol.fluxes.items(), key=lambda kv: -abs(kv[1]))
    top = [(k, _r(v)) for k, v in top if abs(v) > 1e-9][:top_n]
    delta = sorted(((k, sol.fluxes[k] - wt.fluxes[k]) for k in sol.fluxes),
                   key=lambda kv: -abs(kv[1]))
    delta = [(k, _r(v)) for k, v in delta if abs(v) > 1e-9][:top_n]
    return {
        "status": "optimal",
        "objective": s.current.objective,
        "growth": _r(sol.objective_value),
        "growth_vs_wildtype": None if ratio is None else _r(ratio),
        "top_fluxes": top,
        "largest_changes_vs_wildtype": delta,
        "active_changes": s.changes,
    }


def run_fva(s: Session, fraction: float = 1.0, reactions: list | None = None) -> dict:
    if not 0 <= fraction <= 1:
        return {"error": "fraction must be between 0 and 1"}
    rng = fva(s.current, fraction)
    if reactions:
        bad = [r for r in reactions if r not in rng]
        if bad:
            return {"error": f"unknown reactions {bad}"}
        rng = {r: rng[r] for r in reactions}
    else:  # default: only reactions with a non-trivial range, to keep output short
        rng = {r: v for r, v in rng.items() if v[1] - v[0] > 1e-6}
    return {"fraction_of_optimum": fraction, "flux_ranges": {k: [_r(a), _r(b)] for k, (a, b) in list(rng.items())[:40]}}


def run_knockout_scan(s: Session, threshold: float = 0.01) -> dict:
    scan = knockout_scan(s.current, threshold)
    ess = sorted(r for r, v in scan.items() if v["essential"])
    sev = sorted(((r, v["growth_ratio"]) for r, v in scan.items() if not v["essential"] and v["growth_ratio"] < 0.99),
                 key=lambda kv: kv[1])[:10]
    return {"essential": ess, "strongest_non_essential_effects": sev}


TOOLS = {
    "list_reactions": list_reactions, "get_bounds": get_bounds, "set_bounds": set_bounds,
    "knockout": knockout, "knockout_gene": knockout_gene,
    "run_gene_knockout_scan": run_gene_knockout_scan, "reset": reset, "run_fba": run_fba, "run_fva": run_fva,
    "run_knockout_scan": run_knockout_scan,
}


def _spec(name, desc, props=None, required=None):
    return {"name": name, "description": desc,
            "input_schema": {"type": "object", "properties": props or {}, "required": required or []}}


TOOL_SPECS = [
    _spec("list_reactions", "Search reaction IDs by substring (e.g. 'EX_' for exchanges). Use before setting bounds.",
          {"contains": {"type": "string"}, "limit": {"type": "integer"}}),
    _spec("get_bounds", "Get current lower/upper flux bounds of a reaction.",
          {"reaction": {"type": "string"}}, ["reaction"]),
    _spec("set_bounds", "Set flux bounds of a reaction. For exchange reactions negative flux means uptake, "
          "so to block uptake set the lower bound to 0. Check get_bounds first.",
          {"reaction": {"type": "string"}, "lower": {"type": "number"}, "upper": {"type": "number"}},
          ["reaction", "lower", "upper"]),
    _spec("knockout", "Block a reaction (bounds to 0). Changes persist until reset.",
          {"reaction": {"type": "string"}}, ["reaction"]),
    _spec("knockout_gene", "Delete a gene: blocks every reaction whose gene rule can no longer be satisfied "
          "(isozymes may keep a reaction active). Changes persist until reset.",
          {"gene": {"type": "string"}}, ["gene"]),
    _spec("run_gene_knockout_scan", "Single-gene deletion screen using gene-reaction rules: essential genes and strongest growth effects.",
          {"threshold": {"type": "number"}}),
    _spec("reset", "Remove all bound changes and knockouts, back to the wild-type model."),
    _spec("run_fba", "Maximise the objective (growth) under the current constraints; returns growth, ratio vs wild type, top fluxes and biggest flux changes.",
          {"top_n": {"type": "integer"}}),
    _spec("run_fva", "Flux variability analysis: min/max flux per reaction at a fraction of optimal growth.",
          {"fraction": {"type": "number"}, "reactions": {"type": "array", "items": {"type": "string"}}}),
    _spec("run_knockout_scan", "Single-reaction knockout screen: lists essential reactions and strongest growth effects.",
          {"threshold": {"type": "number"}}),
]


def dispatch(s: Session, name: str, args: dict | None = None) -> dict:
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"unknown tool '{name}'", "available": sorted(TOOLS)}
    try:
        return fn(s, **(args or {}))
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
