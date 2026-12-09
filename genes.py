"""Gene-level knockouts from gene-protein-reaction (GPR) rules.

A rule such as "b1 and (b2 or b3)" says reaction needs b1 AND at least one of the
isozymes b2/b3. Rules are parsed with a small recursive-descent parser (no eval).
"""
from __future__ import annotations

import re

from fba import Model, fba

_TOKEN = re.compile(r"\(|\)|[^\s()]+")


def _tokens(rule: str) -> list:
    return _TOKEN.findall(rule)


def eval_gpr(rule: str, knocked: set) -> bool:
    """True if the reaction can still be catalysed when `knocked` genes are removed."""
    toks = _tokens(rule)
    if not toks:
        return True                                   # no gene association: always active
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take():
        nonlocal pos
        t = toks[pos]
        pos += 1
        return t

    def or_expr():
        val = and_expr()
        while peek() and peek().lower() == "or":
            take()
            val = and_expr() or val                   # evaluate both sides to consume tokens
        return val

    def and_expr():
        val = atom()
        while peek() and peek().lower() == "and":
            take()
            val = atom() and val
        return val

    def atom():
        t = take()
        if t == "(":
            v = or_expr()
            if peek() != ")":
                raise ValueError(f"unbalanced parentheses in GPR rule: {rule!r}")
            take()
            return v
        if t == ")" or t.lower() in ("and", "or"):
            raise ValueError(f"unexpected '{t}' in GPR rule: {rule!r}")
        return t not in knocked

    result = or_expr()
    if pos != len(toks):
        raise ValueError(f"trailing tokens in GPR rule: {rule!r}")
    return result


def genes_of(model: Model) -> list:
    out = set()
    for rule in model.gpr.values():
        out |= {t for t in _tokens(rule) if t not in "()" and t.lower() not in ("and", "or")}
    return sorted(out)


def gene_knockout(model: Model, genes) -> tuple:
    """Return (new_model, blocked_reactions) after removing the given genes."""
    knocked = set([genes] if isinstance(genes, str) else genes)
    blocked = [r for r, rule in model.gpr.items()
               if r in model.reactions and rule and not eval_gpr(rule, knocked)]
    new = model.with_bounds(**{r: (0.0, 0.0) for r in blocked}) if blocked else model
    return new, blocked


def gene_knockout_scan(model: Model, threshold: float = 0.01) -> dict:
    wt = fba(model).objective_value
    out = {}
    for g in genes_of(model):
        m, blocked = gene_knockout(model, g)
        s = fba(m)
        ratio = s.objective_value / wt if (wt > 0 and s.status == "optimal") else 0.0
        out[g] = {"growth_ratio": round(ratio + 0.0, 4), "essential": ratio < threshold,
                  "blocked_reactions": blocked}
    return out
