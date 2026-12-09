# FluxAgent

Natural-language flux balance analysis (FBA) with LLM tool use.

FluxAgent is a small, dependency-light toolkit for constraint-based metabolic modelling, with an
agent layer that lets an LLM explore a model by calling tools instead of guessing. Every number the
agent reports comes from an actual optimisation.

![Growth vs oxygen and glucose uptake limits on the E. coli core model](sweep.png)

## Motivation

Metabolic models turn multi-omics data into mechanistic hypotheses, but running them means
chaining many small steps: set exchange bounds, delete genes, run FBA, inspect flux changes. This
project explores automating that loop with an LLM agent while keeping the computation exact and
auditable. The solver core is plain numpy/scipy, and the agent only orchestrates it.

## Features

- **FBA, flux variability analysis (FVA)** and single-reaction knockout scans on scipy's HiGHS LP solver.
- **Gene-level knockouts** from gene-protein-reaction rules, with isozymes (`or`) and complexes (`and`) handled by a small parser (no `eval`).
- **Uptake sweeps**: growth against oxygen or glucose availability, with infeasible points shown explicitly.
- **COBRApy adapter**: load any COBRApy model (e.g. the BiGG `e_coli_core`) into the same `Model`.
- **Agent tools**: ten JSON-schema tools (bounds, reaction and gene knockouts, FBA, FVA, scans). Bad input is returned as an error with suggestions, never raised, so the LLM can self-correct.
- **Tool-use loop** for the Anthropic Messages API (`agent.py`).

## Validation

Results are checked against COBRApy on the E. coli core model: wild-type growth, anaerobic growth
and single-gene deletion phenotypes agree within tolerance (`test_cobra_adapter.py`). Offline unit
tests cover mass balance, bounds, knockouts, gene rules, sweeps and the agent loop with a scripted
client (`test_fba.py`, `test_tools.py`).

## Quick start

```bash
pip install -r requirements.txt
python test_fba.py && python test_tools.py     # offline tests
python test_cobra_adapter.py                   # compare against COBRApy
python sweep.py                                # tables + sweep.png
```

Use the tools directly, without any LLM:

```python
from tools import Session, dispatch
from toy_model import build            # or: from cobra_adapter import from_cobra

s = Session(build())
dispatch(s, "set_bounds", {"reaction": "EX_o2", "lower": 0, "upper": 0})
print(dispatch(s, "run_fba", {})["growth_vs_wildtype"])
```

Run the LLM agent (needs an Anthropic API key):

```bash
export ANTHROPIC_API_KEY=...
python agent.py "What happens to growth without oxygen?"
```

## Files

| File | Purpose |
|---|---|
| `fba.py` | FBA, FVA and reaction knockout scans |
| `genes.py` | Gene-level knockouts from GPR rules |
| `sweep.py` | Growth vs oxygen/glucose uptake limits |
| `tools.py` | Agent tools and JSON schemas |
| `agent.py` | LLM tool-use loop |
| `cobra_adapter.py` | COBRApy model to `Model` converter |
| `toy_model.py` | Small hand-built network for tests (not a curated reconstruction) |
| `test_*.py` | Tests |

## Design notes

- The agent never computes numbers itself; every figure comes from a tool call, and the full tool trace is returned.
- Exchange reactions use negative flux for uptake. Tool descriptions say so, and the agent is told to check bounds first.
- An infeasible result (for example, a knockout that makes maintenance ATP impossible) is reported as infeasible, not as zero growth.

## Status and limitations

- The agent loop is tested with a scripted client; evaluation of live LLM runs on real questions is still to do, so treat its summaries with care.
- Single knockouts only (reaction or gene); no double knockouts.
- No parsimonious FBA, no omics integration, no SBML loading beyond what COBRApy provides.

## License

MIT
