import json

from tools import TOOL_SPECS, Session, dispatch
from toy_model import build


def test_specs_are_valid_and_cover_all_tools():
    from tools import TOOLS
    assert {t["name"] for t in TOOL_SPECS} == set(TOOLS)
    for t in TOOL_SPECS:
        assert t["input_schema"]["type"] == "object" and t["description"]


def test_no_oxygen_scenario():
    s = Session(build())
    assert dispatch(s, "get_bounds", {"reaction": "EX_o2"})["lower"] == -20.0
    assert dispatch(s, "set_bounds", {"reaction": "EX_o2", "lower": 0, "upper": 0})["ok"]
    out = dispatch(s, "run_fba", {})
    assert out["status"] == "optimal" and 0 < out["growth_vs_wildtype"] < 1
    assert out["active_changes"] == ["bounds EX_o2 = [0.0, 0.0]"]
    json.dumps(out)                                   # must be JSON-serialisable
    assert dispatch(s, "reset")["active_changes"] == []
    assert dispatch(s, "run_fba", {})["growth_vs_wildtype"] == 1.0


def test_errors_are_returned_not_raised():
    s = Session(build())
    e = dispatch(s, "knockout", {"reaction": "GLYCC"})
    assert "error" in e and "GLYC" in e["did_you_mean"]
    assert "error" in dispatch(s, "nope")
    assert "error" in dispatch(s, "run_fba", {"bogus": 1})
    assert "error" in dispatch(s, "set_bounds", {"reaction": "GLYC", "lower": 5, "upper": 1})


def test_knockout_and_scan():
    s = Session(build())
    dispatch(s, "knockout", {"reaction": "GLYC"})
    out = dispatch(s, "run_fba", {})
    assert out["status"] == "infeasible" and "growth" not in out
    dispatch(s, "reset")
    scan = dispatch(s, "run_knockout_scan", {})
    assert "GLYC" in scan["essential"]
    fv = dispatch(s, "run_fva", {"fraction": 0.9})
    json.dumps(fv)


def test_gene_rules_isozymes_and_complexes():
    from genes import eval_gpr, gene_knockout, gene_knockout_scan, genes_of
    assert eval_gpr("a and (b or c)", {"b"}) and not eval_gpr("a and (b or c)", {"b", "c"})
    assert not eval_gpr("a and (b or c)", {"a"}) and eval_gpr("", {"a"})
    for bad in ("a and", "(a or b", "a b"):
        try:
            eval_gpr(bad, set()); assert False, bad
        except (ValueError, IndexError):
            pass
    m = build()
    _, blocked = gene_knockout(m, "g_pdh1")
    assert blocked == []                               # isozyme covers PDH
    assert gene_knockout(m, ["g_nuo", "g_cyo"])[1] == ["RESP"]
    assert gene_knockout(m, "g_pfk")[1] == ["GLYC"]
    scan = gene_knockout_scan(m)
    assert scan["g_pfk"]["essential"] and not scan["g_pdh1"]["essential"]
    assert set(scan) == set(genes_of(m))


def test_gene_tools():
    s = Session(build())
    out = dispatch(s, "knockout_gene", {"gene": "g_pdh1"})
    assert out["ok"] and out["blocked_reactions"] == []
    assert "error" in dispatch(s, "knockout_gene", {"gene": "g_pfkk"})
    dispatch(s, "reset")
    assert dispatch(s, "knockout_gene", {"gene": "g_pfk"})["blocked_reactions"] == ["GLYC"]
    dispatch(s, "reset")
    assert "g_pfk" in dispatch(s, "run_gene_knockout_scan", {})["essential_genes"]


def test_sweep():
    from sweep import sweep_uptake
    rows = sweep_uptake(build(), "EX_o2", 20.0, steps=5)
    growth = [g for _, g in rows]
    assert growth == sorted(growth) and growth[-1] > growth[0] > 0   # more oxygen, more growth


def test_agent_loop_with_fake_client():
    """Exercise agent.run_agent with a scripted client (no network, no SDK)."""
    from types import SimpleNamespace as NS
    from agent import run_agent

    script = [
        [NS(type="tool_use", id="1", name="set_bounds", input={"reaction": "EX_o2", "lower": 0, "upper": 0})],
        [NS(type="tool_use", id="2", name="run_fba", input={})],
        [NS(type="text", text="done")],
    ]
    it = iter(script)
    client = NS(messages=NS(create=lambda **kw: NS(content=next(it))))
    answer, trace = run_agent("no oxygen?", Session(build()), client=client)
    assert answer == "done" and [t["tool"] for t in trace] == ["set_bounds", "run_fba"]
    assert trace[1]["output"]["status"] == "optimal"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
