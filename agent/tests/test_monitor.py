import json

from agent.monitor.dashboard import build_html, load_runs, mean_sd
from agent.monitor.error_candidates import suggest_code


def write_run(d, cfg, seed, score, tok, unground):
    s = {"score": score, "accuracy": 0.5, "citation_f1": 0.4, "tokens_per_turn": tok, "latency_p50_ms": 100,
         "latency_p95_ms": 200, "ungrounded_rate": unground, "n_turns": 10}
    (d / f"G20_{cfg}_dev_s{seed}.json").write_text(json.dumps({"summary": s, "backend": "hf"}))


def test_load_runs_groups_by_version_and_seed(tmp_path):
    write_run(tmp_path, "M0+A0", 13, 40, 1000, 0.1)
    write_run(tmp_path, "M0+A0", 42, 44, 1100, 0.2)
    write_run(tmp_path, "M3+A0", 13, 50, 1200, 0.0)
    (tmp_path / "G21_M0+A0_dev_s13.json").write_text("{}")          # other group: ignored
    runs = load_runs("G20", "dev", tmp_path)
    assert sorted(runs) == ["M0+A0", "M3+A0"] and sorted(runs["M0+A0"]) == [13, 42]


def test_mean_sd():
    assert mean_sd([40, 44]) == (42.0, 2.8284271247461903)
    assert mean_sd([5]) == (5.0, 0.0)


def test_html_lists_every_version_and_metric(tmp_path):
    write_run(tmp_path, "M0+A0", 13, 40, 1000, 0.1)
    write_run(tmp_path, "M3+A1", 13, 55, 1300, 0.0)
    html = build_html(load_runs("G20", "dev", tmp_path), "G20", "dev")
    for word in ("M0+A0", "M3+A1", "Score", "Tokens per turn", "Latency", "Ungrounded", "<svg"):
        assert word in html


def row(**kw):
    base = dict(correct=0, abstain_expected=0, abstained=0, parse_ok=1, ungrounded_cites=0, family="T1")
    return base | kw


def test_error_code_rules():
    gold = {"citations": ["PPC-379"], "memory_dependent": False}
    assert suggest_code(row(parse_ok=0), gold, ["PPC-379"])[0] == "E8"
    assert suggest_code(row(abstain_expected=1), {"citations": []}, [])[0] == "E6"
    assert suggest_code(row(abstained=1), gold, ["PPC-379"])[0] == "E7"
    assert suggest_code(row(abstained=1), gold, ["PPC-302"])[0] == "E1"
    assert suggest_code(row(ungrounded_cites=1), gold, ["PPC-379"])[0] == "E5"
    assert suggest_code(row(), gold, ["PPC-302"])[0] == "E1"
    assert suggest_code(row(), {"citations": ["PPC-379"], "memory_dependent": True}, ["PPC-302"])[0] == "E3"
    assert suggest_code(row(family="T4"), {"citations": ["PPC-17"], "memory_dependent": True}, ["PPC-17"])[0] == "E2"
    assert suggest_code(row(family="T3"), {"citations": ["PPC-86"], "memory_dependent": True}, ["PPC-86"])[0] == "E4"
    assert suggest_code(row(), gold, ["PPC-379"])[0] == "E5"
