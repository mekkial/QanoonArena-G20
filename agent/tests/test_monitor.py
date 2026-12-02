import json

from agent.monitor.dashboard import build_html, load_runs, mean_sd
from agent.monitor.error_candidates import suggest_code


from harness.evaluate import RESULT_COLUMNS


def write_run(d, cfg, seed, correct, tok, unground=0, n=4):
    import csv
    with open(d / f"G20_{cfg}_dev_s{seed}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        w.writeheader()
        for i in range(n):
            w.writerow({k: "" for k in RESULT_COLUMNS} | dict(
                config=cfg, seed=seed, session_id=f"S{i}", turn=1, family="T1", correct=correct,
                cite_precision=1, cite_recall=1, abstain_expected=0, abstained=0, memory_recall="",
                ungrounded_cites=unground, parse_ok=1, tokens_in=tok, tokens_out=0, latency_ms=100, mem_tokens=0))


def test_load_runs_groups_by_version_and_seed(tmp_path):
    write_run(tmp_path, "M0+A0", 13, 1, 1000)
    write_run(tmp_path, "M0+A0", 42, 0, 1000)
    write_run(tmp_path, "M3+A0", 13, 1, 1200)
    (tmp_path / "G21_M0+A0_dev_s13.csv").write_text("x")             # other group: ignored
    runs = load_runs("G20", "dev", tmp_path)
    assert sorted(runs) == ["M0+A0", "M3+A0"] and sorted(runs["M0+A0"]) == [13, 42]


def test_scores_use_the_m0_token_baseline_not_the_run_json(tmp_path):
    write_run(tmp_path, "M0+A0", 13, 1, 1000)
    write_run(tmp_path, "M3+A0", 13, 1, 2000)       # twice the tokens -> efficiency 0.5
    runs = load_runs("G20", "dev", tmp_path)
    assert runs["M0+A0"][13]["efficiency"] == 1.0
    assert runs["M3+A0"][13]["efficiency"] == 0.5
    assert runs["M3+A0"][13]["score"] == runs["M0+A0"][13]["score"] - 7.5


def test_mean_sd():
    assert mean_sd([40, 44]) == (42.0, 2.8284271247461903)
    assert mean_sd([5]) == (5.0, 0.0)


def test_html_lists_every_version_and_metric(tmp_path):
    write_run(tmp_path, "M0+A0", 13, 1, 1000, 1)
    write_run(tmp_path, "M3+A1", 13, 0, 1300)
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


def test_latency_override_replaces_only_latency_and_is_labelled(tmp_path):
    from collections import Counter
    res, over = tmp_path / "res", tmp_path / "over"
    res.mkdir(); over.mkdir()
    write_run(res, "M0+A0", 13, 1, 1000)
    write_run(res, "M3+A1", 13, 1, 1000)
    write_run(over, "M3+A1", 13, 1, 1000)
    # the re-run is faster: 20 ms instead of 100 ms per turn
    text = (over / "G20_M3+A1_dev_s13.csv").read_text().replace(",100,0,", ",20,0,")
    (over / "G20_M3+A1_dev_s13.csv").write_text(text)
    runs = load_runs("G20", "dev", res)
    fast = load_runs("G20", "dev", over)
    html = build_html(runs, "G20", "dev", {"M3+A1": Counter(blocked=3, none=97)}, latency_runs=fast)
    assert "same-hardware" in html
    assert runs["M3+A1"][13]["latency_p50_ms"] == 100 and fast["M3+A1"][13]["latency_p50_ms"] == 20
    assert "blocked by the citation checker" in html and "3.0" in html     # 3 of 100 turns
