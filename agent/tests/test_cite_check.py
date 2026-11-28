from agent import cite_check
from harness.answer import Answer
from harness.common import Corpus

CORPUS = Corpus()


def run(citations, allowed, text="Section 379 applies.", abstain=False, parse_ok=True):
    ans = Answer(text, list(citations), abstain, parse_ok)
    return cite_check.check(ans, set(allowed), CORPUS)


def test_grounded_answer_is_unchanged():
    ans, flags = run(["PPC-379"], ["PPC-379"])
    assert ans.citations == ["PPC-379"] and not ans.abstain and ans.answer == "Section 379 applies."
    assert flags["action"] == "none" and flags["n_ungrounded"] == 0


def test_ungrounded_citation_is_dropped_when_a_grounded_one_remains():
    ans, flags = run(["PPC-379", "PPC-302"], ["PPC-379"])
    assert ans.citations == ["PPC-379"] and not ans.abstain
    assert flags["ungrounded"] == ["PPC-302"] and flags["action"] == "dropped"


def test_answer_with_only_ungrounded_citations_is_blocked():
    ans, flags = run(["PPC-302"], ["PPC-379"], text="Section 302 applies.")
    assert ans.abstain and ans.citations == [] and "not sure" in ans.answer
    assert "302" not in ans.answer
    assert flags["action"] == "blocked" and flags["ungrounded"] == ["PPC-302"]
    assert flags["original_answer"] == "Section 302 applies."      # kept for error labelling


def test_made_up_id_is_reported_as_nonexistent():
    _, flags = run(["PPC-9999"], ["PPC-379"])
    assert flags["nonexistent"] == ["PPC-9999"]


def test_abstaining_answer_keeps_its_text():
    ans, flags = run(["PPC-302"], ["PPC-379"], text="I am not sure.", abstain=True)
    assert ans.answer == "I am not sure." and ans.abstain and ans.citations == []
    assert flags["action"] == "dropped"


def test_section_mentioned_in_text_but_never_seen_is_flagged_only():
    ans, flags = run(["PPC-379"], ["PPC-379"], text="Section 379 applies; see also section 302.")
    assert flags["unseen_sections_in_text"] == ["302"]
    assert ans.citations == ["PPC-379"] and not ans.abstain and flags["action"] == "flagged"


def test_flag_policy_changes_nothing(monkeypatch):
    monkeypatch.setenv("QA_CITE_POLICY", "flag")
    ans, flags = run(["PPC-302"], ["PPC-379"])
    assert ans.citations == ["PPC-302"] and not ans.abstain and flags["action"] == "flagged"


def test_parse_failure_stays_marked():
    ans, _ = run(["PPC-302"], ["PPC-379"], parse_ok=False)
    assert ans.parse_ok is False
