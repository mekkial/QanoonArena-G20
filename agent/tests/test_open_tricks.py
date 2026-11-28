"""Open-leaderboard version (QA_OPEN=1). Checked on practice (dev) and training data only."""
from agent import build_agent
from agent.memory import get_memory
from agent.open_tricks import amendment_answer, unanswerable_reason
from harness.common import approx_tokens, read_jsonl
from harness.metrics import keywords_hit


def test_nonexistent_section_and_outside_law_are_unanswerable():
    assert unanswerable_reason("What does section 714 of the Pakistan Penal Code, 1860 provide?")
    assert unanswerable_reason("What does section 35 of the Punjab Tenancy Act, 1887 provide?")
    assert unanswerable_reason("What does section 33 of the Copyright Ordinance, 1962 provide?")


def test_answerable_questions_are_left_to_the_model():
    assert unanswerable_reason("What does section 379 of the Pakistan Penal Code, 1860 provide?") is None
    assert unanswerable_reason("Which section of the PPC defines theft?") is None
    assert unanswerable_reason("In Haji Khan v. The State, was bail under section 497 of the Code of "
                               "Criminal Procedure granted?") is None


def gold_turns(*files):
    for f in files:
        for s in read_jsonl(f"harness/data/{f}.jsonl"):
            for t in s["turns"]:
                if t.get("gold"):
                    yield s, t


def test_no_false_abstain_on_any_answerable_practice_or_training_question():
    bad = [t["user"] for s, t in gold_turns("dev", "train") if not t["gold"]["abstain"] and unanswerable_reason(t["user"])]
    assert bad == []


def test_most_should_refuse_questions_are_caught():
    t5 = [t["user"] for s, t in gold_turns("dev", "train") if t["gold"]["abstain"]]
    caught = sum(bool(unanswerable_reason(u)) for u in t5)
    assert caught / len(t5) >= 0.9, (caught, len(t5))


def test_amendment_answers_match_all_practice_t4_questions():
    ok = 0
    sessions = [s for s in read_jsonl("harness/data/dev.jsonl") if s["type"] == "T4"]
    for s in sessions:
        m = get_memory("M3")
        m.reset("x")
        for i, t in enumerate(s["turns"], 1):
            if t.get("gold"):
                mem = m.read("x", t["user"], 768, approx_tokens)
                got = amendment_answer(t["user"], mem.text)
                g = t["gold"]
                ok += bool(got and keywords_hit(got[0], g["answer_keywords"]) and got[1] == g["citations"])
            m.write("x", i, t["user"], None, {})
    assert ok == len(sessions)


def test_amendment_rule_needs_an_amendment_question_and_a_section_in_memory():
    mem = "SECTION [turn 1]: PPC-489F = Pakistan Penal Code, 1860, section 489F: Dishonestly issuing a cheque"
    assert amendment_answer("Which section applies to me?", mem) is None
    assert amendment_answer("Has this section been amended?", "FACT [turn 1]: no sections") is None


def test_open_agent_answers_without_calling_the_model(monkeypatch):
    monkeypatch.setenv("QA_OPEN", "1")
    bot = build_agent("M3", "mock")
    bot.reset("s")
    ans, info = bot.respond("s", 1, "What does section 714 of the Pakistan Penal Code, 1860 provide?")
    assert ans.abstain and ans.citations == [] and info["tokens_in"] == 0


def test_main_versions_are_unchanged_without_the_switch(monkeypatch):
    monkeypatch.delenv("QA_OPEN", raising=False)
    bot = build_agent("M3", "mock")
    bot.reset("s")
    _, info = bot.respond("s", 1, "What does section 714 of the Pakistan Penal Code, 1860 provide?")
    assert info["tokens_in"] > 0
