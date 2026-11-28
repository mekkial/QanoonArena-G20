from agent.memory import get_memory
from harness.common import approx_tokens


def chat(msgs, sid="s"):
    m = get_memory("M3")
    m.reset(sid)
    for i, msg in enumerate(msgs, 1):
        m.write(sid, i, msg, None, {})
    return m


def test_topic_from_turn_1_survives_filler_and_feeds_retrieval():
    m = chat(["Someone stole my motorbike from outside my house on 2 February 2025.",
              "I have already talked to my family about it.",
              "The other person involved is my neighbour.",
              "I still have some messages from that time on my phone."])
    r = m.read("s", "Based on what I told you at the start, which section applies?", 768, approx_tokens)
    assert r.text.startswith("FACT [turn 1]: Someone stole my motorbike")
    assert "DATE [turn 1]: 2025-02-02" in r.text and "PARTIES: neighbour" in r.text
    assert "family" not in r.text and "messages" not in r.text          # filler is never stored
    assert "motorbike" in r.retrieval_hint and "stole" in r.retrieval_hint


def test_section_named_early_gives_law_version_and_as_of_check():
    m = chat(["My supplier gave me a cheque that bounced; I am reading section 489F of the Pakistan Penal Code, 1860.",
              "The cheque was dishonoured on 10 May 2001.",
              "Please keep your answer short."])
    r = m.read("s", "Has that section been amended, and did it apply on that day?", 768, approx_tokens)
    assert r.doc_ids == ["PPC-489F"]
    assert "SECTION [turn 1]: PPC-489F = Pakistan Penal Code, 1860, section 489F" in r.text
    assert "most recent amendment year: 2002" in r.text
    assert "AS OF 2001-05-10: amendments already in force: none; not yet in force: 2002" in r.text
    assert "AMENDMENT of PPC-489F [2002]: Ins. by Ord. 85 of 2002" in r.text
    assert "section 489F" in r.retrieval_hint


def test_same_act_and_first_section_order():
    m = chat(["My question is about section 54 of the Contract Act, 1872.",
              "My lawyer also mentioned section 55 of the same Act."])
    r = m.read("s", "Going back to the first section: any amendment?", 768, approx_tokens)
    assert r.text.index("SECTION [turn 1]: CA-54") < r.text.index("SECTION [turn 2]: CA-55")


def test_correction_retires_old_date_and_party():
    m = chat(["Someone took my mobile phone from my shop on 3 March 2025.",
              "I know who did it. It was my neighbour.",
              "Sorry, it was 5 March, not 3 March. And it was my cousin, not my neighbour."])
    r = m.read("s", "Which law applies?", 768, approx_tokens)
    assert "DATE [turn 3]: 2025-03-05" in r.text
    assert "DATE [turn 1]: 2025-03-03" not in r.text
    assert "the earlier date 2025-03-03 is wrong; use 2025-03-05" in r.text
    assert "PARTIES: cousin" in r.text and "the other party is not the neighbour" in r.text
    assert "(corrected by the user in turn 3)" in r.text      # old fact sentences are flagged


def test_correction_without_not_replaces_newest_section():
    m = chat(["I am reading section 379 of the Pakistan Penal Code.", "Sorry, I meant section 380."])
    r = m.read("s", "q", 768, approx_tokens)
    assert r.doc_ids == ["PPC-380"] and "no longer refers to PPC-379" in r.text


def test_tight_budget_keeps_the_most_important_lines():
    m = chat(["My supplier gave me a cheque that bounced; I am reading section 489F of the Pakistan Penal Code, 1860.",
              "The cheque was dishonoured on 10 May 2001."])
    r = m.read("s", "q", 60, approx_tokens)
    assert approx_tokens(r.text) <= 60
    assert r.text.startswith("FACT [turn 1]")
    assert "AMENDMENT of" not in r.text


def test_budget_cap_env_knob(monkeypatch):
    monkeypatch.setenv("QA_M3_BUDGET", "60")
    m = chat(["My supplier gave me a cheque that bounced; I am reading section 489F of the Pakistan Penal Code, 1860."])
    assert approx_tokens(m.read("s", "q", 768, approx_tokens).text) <= 60


def test_temporal_off_env_knob(monkeypatch):
    monkeypatch.setenv("QA_M3_TEMPORAL", "0")
    m = chat(["I am reading section 489F of the Pakistan Penal Code, 1860."])
    t = m.read("s", "q", 768, approx_tokens).text
    assert "SECTION" in t and "LAW VERSION" not in t and "AMENDMENT" not in t


def test_bot_answer_and_retrieved_docs_are_never_stored():
    m = get_memory("M3")
    m.reset("s")

    class FakeAnswer:
        answer = "Section 30 of the Arms Act applies."
        citations = ["AA-30"]

    m.write("s", 1, "Please keep your answer short.", FakeAnswer(), {"hits": ["PPC-302"], "raw": "PPC-302"})
    r = m.read("s", "q", 768, approx_tokens)
    assert r.text == "" and r.doc_ids == [] and r.retrieval_hint == ""


def test_sessions_are_isolated_and_reset_forgets():
    m = chat(["Someone stole my motorbike on 2 February 2025."], sid="a")
    m.reset("b")
    assert m.read("b", "q", 768, approx_tokens).text == ""
    m.reset("a")
    assert m.read("a", "q", 768, approx_tokens).text == ""


def test_opening_statement_is_kept_even_without_known_keywords():
    # none of these words are in the importance vocabulary
    m = chat(["Hello.",
              "I want to understand easements of necessity for a landlocked field. It began on 4 July 2024.",
              "Please keep your answer short."])
    r = m.read("s", "Which section applies?", 768, approx_tokens)
    assert r.text.startswith("FACT [turn 2]: I want to understand easements of necessity")
    assert "easements" in r.retrieval_hint and "landlocked" in r.retrieval_hint
    assert "Hello" not in r.text and "answer short" not in r.text
