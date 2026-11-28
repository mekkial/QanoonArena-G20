from agent.memory import get_memory
from agent.memory.m3_synonyms import legal_terms
from harness.common import approx_tokens


def test_everyday_words_map_to_statute_words():
    assert "theft" in legal_terms("Someone took my mobile phone from my shop.")
    assert "cheating" in legal_terms("I was scammed by a stranger.")
    assert "criminal intimidation" in legal_terms("He keeps threatening me.")


def test_no_terms_for_neutral_text():
    assert legal_terms("I have already talked to my family about it.") == ""
    assert legal_terms("It took three weeks to get a date.") == ""


def test_hint_carries_legal_terms_from_any_user_statement():
    m = get_memory("M3")
    m.reset("s")
    m.write("s", 1, "Something happened at my shop on 3 March 2025.", None, {})
    m.write("s", 2, "My phone was stolen by a man.", None, {})
    r = m.read("s", "Which section applies?", 768, approx_tokens)
    assert "theft" in r.retrieval_hint
    assert "theft" not in r.text          # only the search query changes, not the prompt
