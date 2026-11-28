from agent.memory.m3_law import amendments, find_cases, in_force_on, note_year, parse_effective
from harness.common import read_jsonl


def test_note_year_is_latest_year_incl_two_digit_years():
    assert note_year("Subs, ins & added by Act XV of 2010, ss.3 4 (w.e.f. 3 10 2007).") == 2010
    assert note_year("Ins. by ord. 34 of 02, s. 2.") == 2002
    assert note_year("Subs. by A.O., 1949, Sch.") == 1949
    assert note_year("no year here") is None


def test_effective_date_formats():
    assert parse_effective("Act XV of 2010, ss.3 4 (w.e.f. 3 10 2007).") == "2007-10-03"
    assert parse_effective("2nd Sch. (w. e. f. the 14th October, 1955).") == "1955-10-14"
    assert parse_effective("(w.e.f. 14-10-1955).") == "1955-10-14"
    assert parse_effective("Ins. by Ord. 85 of 2002, s.2.") is None


def test_in_force_on():
    assert in_force_on(2010, "2007-10-03", "2008-12-20") == "yes"
    assert in_force_on(2002, None, "2001-05-10") == "no"
    assert in_force_on(2002, None, "2002-06-01") == "unclear"
    assert in_force_on(None, None, "2002-06-01") == "unclear"


def test_real_corpus_amendments():
    a = amendments("PPC-489F")
    assert len(a) == 1 and a[0].year == 2002 and a[0].effective is None
    assert amendments("CA-135") == ()
    assert amendments("NOPE-1") == ()


def test_practice_t4_gold_year_is_latest_note_year():
    # practice set only (allowed); proves the rule we document in MEMORY.md
    for s in read_jsonl("harness/data/dev.jsonl"):
        if s["type"] != "T4":
            continue
        gold = next(t["gold"] for t in s["turns"] if t["gold"])
        years = [a.year for a in amendments(gold["citations"][0]) if a.year]
        assert str(max(years)) in gold["answer_keywords"][0], s["session_id"]


def test_find_cases_by_party_names_and_number():
    assert "SHC-139220" in find_cases("Haji Javed Ahmed Jatoi v. The State, Criminal Appeal No. 441 of 2005")
    assert "SHC-143887" in find_cases("the judgment in Rawat and others v. The State")


def test_find_cases_no_false_positives_on_practice_statement_turns():
    for s in read_jsonl("harness/data/dev.jsonl"):
        if s["type"] in ("T3", "T4"):
            for t in s["turns"]:
                assert find_cases(t["user"]) == [], (s["session_id"], t["user"])
