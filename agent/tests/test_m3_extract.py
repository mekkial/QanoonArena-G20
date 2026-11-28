from agent.memory.m3_extract import (find_dates, find_parties, find_sections, importance,
                                     is_correction, split_sentences)


def test_dates_common_formats():
    got = [(d.iso, d.precision) for d in find_dates(
        "It happened on 3 March 2025, the deal was on March 5, 2024, filed 15.3.2001, "
        "signed in January 2024 and we married in 2018.")]
    assert got == [("2025-03-03", "day"), ("2024-03-05", "day"), ("2001-03-15", "day"),
                   ("2024-01-01", "month"), ("2018-01-01", "year")]


def test_act_years_and_case_numbers_are_not_dates():
    assert find_dates("Under the Contract Act, 1872 in Suit No. 01 of 1990") == []


def test_yearless_date_uses_default_year():
    assert [d.iso for d in find_dates("Sorry, it was 5 March, not 3 March.", default_year=2025)] == \
        ["2025-03-05", "2025-03-03"]
    assert find_dates("it was 5 March") == []


def test_sections_with_act_and_letter_suffix():
    got = [(s.act, s.section) for s in find_sections(
        "section 489-F of the Pakistan Penal Code, 1860 and section 89A of the Code of Civil Procedure")]
    assert got == [("PPC", "489F"), ("CPC", "89A")]


def test_same_act_uses_default_act():
    got = [(s.act, s.section) for s in find_sections("He also mentioned section 55 of the same Act.", default_act="CA")]
    assert got == [("CA", "55")]


def test_crpc_section_is_skipped():
    assert find_sections("bail under Section 426 Cr.P.C. was granted", default_act="PPC") == []


def test_section_list():
    assert [s.section for s in find_sections("sections 54 and 55 of the Contract Act")] == ["54", "55"]


def test_negated_section():
    got = [(s.section, s.negated) for s in find_sections("I meant section 380, not section 379 of the PPC.")]
    assert got == [("380", False), ("379", True)]


def test_parties_and_negation():
    assert find_parties("It was my cousin, not my neighbour.") == [("cousin", False), ("neighbour", True)]


def test_correction_detection():
    assert is_correction("Sorry, it was 5 March, not 3 March.")
    assert is_correction("I meant section 380.")
    assert not is_correction("Someone took my phone on 3 March 2025.")


def test_importance_filters_filler():
    assert importance("Please keep your answer short.") == 0
    assert importance("I still have some messages from that time on my phone.") == 0
    assert importance("Someone took my motorbike from outside my house on 2 February 2025.") >= 3


def test_split_keeps_case_names_together():
    assert split_sentences("I read Rawat v. The State. It was decided in 2020.") == \
        ["I read Rawat v. The State.", "It was decided in 2020."]
