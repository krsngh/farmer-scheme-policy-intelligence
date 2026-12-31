import math

import pytest

from src.config import CANONICAL_SCHEMES
from src.preprocess import SCHEME_ABBREVIATIONS, clean_text, is_nil_response, normalize_scheme_name
from src.schemes import SCHEME_CATALOGUE, schemes_in


@pytest.mark.parametrize("raw", [None, math.nan, "", "   ", "nan", "N/A", "-", "None"])
def test_clean_text_turns_empty_answers_into_none(raw):
    assert clean_text(raw) is None


def test_clean_text_collapses_whitespace():
    assert clean_text("  Late   payment\n of money ") == "Late payment of money"


@pytest.mark.parametrize("answer", ["no", "No issues.", "NO PROBLEM", "nothing", "Nil", "n/a"])
def test_nil_answers_are_recognised(answer):
    assert is_nil_response(answer)


@pytest.mark.parametrize("answer", [None, math.nan, "No money came this year", "Delay in payment"])
def test_real_answers_are_not_nil(answer):
    assert not is_nil_response(answer)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("PM Kisan", "PM-KISAN"),
        ("pm-kisan samman nidhi", "PM-KISAN"),
        ("Raithu Bharosa", "Rythu Bharosa"),
        ("YSR Rythu Bharosa", "Rythu Bharosa"),
        ("KCC", "Kisan Credit Card"),
        ("PMFBY", "Crop Insurance"),
        ("Minimun selling prices", "Minimum Support Price"),
        ("enam", "e-NAM"),
        ("Pradhan Mantri Krishi Sinchai Yojana", "PM Krishi Sinchai Yojana"),
        ("Soil health card", "Soil Health Card"),
    ],
)
def test_scheme_spellings_map_to_one_name(raw, expected):
    assert normalize_scheme_name(raw) == expected


def test_only_the_first_named_scheme_is_kept():
    assert normalize_scheme_name("PM Kisan, Rythu Bharosa") == "PM-KISAN"
    assert normalize_scheme_name("Rythu Bharosa and PM Kisan") == "Rythu Bharosa"
    assert normalize_scheme_name("PM Kisan / KCC") == "PM-KISAN"


@pytest.mark.parametrize("raw", [None, "", "no", "None."])
def test_no_scheme_named_gives_none(raw):
    assert normalize_scheme_name(raw) is None


def test_unknown_scheme_is_unmatched():
    assert normalize_scheme_name("Free electricity") == "Other / Unmatched"


def test_every_normalised_name_is_in_the_catalogue():
    catalogue = {name for name, *_ in SCHEME_CATALOGUE}
    produced = set(CANONICAL_SCHEMES) | set(SCHEME_ABBREVIATIONS.values()) | {"Other / Unmatched"}
    assert produced <= catalogue


def test_schemes_in_finds_every_scheme_in_a_multi_select_answer():
    answer = "PM-KISAN, Rythu Bharosa, Kisan Credit Card (KCC), Pradhan Mantri Fasal Bima Yojana"
    assert schemes_in(answer) == {"PM-KISAN", "Rythu Bharosa", "Kisan Credit Card", "Crop Insurance"}


def test_schemes_in_does_not_read_kisan_credit_card_as_pm_kisan():
    assert schemes_in("Kisan Credit Card") == {"Kisan Credit Card"}


@pytest.mark.parametrize("answer", [None, math.nan, "", "None of these"])
def test_schemes_in_empty_answers(answer):
    assert schemes_in(answer) == set()
