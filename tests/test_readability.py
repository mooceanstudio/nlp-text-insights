import pytest

from nlp_insights.readability import analyze_readability, count_syllables


@pytest.mark.parametrize(
    "word,expected",
    [
        ("cat", 1),
        ("apple", 2),
        ("banana", 3),
        ("table", 2),
        ("readability", 5),
        ("the", 1),
        ("queue", 1),
    ],
)
def test_syllable_counts(word, expected):
    assert count_syllables(word) == expected


def test_syllable_floor_is_one():
    assert count_syllables("rhythm") >= 1
    assert count_syllables("") == 0


def test_simple_text_is_easy():
    text = "The cat sat on the mat. The dog ran fast."
    scores = analyze_readability(text)
    assert scores.flesch_reading_ease > 80
    assert scores.words == 10
    assert scores.sentences == 2


def test_complex_text_is_harder():
    simple = analyze_readability("The cat sat. The dog ran.")
    complex_text = analyze_readability(
        "Consequently, the multifaceted implementation necessitates "
        "comprehensive evaluation of numerous interdependent variables."
    )
    assert complex_text.flesch_reading_ease < simple.flesch_reading_ease
    assert complex_text.flesch_kincaid_grade > simple.flesch_kincaid_grade


def test_empty_text_is_zeroed():
    scores = analyze_readability("   ")
    assert scores.words == 0
    assert scores.flesch_reading_ease == 0.0
    assert scores.grade_description == "No measurable text"


def test_as_dict_keys():
    d = analyze_readability("A simple test sentence here.").as_dict()
    assert "flesch_reading_ease" in d
    assert "flesch_kincaid_grade" in d
    assert "grade_description" in d
