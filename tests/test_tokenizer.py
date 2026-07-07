from nlp_insights import tokenizer


def test_tokenize_basic():
    assert tokenizer.tokenize("Hello, World!") == ["hello", "world"]


def test_tokenize_preserves_case_when_requested():
    assert tokenizer.tokenize("Hello World", lowercase=False) == ["Hello", "World"]


def test_tokenize_keeps_internal_apostrophes_and_hyphens():
    toks = tokenizer.tokenize("It's a state-of-the-art design, don't you think?")
    assert "it's" in toks
    assert "state-of-the-art" in toks
    assert "don't" in toks


def test_tokenize_strips_surrounding_punctuation():
    assert tokenizer.tokenize("(price: $19.99)") == ["price", "19", "99"]


def test_normalize_collapses_whitespace_and_quotes():
    text = "Hello    world\t— “quoted”"
    out = tokenizer.normalize(text)
    assert "  " not in out
    assert '"quoted"' in out
    assert "-" in out


def test_sentences_basic_split():
    text = "This is one. This is two! And a third?"
    assert tokenizer.sentences(text) == [
        "This is one.",
        "This is two!",
        "And a third?",
    ]


def test_sentences_respects_abbreviations():
    text = "Dr. Smith arrived early. He was pleased."
    sents = tokenizer.sentences(text)
    assert sents == ["Dr. Smith arrived early.", "He was pleased."]


def test_sentences_empty_input():
    assert tokenizer.sentences("   ") == []


def test_remove_stop_words():
    toks = tokenizer.tokenize("the quick brown fox and the lazy dog")
    filtered = tokenizer.remove_stop_words(toks)
    assert "the" not in filtered
    assert "and" not in filtered
    assert "quick" in filtered and "fox" in filtered
