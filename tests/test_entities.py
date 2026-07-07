from nlp_insights.entities import extract_entities, group_by_type


def _types(text):
    return {e.type for e in extract_entities(text)}


def test_email_extraction():
    ents = extract_entities("Contact us at help@example.com today.")
    emails = [e.text for e in ents if e.type == "email"]
    assert emails == ["help@example.com"]


def test_url_extraction():
    ents = extract_entities("See https://www.example.com/page for details.")
    urls = [e.text for e in ents if e.type == "url"]
    assert urls == ["https://www.example.com/page"]


def test_money_extraction():
    ents = extract_entities("It costs $1,299 or about £999.")
    money = {e.text for e in ents if e.type == "money"}
    assert "$1,299" in money
    assert "£999" in money


def test_percent_and_date():
    text = "Sales rose 25% on 03/12/2026 compared to last year."
    types = _types(text)
    assert "percent" in types
    assert "date" in types


def test_hashtag_and_mention():
    ents = extract_entities("Thanks @northwind for the #GreatService today.")
    mentions = {e.text for e in ents if e.type == "mention"}
    hashtags = {e.text for e in ents if e.type == "hashtag"}
    assert "@northwind" in mentions
    assert "#GreatService" in hashtags


def test_proper_noun_extraction():
    ents = extract_entities("Northwind Electronics shipped the Aurora X2 laptop.")
    nouns = {e.text for e in ents if e.type == "proper_noun"}
    assert "Northwind Electronics" in nouns


def test_offsets_are_valid():
    text = "Email help@example.com now."
    for e in extract_entities(text):
        assert text[e.start:e.end] == e.text


def test_no_overlapping_spans():
    text = "Reach me at help@example.com or https://example.com anytime."
    ents = extract_entities(text)
    spans = sorted((e.start, e.end) for e in ents)
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert start >= end


def test_group_by_type_dedupes():
    text = "Email a@b.com and a@b.com again."
    grouped = group_by_type(extract_entities(text))
    assert grouped["email"] == ["a@b.com"]


def test_empty_text():
    assert extract_entities("") == []
