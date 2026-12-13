from blackbox import text as T


def test_stem_merges_inflections():
    assert T.stem("refunds") == T.stem("refunded") == T.stem("refund")
    assert T.stem("timing") == T.stem("time") == T.stem("timed")
    assert T.stem("policies") == T.stem("policy")


def test_numbers_are_normalized():
    assert T.numbers("$1,000 per minute and 99.90% uptime") == {"1000", "99.9"}
    assert "1000" in T.content_terms("up to 1,000 requests")


def test_clitics_and_contractions():
    assert T.content_terms("What's Lumen's plan?") == ["lumen", "plan"]
    assert T.has_negation("API keys don't expire") and T.has_negation("cannot be changed")
    assert not T.has_negation("Keys expire yearly")


def test_split_sentences_keeps_decimals_and_citations():
    s = T.split_sentences("Uptime is 99.95% [1]. Credits are 10% [2]. e.g. lower case stays.")
    assert s == ["Uptime is 99.95% [1].", "Credits are 10% [2]. e.g. lower case stays."]


def test_citations_extract_and_strip():
    assert T.extract_citations("Pro costs $59 [1][3].") == [1, 3]
    assert T.strip_citations("Pro costs $59 [1][3].") == "Pro costs $59."
    assert T.count_tokens("Hello, world! 42") == 5
