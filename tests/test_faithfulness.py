from blackbox import faithfulness as F

CHUNKS = [
    {"id": "refund#0", "title": "Refund policy",
     "text": "Lumen refunds annual subscriptions within 30 days of purchase. Monthly plans are not refunded."},
    {"id": "sso#0", "title": "Single sign-on (SSO)",
     "text": "Single sign-on (SSO) with SAML 2.0 is available only on the Enterprise plan."},
]


def test_verbatim_claim_is_supported_and_points_at_exact_chunk():
    r = F.check("Lumen refunds annual subscriptions within 30 days of purchase [1].", CHUNKS)
    c = r.claims[0]
    assert c.supported and c.chunk_id == "refund#0" and c.passage == 1
    assert c.citation_correct and r.faithfulness == 1.0


def test_planted_number_change_is_flagged():
    r = F.check("Lumen refunds annual subscriptions within 14 days of purchase [1].", CHUNKS)
    c = r.claims[0]
    assert not c.supported
    assert "number mismatch" in c.reason and "14" in c.reason and "30" in c.reason


def test_planted_polarity_flip_is_flagged():
    r = F.check("Monthly plans are refunded [1].", CHUNKS)
    assert not r.claims[0].supported
    assert "polarity" in r.claims[0].reason


def test_planted_unrelated_claim_with_fabricated_citation():
    r = F.check("SSO is included on every paid plan, including Pro [2].", CHUNKS)
    c = r.claims[0]
    assert not c.supported and c.cited_valid and not c.citation_correct
    assert "no retrieved chunk supports" in c.reason


def test_mixed_answer_counts():
    ans = ("Lumen refunds annual subscriptions within 30 days of purchase [1]. "
           "Refunds take 60 days to arrive [1]. SSO with SAML 2.0 is available only on the Enterprise plan [2].")
    r = F.check(ans, CHUNKS)
    assert [c.supported for c in r.claims] == [True, False, True]
    assert (r.n_claims, r.n_supported, r.n_unsupported) == (3, 2, 1)
    assert r.faithfulness == 2 / 3


def test_citation_coverage_requires_valid_passage_numbers():
    r = F.check("Lumen refunds annual subscriptions within 30 days of purchase [7]. "
                "SSO with SAML 2.0 is available only on the Enterprise plan.", CHUNKS)
    assert [c.cited_valid for c in r.claims] == [False, False]
    assert r.citation_coverage == 0.0
    assert r.claims[0].supported  # support is judged independently of the citation


def test_refused_or_empty_answers_have_no_claims():
    assert F.check("anything", CHUNKS, refused=True).faithfulness is None
    assert F.check("", CHUNKS).n_claims == 0


def test_no_chunks_means_unsupported():
    r = F.check("Pro costs $59 per month [1].", [])
    assert not r.claims[0].supported and r.claims[0].reason == "no chunks were provided to the model"


def test_adjacent_sentence_window_supports_spanning_claim():
    chunks = [{"id": "a", "text": "Alerts check a metric every 5 minutes. They notify by email or webhook."}]
    assert F.check("Alerts check every 5 minutes and notify by webhook [1].", chunks).claims[0].supported


def test_checker_is_deterministic():
    ans = "SSO is included on every paid plan [2]. Lumen refunds annual subscriptions within 30 days [1]."
    assert F.check(ans, CHUNKS).to_dict() == F.check(ans, CHUNKS).to_dict()
