from api.controllers.mail.sender_match import sender_brand_tokens, sender_filter_clause


def test_brand_tokens_from_google_system_address():
    assert sender_brand_tokens("no-reply@accounts.google.com") == ["google"]


def test_brand_tokens_skip_generic_consumer_mail():
    assert sender_brand_tokens("user@gmail.com") == []


def test_domain_filter_matches_subaddresses():
    clause = sender_filter_clause("shop.com")
    assert clause is not None
    assert "@shop\\.com$" in clause["from_email"]["$regex"]