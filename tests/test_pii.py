"""Smoke tests for PII redaction.

Run:
    python -m tests.test_pii
"""
from src.pii import _is_sensitive_col, _mask_value, redact_dict_rows, redact_rows


def test_email_masked():
    assert _mask_value("contact: jane.doe@example.com please") == "contact: [EMAIL] please"


def test_phone_masked_tr():
    assert _mask_value("Ara: +90 532 123 45 67") == "Ara: [PHONE]"
    assert _mask_value("0532 111 22 33") == "[PHONE]"


def test_phone_masked_intl():
    assert _mask_value("Call +1 (555) 123-4567 today") == "Call [PHONE] today"
    assert _mask_value("UK office: +44 20 7946 0958") == "UK office: [PHONE]"


def test_tckn_masked():
    assert _mask_value("TCKN 12345678901 sahibi") == "TCKN [ID] sahibi"


def test_credit_card_masked():
    assert _mask_value("4111 1111 1111 1111") == "[CARD]"
    assert _mask_value("4111-1111-1111-1111") == "[CARD]"


def test_iban_masked():
    assert _mask_value("TR33 0006 1005 1978 6457 8413 26") == "[IBAN]"


def test_iban_masked_de():
    assert _mask_value("acct DE89370400440532013000 ok") == "acct [IBAN] ok"


def test_ssn_masked():
    assert _mask_value("emp ssn 123-45-6789 verified") == "emp ssn [SSN] verified"


def test_tr_plate_masked():
    assert _mask_value("plaka 34 ABC 1234 geldi") == "plaka [PLATE] geldi"
    assert _mask_value("06 BG 123") == "[PLATE]"


def test_ipv4_masked():
    assert _mask_value("client 192.168.1.42 connected") == "client [IPV4] connected"


def test_ipv6_masked():
    out = _mask_value("src 2001:db8::1 hit")
    assert "[IPV6]" in out and "2001:db8" not in out


def test_mac_masked():
    assert _mask_value("nic AA:BB:CC:DD:EE:FF up") == "nic [MAC] up"
    assert _mask_value("00-1A-2B-3C-4D-5E") == "[MAC]"


def test_jwt_masked():
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    assert _mask_value(f"token: {jwt}") == "token: [JWT]"


def test_aws_key_masked():
    assert _mask_value("key=AKIAIOSFODNN7EXAMPLE end") == "key=[AWS_KEY] end"


def test_github_pat_masked():
    pat = "ghp_1234567890abcdef1234567890abcdef1234"
    assert _mask_value(f"export TOKEN={pat}") == "export TOKEN=[GITHUB_PAT]"


def test_bearer_masked():
    assert _mask_value("Authorization: Bearer abc.def.ghi") == "Authorization: Bearer [TOKEN]"


def test_sensitive_column_token_match():
    for name in (
        "email", "customer_email", "phone_number", "vkn", "mersis",
        "sicil", "plaka", "ip", "ipv4", "mac", "passport", "access_token",
    ):
        assert _is_sensitive_col(name), name


def test_sensitive_column_substring_match():
    for name in ("tax_id", "vergi_no", "customer_tc_no", "ip_address"):
        assert _is_sensitive_col(name), name


def test_non_sensitive_column_not_redacted():
    # 'ip' must not collide with 'shipping' or 'tip'.
    for name in ("shipping_status", "tip", "recipe", "product_id", "order_date"):
        assert not _is_sensitive_col(name), name


def test_non_string_passthrough():
    assert _mask_value(42) == 42
    assert _mask_value(None) is None
    assert _mask_value(3.14) == 3.14


def test_redact_rows_sensitive_column_wins():
    cols = ["id", "name", "email", "phone"]
    rows = [
        [1, "Acme Robotics", "info@acme.tr", "+90 532 000 00 00"],
        [2, "Globex", "x@y.com", None],
    ]
    out = redact_rows(cols, rows)
    assert out == [
        [1, "Acme Robotics", "[REDACTED]", "[REDACTED]"],
        [2, "Globex", "[REDACTED]", None],
    ]


def test_redact_rows_freetext_column_uses_regex():
    cols = ["id", "note"]
    rows = [[1, "müşteri jane@x.com aradı, 0532 111 22 33"]]
    out = redact_rows(cols, rows)
    assert out == [[1, "müşteri [EMAIL] aradı, [PHONE]"]]


def test_redact_dict_rows():
    rows = [{"id": 1, "email": "a@b.com", "city": "Istanbul"}]
    out = redact_dict_rows(rows)
    assert out == [{"id": 1, "email": "[REDACTED]", "city": "Istanbul"}]


def main() -> None:
    failures: list[str] = []
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in tests:
        try:
            t()
            print(f"  OK   {t.__name__}")
        except AssertionError as e:
            failures.append(f"{t.__name__}: {e}")
            print(f"  FAIL {t.__name__}: {e}")
    print()
    if failures:
        raise SystemExit(f"{len(failures)} PII test(s) failed")
    print(f"All {len(tests)} PII tests passed.")


if __name__ == "__main__":
    main()
