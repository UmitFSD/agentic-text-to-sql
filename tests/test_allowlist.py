"""Tests for the row-level security table allowlist."""
from src.validator import InvalidSQL, validate_and_normalize


ALLOW = frozenset({"customers", "orders"})


def test_allowed_simple_select_passes() -> None:
    out = validate_and_normalize(
        "SELECT name FROM customers", max_limit=100, allowlist=ALLOW
    )
    assert "customers" in out.lower()


def test_disallowed_table_rejected() -> None:
    try:
        validate_and_normalize(
            "SELECT * FROM products", max_limit=100, allowlist=ALLOW
        )
    except InvalidSQL as e:
        assert "products" in str(e).lower()
    else:
        raise AssertionError("Expected InvalidSQL for disallowed table.")


def test_join_with_disallowed_table_rejected() -> None:
    sql = (
        "SELECT c.name, oi.quantity FROM customers c "
        "JOIN order_items oi ON oi.customer_id = c.customer_id"
    )
    try:
        validate_and_normalize(sql, max_limit=100, allowlist=ALLOW)
    except InvalidSQL as e:
        assert "order_items" in str(e).lower()
    else:
        raise AssertionError("Expected InvalidSQL for disallowed table in JOIN.")


def test_subquery_with_disallowed_table_rejected() -> None:
    sql = (
        "SELECT name FROM customers "
        "WHERE customer_id IN (SELECT customer_id FROM payments)"
    )
    try:
        validate_and_normalize(sql, max_limit=100, allowlist=ALLOW)
    except InvalidSQL as e:
        assert "payments" in str(e).lower()
    else:
        raise AssertionError("Expected InvalidSQL for disallowed table in subquery.")


def test_cte_alias_is_not_treated_as_table() -> None:
    """`WITH x AS (...) SELECT * FROM x` must not reject `x` as a forbidden table."""
    sql = (
        "WITH top_customers AS (SELECT customer_id FROM customers LIMIT 5) "
        "SELECT * FROM top_customers"
    )
    out = validate_and_normalize(sql, max_limit=100, allowlist=ALLOW)
    assert "top_customers" in out.lower()


def test_cte_body_with_disallowed_table_rejected() -> None:
    sql = (
        "WITH bad AS (SELECT product_id FROM products) "
        "SELECT * FROM bad"
    )
    try:
        validate_and_normalize(sql, max_limit=100, allowlist=ALLOW)
    except InvalidSQL as e:
        assert "products" in str(e).lower()
    else:
        raise AssertionError("Expected InvalidSQL for disallowed table inside CTE body.")


def test_case_insensitive_matching() -> None:
    out = validate_and_normalize(
        "SELECT * FROM CUSTOMERS", max_limit=100, allowlist=ALLOW
    )
    assert "customers" in out.lower()


def test_none_allowlist_is_unrestricted() -> None:
    out = validate_and_normalize(
        "SELECT * FROM anything_goes", max_limit=100, allowlist=None
    )
    assert "anything_goes" in out.lower()


def test_empty_allowlist_is_unrestricted() -> None:
    """Empty frozenset behaves like None — common when env var is unset."""
    out = validate_and_normalize(
        "SELECT * FROM anything_goes", max_limit=100, allowlist=frozenset()
    )
    assert "anything_goes" in out.lower()


def test_allowlist_still_rejects_ddl() -> None:
    """Allowlist must not weaken existing forbidden-statement checks."""
    try:
        validate_and_normalize(
            "DROP TABLE customers", max_limit=100, allowlist=ALLOW
        )
    except InvalidSQL:
        pass
    else:
        raise AssertionError("Expected InvalidSQL for DROP even when table is allowed.")


def main() -> None:
    failed = 0
    tests = [
        (name, fn)
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    for name, fn in tests:
        try:
            fn()
        except AssertionError as e:
            print(f" FAIL {name}: {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            print(f" ERROR {name}: {type(e).__name__}: {e}")
            failed += 1
        else:
            print(f" PASS {name}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
