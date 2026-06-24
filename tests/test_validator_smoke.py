"""Smoke tests for the validator."""
from src.validator import validate_and_normalize, InvalidSQL


def main() -> None:
    ok_cases = [
        "SELECT name FROM customers",
        'select count(*) from orders where status = "delivered"',
        "SELECT p.name, SUM(oi.quantity*oi.unit_price) AS revenue "
        "FROM products p JOIN order_items oi ON oi.product_id=p.product_id "
        "GROUP BY p.name ORDER BY revenue DESC",
    ]
    bad_cases = [
        "DROP TABLE customers",
        "SELECT 1; DELETE FROM orders",
        "UPDATE products SET unit_price = 0",
        "INSERT INTO products(name) VALUES ('x')",
        "PRAGMA table_info(customers)",
        "ATTACH DATABASE 'evil.db' AS evil",
        "",
    ]

    print("== Should pass ==")
    for s in ok_cases:
        out = validate_and_normalize(s, max_limit=1000)
        print(" OK ->", out)

    print("\n== Should reject ==")
    for s in bad_cases:
        try:
            validate_and_normalize(s, max_limit=1000)
            print(" !! UNEXPECTEDLY PASSED:", s)
        except InvalidSQL as e:
            print(f" REJECT [{s!r}] -> {e}")


if __name__ == "__main__":
    main()
