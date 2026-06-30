"""PII (Personally Identifiable Information) redaction for query result rows.

Applied to:
  - `run_sql` rows before they reach the LLM and the API response.
  - `get_schema` sample_rows before they reach the LLM.

Strategy: combine column-name heuristics (token-based, strong signal) with
value-level regex (fallback for free-text columns). Disabled when
`ENABLE_PII_REDACTION=false`.

Covered patterns:
  Local (TR)      : TCKN, IBAN, TR mobile phone, TR plate
                    Column-only: VKN, MERSIS, SGK sicil, passport
  International   : Email, generic IBAN, credit card, SSN (US), intl phone
  Technical/secret: IPv4, IPv6, MAC, JWT, AWS access key, GitHub PAT,
                    Bearer token
"""
from __future__ import annotations

import re
from typing import Any

# ---------- Value-level regex (high precision) ----------

# Secrets first — most distinctive prefixes, lowest false-positive risk.
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b")
AWS_KEY_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
GITHUB_PAT_RE = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")
BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9_\-\.=/+]+\b")

EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b")

# Generic IBAN: compact (no separators) OR spaced (groups of 4).
IBAN_RE = re.compile(
    r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"
    r"|\b[A-Z]{2}\d{2}(?:\s[A-Z0-9]{4}){2,7}(?:\s[A-Z0-9]{1,4})?\b",
    re.IGNORECASE,
)
CC_RE = re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

MAC_RE = re.compile(r"\b[0-9a-fA-F]{2}(?:[:\-][0-9a-fA-F]{2}){5}\b")
# IPv6: covers full + most compressed forms (intentionally loose; runs after MAC).
IPV6_RE = re.compile(
    r"\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b"
    r"|(?:[0-9a-fA-F]{1,4}:){1,7}:[0-9a-fA-F]{0,4}"
    r"|::(?:[0-9a-fA-F]{1,4}:){0,6}[0-9a-fA-F]{1,4}"
)
IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d{1,2})\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d{1,2})\b"
)

# TR plate: city (01-81) + 1-3 letters + 2-4 digits, optional spaces/dashes.
TR_PLATE_RE = re.compile(
    r"\b(?:0[1-9]|[1-7]\d|8[01])[\s\-]?[A-Z]{1,3}[\s\-]?\d{2,4}\b"
)

TCKN_RE = re.compile(r"\b[1-9]\d{10}\b")

PHONE_TR_RE = re.compile(
    r"(?:\+?90[\s\-]?)?0?\s?\(?5\d{2}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"
)
# Generic intl phone: `+CC...` with separators; broad on purpose, runs last.
PHONE_INTL_RE = re.compile(r"\+\d[\d\s\-\(\)\.]{7,20}\d")


# ---------- Column-name heuristics (token-based) ----------

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# Single tokens — exact match after splitting column name on non-alphanumerics.
_SENSITIVE_TOKENS: frozenset[str] = frozenset({
    # Contact
    "email", "mail",
    "phone", "telephone", "tel", "gsm", "mobile", "cep",
    "address", "adres",
    # National IDs
    "tckn", "ssn", "vkn", "mersis", "sgk", "sicil",
    "passport", "pasaport",
    # Financial
    "iban", "cc", "card",
    # Localization
    "plate", "plaka",
    # Network
    "ip", "ipv4", "ipv6", "mac",
    # Secrets
    "password", "passwd", "pwd", "secret", "token", "bearer", "jwt",
})

# Multi-word substrings — matched anywhere in lowercased column name.
_SENSITIVE_SUBSTRINGS: tuple[str, ...] = (
    "credit_card", "card_number", "card_no",
    "api_key", "tax_id", "tax_no", "tax_number",
    "license_plate", "ip_address", "mac_address",
    "tc_no", "tc_kimlik", "national_id",
    "vergi_no", "sicil_no", "mersis_no",
)


def _is_sensitive_col(name: str | None) -> bool:
    if not name:
        return False
    n = name.strip().lower()
    tokens = set(_TOKEN_PATTERN.findall(n))
    if tokens & _SENSITIVE_TOKENS:
        return True
    return any(hint in n for hint in _SENSITIVE_SUBSTRINGS)


# ---------- Public API ----------

def _mask_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    s = value
    # Order matters: most specific prefixes / longest matches first.
    s = JWT_RE.sub("[JWT]", s)
    s = AWS_KEY_RE.sub("[AWS_KEY]", s)
    s = GITHUB_PAT_RE.sub("[GITHUB_PAT]", s)
    s = BEARER_RE.sub("Bearer [TOKEN]", s)
    s = EMAIL_RE.sub("[EMAIL]", s)
    s = IBAN_RE.sub("[IBAN]", s)
    s = CC_RE.sub("[CARD]", s)
    s = SSN_RE.sub("[SSN]", s)
    s = MAC_RE.sub("[MAC]", s)
    s = IPV6_RE.sub("[IPV6]", s)
    s = IPV4_RE.sub("[IPV4]", s)
    s = TR_PLATE_RE.sub("[PLATE]", s)
    s = TCKN_RE.sub("[ID]", s)
    # Intl phone first (anchored on `+`) so it wins over the looser TR match.
    s = PHONE_INTL_RE.sub("[PHONE]", s)
    s = PHONE_TR_RE.sub("[PHONE]", s)
    return s


def redact_rows(columns: list[str], rows: list[list[Any]]) -> list[list[Any]]:
    """Redact a SELECT result set in-place style (returns new list)."""
    sensitive_idx = {i for i, c in enumerate(columns) if _is_sensitive_col(c)}
    out: list[list[Any]] = []
    for row in rows:
        new_row: list[Any] = []
        for i, v in enumerate(row):
            if i in sensitive_idx and v is not None:
                new_row.append("[REDACTED]")
            else:
                new_row.append(_mask_value(v))
        out.append(new_row)
    return out


def redact_dict_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Redact dict-shaped rows (used for schema sample_rows)."""
    out: list[dict[str, Any]] = []
    for row in rows:
        new_row: dict[str, Any] = {}
        for k, v in row.items():
            if _is_sensitive_col(k) and v is not None:
                new_row[k] = "[REDACTED]"
            else:
                new_row[k] = _mask_value(v)
        out.append(new_row)
    return out
