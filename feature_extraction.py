"""
feature_extraction.py
----------------------
Shared feature-engineering logic used by BOTH:
  1) model/train_model.py   (training time)
  2) app.py                 (inference time, on real uploaded .eml files)

Keeping this in one shared module guarantees the exact same features
are computed at train time and at prediction time (a very common bug
in ML projects is "feature skew" between training and serving).
"""

import re
import ipaddress
from urllib.parse import urlparse

# ---------------------------------------------------------------------
# Keyword lists used for simple, explainable "textual" signals.
# These are intentionally readable / editable — feel free to extend them.
# ---------------------------------------------------------------------
URGENCY_WORDS = [
    "urgent", "immediately", "action required", "verify your account",
    "suspended", "suspend", "locked", "limited time", "act now",
    "final notice", "expire", "expires", "expiring", "24 hours",
    "unauthorized", "unusual activity", "click here", "confirm your",
    "restricted", "security alert", "failure to", "asap", "warning",
]

CREDENTIAL_WORDS = [
    "password", "ssn", "social security", "credit card", "credentials",
    "login", "log in", "sign in", "update your billing", "bank account",
    "pin number", "otp", "one time password", "cvv",
]

GENERIC_GREETINGS = [
    "dear customer", "dear user", "dear valued customer", "dear member",
    "dear account holder", "dear sir/madam", "valued customer",
]

URL_SHORTENERS = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "rebrand.ly", "cutt.ly", "shorte.st",
]

FREE_MAIL_DOMAINS = [
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "aol.com",
    "mail.com", "protonmail.com", "icloud.com",
]

URL_REGEX = re.compile(r'https?://[^\s<>"\')\]]+', re.IGNORECASE)
IP_IN_HOST_REGEX = re.compile(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$')


def _count_occurrences(text_lower, phrase_list):
    return sum(1 for phrase in phrase_list if phrase in text_lower)


def extract_urls(text):
    """Return a de-duplicated list of URLs found in the email body."""
    if not text:
        return []
    found = URL_REGEX.findall(text)
    seen, ordered = set(), []
    for u in found:
        u_clean = u.rstrip('.,;:!?')
        if u_clean not in seen:
            seen.add(u_clean)
            ordered.append(u_clean)
    return ordered


def analyze_urls(urls):
    """
    Per-URL breakdown used both for ML features and for the
    human-readable report shown on the dashboard.
    """
    details = []
    for u in urls:
        try:
            parsed = urlparse(u)
            host = parsed.hostname or ""
        except Exception:
            host = ""
        is_https = u.lower().startswith("https://")
        is_ip_host = bool(IP_IN_HOST_REGEX.match(host)) if host else False
        is_shortener = any(short in host for short in URL_SHORTENERS)
        has_at_symbol = "@" in u  # classic "http://real-site.com@evil.com" trick
        many_subdomains = host.count(".") >= 3 if host else False
        details.append({
            "url": u,
            "host": host,
            "https": is_https,
            "ip_as_host": is_ip_host,
            "shortener": is_shortener,
            "at_symbol_trick": has_at_symbol,
            "many_subdomains": many_subdomains,
            "suspicious": is_ip_host or is_shortener or has_at_symbol,
        })
    return details


def parse_auth_results(auth_header):
    """
    Parse an 'Authentication-Results' header (RFC 8601 style) into
    spf / dkim / dmarc verdicts. Real mail servers write headers like:

      Authentication-Results: mx.google.com;
        spf=pass smtp.mailfrom=example.com;
        dkim=pass header.i=@example.com;
        dmarc=pass header.from=example.com

    If the header is missing (common in exported .eml test files),
    we return "none" for each — which itself is treated as a risk
    signal (legitimate senders almost always publish + pass all three).
    """
    result = {"spf": "none", "dkim": "none", "dmarc": "none"}
    if not auth_header:
        return result
    text = auth_header.lower()
    for key in result:
        m = re.search(rf'{key}=(\w+)', text)
        if m:
            result[key] = m.group(1)
    return result


def extract_sender_domain(from_header):
    """Pull the domain out of a From: header like 'Name <user@domain.com>'."""
    if not from_header:
        return ""
    m = re.search(r'@([\w.-]+)', from_header)
    return m.group(1).lower() if m else ""


def extract_display_name(from_header):
    if not from_header:
        return ""
    m = re.match(r'^\s*"?([^"<]*)"?\s*<', from_header)
    return m.group(1).strip() if m else ""


def extract_first_hop_ip(received_headers):
    """
    Walk 'Received:' headers (there can be many, one per relay hop) and
    return the first public-looking IPv4 address found — this is
    typically the closest thing to the "originating" server visible
    without deeper forensics.
    """
    for header in received_headers or []:
        ips = re.findall(r'\[?(\d{1,3}(?:\.\d{1,3}){3})\]?', header)
        for ip in ips:
            try:
                addr = ipaddress.ip_address(ip)
                if not (addr.is_private or addr.is_loopback or addr.is_reserved):
                    return ip
            except ValueError:
                continue
    return ""


def extract_mentioned_username(body_text):
    """
    Very lightweight heuristic: phishing emails often address the
    victim as 'username' pulled from their email, e.g. 'Dear john.doe,'.
    We just surface anything that looks like a name/username right
    after a greeting word, for display purposes only (not a strong
    ML feature).
    """
    if not body_text:
        return ""
    m = re.search(r'(?:dear|hello|hi)\s+([A-Za-z0-9._-]{2,30})[,!\s]', body_text, re.IGNORECASE)
    if m and m.group(1).lower() not in ("customer", "user", "member", "sir", "madam", "team"):
        return m.group(1)
    return ""


def build_feature_row(subject, body, from_header, auth_header, urls_detail):
    """
    Build the exact numeric feature vector the ML model expects.
    IMPORTANT: order and set of keys must match between training and
    inference — this dict's keys ARE the training column names.
    """
    subject = subject or ""
    body = body or ""
    full_text = f"{subject}\n{body}".lower()

    num_urls = len(urls_detail)
    num_https = sum(1 for u in urls_detail if u["https"])
    num_http = num_urls - num_https
    num_suspicious_urls = sum(1 for u in urls_detail if u["suspicious"])

    sender_domain = extract_sender_domain(from_header)
    auth = parse_auth_results(auth_header)

    features = {
        "urgency_word_count": _count_occurrences(full_text, URGENCY_WORDS),
        "credential_word_count": _count_occurrences(full_text, CREDENTIAL_WORDS),
        "generic_greeting": int(_count_occurrences(full_text, GENERIC_GREETINGS) > 0),
        "num_urls": num_urls,
        "num_https_urls": num_https,
        "num_http_urls": num_http,
        "num_suspicious_urls": num_suspicious_urls,
        "has_ip_url": int(any(u["ip_as_host"] for u in urls_detail)),
        "has_shortener": int(any(u["shortener"] for u in urls_detail)),
        "has_at_symbol_trick": int(any(u["at_symbol_trick"] for u in urls_detail)),
        "exclamation_count": full_text.count("!"),
        "spf_fail_or_none": int(auth["spf"] not in ("pass",)),
        "dkim_fail_or_none": int(auth["dkim"] not in ("pass",)),
        "dmarc_fail_or_none": int(auth["dmarc"] not in ("pass",)),
        "sender_is_free_mail": int(any(sender_domain.endswith(d) for d in FREE_MAIL_DOMAINS)) if sender_domain else 0,
        "subject_length": len(subject),
        "body_length": len(body),
    }
    return features


FEATURE_COLUMNS = [
    "urgency_word_count", "credential_word_count", "generic_greeting",
    "num_urls", "num_https_urls", "num_http_urls", "num_suspicious_urls",
    "has_ip_url", "has_shortener", "has_at_symbol_trick", "exclamation_count",
    "spf_fail_or_none", "dkim_fail_or_none", "dmarc_fail_or_none",
    "sender_is_free_mail", "subject_length", "body_length",
]
