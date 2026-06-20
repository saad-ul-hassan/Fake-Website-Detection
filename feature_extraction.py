"""Feature extraction utilities for fake website detection.

The model uses lightweight URL-based security signals so the project remains
easy to explain in a BS AI / Information Security viva.
"""

from __future__ import annotations

import math
import re
import socket
from datetime import datetime, timezone
from typing import Dict
from urllib.parse import urlparse


SUSPICIOUS_KEYWORDS = (
    "login",
    "verify",
    "update",
    "secure",
    "banking",
    "account",
    "password",
)

FEATURE_COLUMNS = [
    "url_length",
    "num_dots",
    "num_hyphens",
    "has_ip_address",
    "uses_https",
    "num_subdomains",
    "has_suspicious_keyword",
    "num_special_chars",
    "domain_age_days",
    "url_entropy",
]


def normalize_url(url: str) -> str:
    """Add a scheme when a user enters a bare domain."""
    cleaned = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        cleaned = "http://" + cleaned
    return cleaned


def get_domain(url: str) -> str:
    """Return the host part of the URL without port or leading www."""
    parsed = urlparse(normalize_url(url))
    domain = parsed.netloc.lower().split("@")[-1].split(":")[0]
    if domain.startswith("www."):
        domain = domain[4:]
    return domain


def has_ip_address(domain: str) -> int:
    """Detect IPv4, IPv6, and resolvable IP-literal domains."""
    if not domain:
        return 0

    ipv4_pattern = r"^(\d{1,3}\.){3}\d{1,3}$"
    if re.match(ipv4_pattern, domain):
        parts = domain.split(".")
        return int(all(0 <= int(part) <= 255 for part in parts))

    try:
        socket.inet_pton(socket.AF_INET6, domain)
        return 1
    except OSError:
        return 0


def count_subdomains(domain: str) -> int:
    """Estimate subdomain count using simple domain tokenization."""
    if not domain or has_ip_address(domain):
        return 0
    parts = [part for part in domain.split(".") if part]
    return max(len(parts) - 2, 0)


def calculate_entropy(text: str) -> float:
    """Calculate Shannon entropy to capture random-looking URLs."""
    if not text:
        return 0.0

    probabilities = [text.count(character) / len(text) for character in set(text)]
    entropy = -sum(probability * math.log2(probability) for probability in probabilities)
    return round(entropy, 4)


def get_domain_age_days(domain: str) -> int:
    """Return domain age in days when python-whois is available.

    WHOIS lookups can fail because of network restrictions, registrar privacy,
    rate limits, or missing package support. In those cases the feature uses -1
    to mean "unknown" so the model still receives a consistent numeric value.
    """
    try:
        import whois  # type: ignore

        record = whois.whois(domain)
        creation_date = record.creation_date
        if isinstance(creation_date, list):
            creation_date = creation_date[0]
        if creation_date is None:
            return -1
        if creation_date.tzinfo is None:
            creation_date = creation_date.replace(tzinfo=timezone.utc)
        return max((datetime.now(timezone.utc) - creation_date).days, 0)
    except Exception:
        return -1


def extract_features(url: str, include_domain_age: bool = True) -> Dict[str, float]:
    """Extract URL security features as a dictionary."""
    normalized = normalize_url(url)
    parsed = urlparse(normalized)
    domain = get_domain(normalized)
    lower_url = normalized.lower()

    special_chars = re.findall(r"[@_!#$%^&*()<>?/\\|}{~:]", normalized)
    domain_age = get_domain_age_days(domain) if include_domain_age else -1

    return {
        "url_length": len(normalized),
        "num_dots": normalized.count("."),
        "num_hyphens": normalized.count("-"),
        "has_ip_address": has_ip_address(domain),
        "uses_https": int(parsed.scheme.lower() == "https"),
        "num_subdomains": count_subdomains(domain),
        "has_suspicious_keyword": int(
            any(keyword in lower_url for keyword in SUSPICIOUS_KEYWORDS)
        ),
        "num_special_chars": len(special_chars),
        "domain_age_days": domain_age,
        "url_entropy": calculate_entropy(normalized),
    }


def explain_features(features: Dict[str, float]) -> Dict[str, str]:
    """Create human-readable explanations for the Streamlit app."""
    explanations = {}
    explanations["URL Length"] = (
        "Long URLs can hide misleading paths or parameters."
        if features["url_length"] > 75
        else "URL length is within a normal range."
    )
    explanations["IP Address"] = (
        "The domain is an IP address, which is often suspicious for login pages."
        if features["has_ip_address"]
        else "The URL uses a named domain instead of a raw IP address."
    )
    explanations["HTTPS"] = (
        "HTTPS is enabled, but HTTPS alone does not prove a site is safe."
        if features["uses_https"]
        else "HTTPS is missing, which increases risk for sensitive activity."
    )
    explanations["Suspicious Keywords"] = (
        "Security-sensitive words were found in the URL."
        if features["has_suspicious_keyword"]
        else "No common phishing keywords were found."
    )
    explanations["Subdomains"] = (
        "Multiple subdomains can be used to imitate a trusted organization."
        if features["num_subdomains"] >= 2
        else "Subdomain count is not unusually high."
    )
    explanations["Entropy"] = (
        "The URL looks random or encoded, which may indicate obfuscation."
        if features["url_entropy"] > 4.4
        else "The URL does not look highly random."
    )
    explanations["Domain Age"] = (
        "Domain age could not be checked in the current environment."
        if features["domain_age_days"] == -1
        else f"The domain appears to be about {int(features['domain_age_days'])} days old."
    )
    return explanations
