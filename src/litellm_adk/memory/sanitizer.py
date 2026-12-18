"""Memory data hygiene and security sanitization engine."""

import re
from typing import Any, Dict, List, Optional, Tuple


class MemorySanitizer:
    """Detects and redacts high-entropy secrets, credentials, and sensitive PII
    prior to memory persistence to prevent token leakage and persistent poisoning.
    """

    # Secret patterns
    PATTERNS: List[Tuple[str, re.Pattern]] = [
        # Private keys
        (
            "PRIVATE_KEY",
            re.compile(
                r"-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+)?PRIVATE KEY-----[\s\S]*?-----END\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+)?PRIVATE KEY-----",
                re.MULTILINE,
            ),
        ),
        # JWT tokens
        ("JWT_TOKEN", re.compile(r"\beyJ[A-Za-z0-9-_]{10,}\.eyJ[A-Za-z0-9-_]{10,}\.[A-Za-z0-9-_]{10,}\b")),
        # Common API keys (specific prefixes first)
        ("ANTHROPIC_API_KEY", re.compile(r"\bsk-ant-[a-zA-Z0-9_-]{20,}\b")),
        ("OPENAI_API_KEY", re.compile(r"\bsk-[a-zA-Z0-9_-]{20,}\b")),
        ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
        ("GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{36,}\b")),
        ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9a-zA-Z]{10,48}\b")),
        # Generic credential assignments
        (
            "GENERIC_CREDENTIAL",
            re.compile(
                r"(?i)\b(api_key|apikey|secret|password|passwd|auth_token|access_token|private_key)\s*[:=]\s*['\"]?([A-Za-z0-9_\-.~!@#$%^&*+=]{8,})['\"]?"
            ),
        ),
        # Social Security Numbers (US)
        ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
        # Credit Card Numbers
        ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b")),
        # Email Addresses
        ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")),
    ]

    @classmethod
    def sanitize_text(cls, text: str) -> Tuple[str, List[str]]:
        """Scans and redacts detected secrets and PII from a text snippet.

        Returns:
            Tuple of (sanitized_text, list_of_redaction_labels)
        """
        if not text or not isinstance(text, str):
            return text, []

        sanitized = text
        redactions: List[str] = []

        for label, pattern in cls.PATTERNS:
            if label == "GENERIC_CREDENTIAL":
                def _cred_replace(m: re.Match) -> str:
                    redactions.append(label)
                    key = m.group(1)
                    return f"{key}=[REDACTED_CREDENTIAL]"

                sanitized = pattern.sub(_cred_replace, sanitized)
            else:
                matches = pattern.findall(sanitized)
                if matches:
                    redactions.append(label)
                    sanitized = pattern.sub(f"[REDACTED_{label}]", sanitized)

        return sanitized, redactions

    @classmethod
    def sanitize_entry(
        cls,
        content: Any,
        metadata: Optional[Dict[str, Any]] = None,
        source: str = "user_explicit",
    ) -> Tuple[Any, Dict[str, Any]]:
        """Sanitizes content and updates metadata with security provenance."""
        meta = dict(metadata or {})
        meta.setdefault("source", source)

        if isinstance(content, str):
            sanitized_content, redactions = cls.sanitize_text(content)
            if redactions:
                meta["is_sanitized"] = True
                meta["redactions"] = list(set(meta.get("redactions", []) + redactions))
            return sanitized_content, meta
        elif isinstance(content, dict):
            clean_dict = {}
            all_redactions = []
            for k, v in content.items():
                if isinstance(v, str):
                    clean_v, reds = cls.sanitize_text(v)
                    clean_dict[k] = clean_v
                    all_redactions.extend(reds)
                else:
                    clean_dict[k] = v
            if all_redactions:
                meta["is_sanitized"] = True
                meta["redactions"] = list(set(meta.get("redactions", []) + all_redactions))
            return clean_dict, meta

        return content, meta
