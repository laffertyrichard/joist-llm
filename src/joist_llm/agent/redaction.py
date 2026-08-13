from __future__ import annotations

import re

_REDACTED = "[REDACTED]"
_SECRET_ASSIGNMENT = re.compile(
    r"(?im)^(\s*(?:export\s+)?[\"']?[A-Z0-9_.-]*(?:api[_-]?key|secret|password|passwd|token|credential|authorization)[A-Z0-9_.-]*[\"']?\s*(?:=|:)\s*)([^\r\n#]+)"
)
_BEARER = re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{8,}")
_COMMON_TOKEN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}|AKIA[A-Z0-9]{16})\b"
)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN(?: [A-Z0-9]+)? PRIVATE KEY-----.*?-----END(?: [A-Z0-9]+)? PRIVATE KEY-----",
    re.DOTALL,
)


def redact_sensitive_text(value: str) -> str:
    """Remove common credential material before provider egress or persistence."""
    value = _PRIVATE_KEY.sub(_REDACTED, value)
    value = _SECRET_ASSIGNMENT.sub(lambda match: match.group(1) + _REDACTED, value)
    value = _BEARER.sub(lambda match: match.group(1) + _REDACTED, value)
    return _COMMON_TOKEN.sub(_REDACTED, value)
