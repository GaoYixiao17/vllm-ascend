# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bounded JSON envelopes for the CPU KVIO P/D mock transport."""

import json
from typing import Any

VERSION = 1
DEFAULT_MAX_HEADER_BYTES = 16 * 1024
DEFAULT_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024
CORRELATION_FIELDS = ("version", "session", "request_id", "generation", "layer", "component", "seq")
OPTIONAL_CORRELATION_FIELDS = ("tp_rank", "tp_size")
_IDENTIFIER_LIMIT = 1024
_ERROR_LIMIT = 1024


class ProtocolError(ValueError):
    """The wire envelope is malformed or exceeds the configured bounds."""


def validate_header(header: dict[str, Any]) -> None:
    """Validate identity only; request lifecycle and ordering belong to workers."""
    if not isinstance(header, dict):
        raise ProtocolError("KVIO header must be a JSON object")
    if type(header.get("version")) is not int or header["version"] != VERSION:
        raise ProtocolError(f"KVIO protocol version must be {VERSION}")
    for field in ("session", "request_id", "generation", "layer", "component"):
        value = header.get(field)
        if not isinstance(value, str) or len(value) > _IDENTIFIER_LIMIT:
            raise ProtocolError(f"KVIO {field} must be a bounded string")
        if not value and field in ("session", "request_id", "generation"):
            raise ProtocolError(f"KVIO {field} must not be empty")
    if type(header.get("seq")) is not int or header["seq"] < 0:
        raise ProtocolError("KVIO seq must be a nonnegative integer")
    if any(field in header for field in OPTIONAL_CORRELATION_FIELDS):
        size, rank = header.get("tp_size"), header.get("tp_rank")
        if type(size) is not int or type(rank) is not int or size not in (1, 2, 4, 8) or not 0 <= rank < size:
            raise ProtocolError("KVIO optional TP identity requires a valid matching rank and size")


def encode_header(header: dict[str, Any], max_bytes: int = DEFAULT_MAX_HEADER_BYTES) -> bytes:
    if max_bytes <= 0:
        raise ValueError("KVIO maximum header size must be positive")
    try:
        encoded = json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise ProtocolError("KVIO header must contain finite JSON values") from exc
    if len(encoded) > max_bytes:
        raise ProtocolError("KVIO header exceeds the configured byte limit")
    return encoded


def decode_header(encoded: bytes, max_bytes: int = DEFAULT_MAX_HEADER_BYTES) -> dict[str, Any]:
    if len(encoded) > max_bytes:
        raise ProtocolError("KVIO header exceeds the configured byte limit")
    try:
        header = json.loads(encoded, parse_constant=_reject_nonfinite)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ProtocolError("KVIO header is not valid JSON") from exc
    if not isinstance(header, dict):
        raise ProtocolError("KVIO header must be a JSON object")
    return header


def _reject_nonfinite(value: str) -> None:
    raise ProtocolError(f"KVIO header contains a nonfinite JSON value: {value}")


def make_reply(
    header: dict[str, Any], *, error: str | None = None, result: dict[str, Any] | None = None
) -> dict[str, Any]:
    reply = {field: header[field] for field in (*CORRELATION_FIELDS, *OPTIONAL_CORRELATION_FIELDS) if field in header}
    if result is not None:
        if not isinstance(result, dict):
            raise ProtocolError("KVIO handler must return a dict or None")
        if any(field in result for field in (*CORRELATION_FIELDS, *OPTIONAL_CORRELATION_FIELDS, "status", "error")):
            raise ProtocolError("KVIO handler result cannot replace reply identity or status")
        reply.update(result)
    reply["status"] = "ACK" if error is None else "ERROR"
    if error is not None:
        reply["error"] = error[:_ERROR_LIMIT]
    return reply


def validate_reply(request: dict[str, Any], reply: dict[str, Any]) -> None:
    validate_header(reply)
    if any(reply.get(field) != request[field] for field in CORRELATION_FIELDS):
        raise ProtocolError("KVIO reply does not match the submitted chunk identity")
    if any(reply.get(field) != request.get(field) for field in OPTIONAL_CORRELATION_FIELDS):
        raise ProtocolError("KVIO reply does not match the submitted TP rank identity")
    if reply.get("status") not in ("ACK", "ERROR"):
        raise ProtocolError("KVIO reply is missing ACK/ERROR status")
