"""Learn agy's per-message byte cap from its explicit truncation notices.

``agy`` cuts the tail of a stdin message above a UTF-8 byte cap (about
191,583 bytes on ``agy`` 1.5.15..1.5.18) and says so: ``Your message was
truncated after `...` (`228,961 bytes` truncated)`` or ``<truncated 296125
bytes>``. The plugin's own byte guard (``persist.MAX_STDIN_BYTES``, 180,000)
stays the ceiling. This module only tightens it for the rest of the process
when agy reports a cut that proves its cap is lower, so a later agy release
that shrinks the cap is caught by the first cut instead of on every turn.

Only trusted transport metadata (a ``result`` error) may teach a cap. A
notice in model output is logged but never learned, so an echoed log line or a
prompt injection cannot lower the process-wide limit. Implausibly small caps
(below ``MIN_LEARNED_SINGLE_TURN_BYTES``) are ignored.

Ported selectively from soyelmismo/hermes-antigravity-subscription#89 without
its byte-budget shrink ladder: the persistent fork keeps its own 180,000-byte
guard and split-send chunking.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

#: Largest single stdin message observed to survive agy 1.5.15..1.5.18 unchanged.
MEASURED_SINGLE_TURN_BYTES = 191_583

#: Lower bound below which a learned cap is rejected as implausible.
MIN_LEARNED_SINGLE_TURN_BYTES = 65_536

#: Share of a learned cap a message may use, leaving room for framing.
#: 0.94 of the measured cap is about the plugin's own 180,000-byte guard.
BUDGET_FRACTION = 0.94

_TRUNCATION_PATTERNS = (
    re.compile(r"your message was truncated[^\n]*?`(\d[\d,]*)\s*bytes`\s*truncated", re.IGNORECASE),
    re.compile(r"<truncated\s+(\d[\d,]*)\s*bytes>", re.IGNORECASE),
)
_TRUNCATION_HINT = re.compile(r"your message was truncated|<truncated\s+\d[\d,]*\s*bytes>", re.IGNORECASE)

_learned_cap: Optional[int] = None
_learned_lock = threading.Lock()


@dataclass(frozen=True)
class TruncationNotice:
    """What an agy reply says was cut from the prompt."""

    dropped_bytes: int
    observed_cap: Optional[int] = None


def _positive_int(raw: str) -> Optional[int]:
    text = raw.strip().replace(",", "")
    if text.isdigit() and int(text) > 0:
        return int(text)
    return None


def parse_truncation_notice(text: object) -> Optional[TruncationNotice]:
    """agy's truncation notice in *text*, if it carries one."""
    if not text or not isinstance(text, str) or not _TRUNCATION_HINT.search(text):
        return None
    for pattern in _TRUNCATION_PATTERNS:
        match = pattern.search(text)
        if match:
            dropped = _positive_int(match.group(1))
            if dropped is not None:
                return TruncationNotice(dropped_bytes=dropped)
    return TruncationNotice(dropped_bytes=0)


def learned_single_turn_bytes() -> Optional[int]:
    """Cap observed from a trusted truncation notice, if one has been seen."""
    with _learned_lock:
        return _learned_cap


def learned_byte_limit(default: int) -> int:
    """*default*, or less when a learned cap proves agy accepts less."""
    learned = learned_single_turn_bytes()
    if learned is None:
        return default
    return min(default, int(learned * BUDGET_FRACTION))


def note_truncation(text: object, prompt_size: int, *, learn: bool) -> Optional[TruncationNotice]:
    """Log a truncation notice in *text*; with *learn*, tighten the learned cap.

    *prompt_size* is the UTF-8 size of the message agy was sent. The surviving
    size (``prompt_size - dropped``) becomes the learned cap only when it is
    plausible: at least ``MIN_LEARNED_SINGLE_TURN_BYTES`` and below the
    measured cap. A learned cap only ever goes down.
    """
    notice = parse_truncation_notice(text)
    if notice is None:
        return None
    observed: Optional[int] = None
    if notice.dropped_bytes and prompt_size >= MIN_LEARNED_SINGLE_TURN_BYTES:
        surviving = prompt_size - notice.dropped_bytes
        if MIN_LEARNED_SINGLE_TURN_BYTES <= surviving < MEASURED_SINGLE_TURN_BYTES:
            observed = surviving
            if learn:
                global _learned_cap
                with _learned_lock:
                    if _learned_cap is None or surviving < _learned_cap:
                        _learned_cap = surviving
    logger.warning(
        "agy truncated the prompt: %s bytes dropped from a %s-byte message "
        "(observed cap %s, learned=%s, learned cap now %s bytes)",
        notice.dropped_bytes or "unknown",
        prompt_size or "unknown",
        observed if observed is not None else "unknown",
        learn and observed is not None,
        learned_single_turn_bytes(),
    )
    return TruncationNotice(dropped_bytes=notice.dropped_bytes, observed_cap=observed)


def reset_learned_cap() -> None:
    """Forget a learned cap (tests, or after an agy upgrade)."""
    global _learned_cap
    with _learned_lock:
        _learned_cap = None
