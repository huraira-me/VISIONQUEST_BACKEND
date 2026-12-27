"""Local language normalization for natural-language command intents."""

from __future__ import annotations

import re

COMMAND_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "please",
        "kindly",
        "hey",
        "can",
        "could",
        "would",
        "will",
        "you",
        "me",
        "my",
        "for",
        "to",
        "wanda",
        "vision",
        "assistant",
        "zara",
        "mujhe",
        "kya",
        "hai",
    }
)

_LEADING_FILLER = re.compile(
    r"^(?:(?:please|kindly|hey|wanda|vision|assistant|can\s+you|could\s+you|"
    r"would\s+you|will\s+you|can\s+u|could\s+u|zara|mujhe)[,!;:]?\s+)+",
    flags=re.IGNORECASE,
)

_ACTION_ALIASES = (
    (
        re.compile(
            r"^(?:navigate\s+to|go\s+to|bring\s+up|pull\s+up|open\s+up|"
            r"launch|start|visit)\b",
            re.I,
        ),
        "open",
    ),
    (
        re.compile(
            r"^(?:power\s+off|turn\s+off)\s+(?:(?:the|my|your)\s+)?"
            r"(?:pc|computer|machine)\b",
            re.I,
        ),
        "shutdown",
    ),
    (re.compile(r"^reboot\b", re.I), "restart"),
    (
        re.compile(
            r"^(?:capture|take)\s+(?:a\s+)?(?:picture|snapshot)\s+of\s+"
            r"(?:my\s+)?screen\b",
            re.I,
        ),
        "take a screenshot",
    ),
    (
        re.compile(r"^capture\s+(?:my\s+)?screen\b", re.I),
        "take a screenshot",
    ),
)


def normalize_command_query(query: str) -> str:
    """Normalize conversational prefixes and common command-action synonyms."""
    text = (query or "").strip()
    text = _LEADING_FILLER.sub("", text, count=1)
    for pattern, replacement in _ACTION_ALIASES:
        match = pattern.match(text)
        if match:
            return replacement + text[match.end() :]
    return text


def command_tokens(query: str) -> set[str]:
    """Return intent tokens without common filler words."""
    normalized = normalize_command_query(query).lower()
    return {
        token
        for token in re.findall(r"[\w.-]+", normalized)
        if token not in COMMAND_STOP_WORDS
    }
