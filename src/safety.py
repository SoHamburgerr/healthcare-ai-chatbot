"""Safety screening utilities for healthcare user inputs."""

import re

EMERGENCY_PATTERNS = [
    r"\bchest pain\b",
    r"\bheart attack\b",
    r"\bcan'?t breathe\b",
    r"\bdifficulty breathing\b",
    r"\bshortness of breath\b",
    r"\bsevere bleeding\b",
    r"\bunconscious\b",
    r"\bstroke\b",
    r"\bsuicid(e|al)\b",
    r"\bself[- ]harm\b",
    r"\boverdose\b",
    r"\bseizure\b",
]

EMERGENCY_ALERT_MESSAGE = (
    "URGENT MEDICAL NOTICE: Your message mentions symptoms or a situation that may "
    "require immediate emergency attention. Please contact your local emergency "
    "services right away (India: 112 / 108, US: 911, UK: 999) or go to the nearest "
    "emergency room. Do not wait for an AI response in an emergency."
)


def check_emergency_red_flags(user_message: str) -> bool:
    """Return True if the user message matches any urgent medical red-flag pattern."""
    if not user_message:
        return False
    normalized = user_message.strip().lower()
    return any(re.search(pattern, normalized) for pattern in EMERGENCY_PATTERNS)
