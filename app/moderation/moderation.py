from __future__ import annotations

from typing import Tuple

BANNED_KEYWORDS = {
    "terrorism", "bomb", "explosive", "child sexual", "csam", "suicide", "self-harm",
}


def check_prompt_safe(prompt: str) -> Tuple[bool, str | None]:
    lower = prompt.lower()
    for bad in BANNED_KEYWORDS:
        if bad in lower:
            return False, f"Contains disallowed content: {bad}"
    return True, None