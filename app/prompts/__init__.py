"""
Prompt template loader.
All prompts live in this directory as standalone text files.
"""

import re
from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent


def get_prompt_path(name: str) -> Path:
    if not name.endswith(".txt"):
        name = f"{name}.txt"
    path = _PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt template '{name}' not found at {path}")
    return path


def load_prompt(name: str) -> str:
    """Read prompt template from file."""
    path = get_prompt_path(name)
    return path.read_text(encoding="utf-8")


def render_prompt(name: str, **kwargs) -> str:
    """Load prompt template and safely substitute {key} placeholders in a single pass."""
    template = load_prompt(name)
    if not kwargs:
        return template
    pattern = re.compile(r"\{(" + "|".join(re.escape(k) for k in kwargs) + r")\}")
    return pattern.sub(lambda m: str(kwargs[m.group(1)]), template)
