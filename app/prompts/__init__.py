"""
Prompt template loader.
All prompts live in this directory as standalone text files.
"""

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
    """Load prompt template and fill format placeholders."""
    template = load_prompt(name)
    return template.format(**kwargs)
