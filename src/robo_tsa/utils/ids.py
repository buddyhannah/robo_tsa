"""Shared identifier helpers: one slug convention for all pipeline stages."""
import re


def slugify(text: str) -> str:
    """Lowercase snake_case version of a name, used as an id."""
    text = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return text or "item"


def asp_const(text: str) -> str:
    """Slug that is safe to use as an ASP constant. """
    s = slugify(text)
    return s if s[0].isalpha() else "v_" + s