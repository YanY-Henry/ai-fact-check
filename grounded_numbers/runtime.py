from __future__ import annotations

import os


def require_env_var(name: str, description: str | None = None) -> str:
    """Return an environment variable or raise a readable error."""
    value = os.environ.get(name)
    if value and not value.startswith("<"):
        return value

    if description:
        raise RuntimeError(f"Missing {name}. Set it before running {description}.")

    raise RuntimeError(f"Missing required environment variable: {name}")
