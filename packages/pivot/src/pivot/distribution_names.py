"""Distribution names as PEP 503 normalises them and PEP 508 spells them, for the configuration's
`core.keyed_index_distributions` and for the installed distributions alike.

A leaf: it imports nothing from pivot, so `config.models` can validate a name without importing
`installed_distributions`, which imports `pivot.storage`, which imports the configuration."""

import re

REQUIREMENT_NAME = re.compile(r"[A-Z0-9](?:[A-Z0-9._-]*[A-Z0-9])?", re.IGNORECASE)


def normalize(name: str) -> str:
    """Normalize a distribution name according to PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def distribution_name(name: str) -> str | None:
    """The PEP 503 name of a whole PEP 508 distribution name, or None for invalid text."""
    if not name.isascii() or REQUIREMENT_NAME.fullmatch(name) is None:
        return None
    return normalize(name)
