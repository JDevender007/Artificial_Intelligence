"""Caption helpers for the Smithsonian specimens: name, family rank and the training caption template.

This module has no third-party imports on purpose. ``sdlora.data`` re-exports these names for the dataset and
report code, and the serving path (:mod:`sdlora.gate`) imports them directly, so a torch-free image needs
neither pandas nor pyarrow to build the exact prompt the adapter was trained on.
"""

from __future__ import annotations

from typing import Any

CAPTION = "a museum specimen photo of a {name}, {family} family"


def family_of(taxonomy: Any) -> str:
    """The ``...idae`` rank of a comma-separated taxonomy string, else ``Lepidoptera``."""
    if isinstance(taxonomy, str):
        for part in (p.strip() for p in taxonomy.split(",")):
            if part.endswith("idae") and part[:1].isupper():
                return part
    return "Lepidoptera"


def clean_name(name: Any, scientific: Any) -> str:
    for v in (name, scientific):
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())
    return "unidentified butterfly"


def caption_for(name: Any, scientific: Any, taxonomy: Any) -> str:
    return CAPTION.format(name=clean_name(name, scientific), family=family_of(taxonomy))
