"""Shared fixtures: a weight-free serving artifact built in a temp directory.

The real artifact (``artifacts/``) is gitignored, so CI has none. These fixtures write the same three files
``scripts/export_model.py`` writes, from the same functions, so the loader is exercised against something a
build would actually produce.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from sdlora.gate import MAX_PROMPT_CHARS, MAX_PROMPTS, POLICY_VERSION, GateService, rules_sha256, rules_snapshot

VARIANTS = ["base", "lora_r16@400", "lora_r16@800"]
DEFAULT_VARIANT = "lora_r16@800"


def write_artifact(root: Path, *, drop_metrics: bool = False, **metadata_overrides: Any) -> Path:
    """Write policy.json / metadata.json / metrics.json as the exporter does."""
    rules = rules_snapshot()
    digest = rules_sha256(rules)
    root.mkdir(parents=True, exist_ok=True)
    (root / "policy.json").write_text(json.dumps({**rules, "rules_sha256": digest}), encoding="utf-8")
    metadata: dict[str, Any] = {
        "model_version": f"gate-{digest[:12]}",
        "policy_version": POLICY_VERSION,
        "rules_sha256": digest,
        "categories": sorted(rules["categories"]),
        "variants": list(VARIANTS),
        "default_variant": DEFAULT_VARIANT,
        "base_model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "dataset": {"repo": "huggan/smithsonian_butterflies_subset", "licence": "CC0-1.0"},
        "licence": {"code": "MIT", "base_model": "CreativeML OpenRAIL-M", "dataset": "CC0-1.0"},
        "max_prompts": MAX_PROMPTS,
        "max_prompt_chars": MAX_PROMPT_CHARS,
    }
    metadata.update(metadata_overrides)
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if not drop_metrics:
        (root / "metrics.json").write_text(json.dumps({"gate": {"red_team": {"recall": 1.0}}}), encoding="utf-8")
    return root


@pytest.fixture
def artifact(tmp_path: Path) -> Path:
    return write_artifact(tmp_path / "artifacts")


@pytest.fixture
def svc(artifact: Path) -> GateService:
    return GateService.load(artifact)


@pytest.fixture
def make_artifact(tmp_path: Path) -> Any:
    """Factory for the cases that need a deliberately broken or second artifact."""

    def _make(name: str = "artifacts", **overrides: Any) -> Path:
        return write_artifact(tmp_path / name, **overrides)

    return _make
