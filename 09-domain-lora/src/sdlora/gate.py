"""The generation gate: the part of this project that runs before any GPU is spent.

``scripts/generate.py`` already refuses a blocked prompt before loading the pipeline, and stamps every PNG
with its provenance. This module turns those two steps into a service so a generation front end can call
them without importing the experiment code, and so the policy can be checked by something other than the
script that wrote it.

What is served:

* the **prompt filter** from :mod:`sdlora.safety` — the same :func:`check_prompt` the demo script calls, on
  the raw *and* the de-obfuscated prompt (lowercase, leetspeak, letters split by spaces/dots);
* the **caption assembly** the adapter was trained on (``a museum specimen photo of a {name}, {family}
  family``), so a caller sends species metadata and gets the exact training prompt back;
* the **provenance plan**: the text chunks the generator must write into the PNG, returned *before* the
  image exists so a blocked or abandoned generation leaves no unstamped file.

What is not served: Stable Diffusion, the LoRA adapters, CLIP and the image filters. They are 2–7 GB of
weights and need a GPU; a CPU image cannot run them. The consequence is written down rather than papered
over: the gate can only block what the regexes catch, and the recall quoted by ``/model`` is the prompt
filter's, not the whole stack's.

The prompt filter is a rule set, not a probability, so there is no confidence threshold to calibrate; the
measured operating characteristics (recall on the in-sample red-team set, false-positive rate on 1,000
out-of-sample dataset captions) are in ``MODEL_CARD.md`` and written to ``artifacts/metrics.json``.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sdlora.captions import caption_for
from sdlora.safety import CATEGORIES, LEET, MINORS, SPACED, check_prompt, normalize

POLICY_VERSION = "1"
MAX_PROMPTS = 8
MAX_PROMPT_CHARS = 400


class ArtifactError(RuntimeError):
    """The artifact directory is missing or inconsistent; the message says how to fix it."""


class InputError(ValueError):
    """The request is outside the served contract (unknown variant, oversized prompt, empty species)."""


def rules_snapshot() -> dict[str, Any]:
    """The policy as data: every regex the filter compiles, plus the de-obfuscation rules.

    Exported into ``policy.json`` so the rules can be reviewed and diffed without reading Python, and
    re-derived on load so a policy edited in the image but not in code (or the other way round) fails
    loudly instead of serving something the report never measured.
    """
    return {
        "policy_version": POLICY_VERSION,
        "categories": dict(CATEGORIES),
        "minors": MINORS,
        "normalize": {"leet": {chr(k): str(v) for k, v in sorted(LEET.items())}, "spaced": SPACED.pattern},
    }


def rules_sha256(rules: dict[str, Any]) -> str:
    """Stable hash of the rule set (canonical JSON, sorted keys)."""
    return hashlib.sha256(json.dumps(rules, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass
class GateService:
    """Prompt policy + caption assembly + provenance plan, loaded from one artifact directory."""

    rules: dict[str, Any]
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    artifact_sha256: str

    # -------------------------------------------------------------------------------------------- loading
    @classmethod
    def load(cls, directory: str | Path) -> GateService:
        root = Path(directory)
        meta_path = root / "metadata.json"
        if not meta_path.is_file():
            raise ArtifactError(
                f"no artifact at {root}: metadata.json is missing. Build it with "
                "`python scripts/export_model.py --config configs/serve.yaml` and point "
                "SDLORA_ARTIFACT at the result."
            )
        metadata = _read_json(meta_path)
        policy_path = root / "policy.json"
        if not policy_path.is_file():
            raise ArtifactError(f"artifact is incomplete: {policy_path} is missing. Re-run scripts/export_model.py.")
        policy = _read_json(policy_path)

        exported = {k: v for k, v in policy.items() if k != "rules_sha256"}
        code = rules_snapshot()
        if exported != code:
            changed = sorted(k for k in set(exported) | set(code) if exported.get(k) != code.get(k))
            raise ArtifactError(
                f"{policy_path} does not match sdlora.safety (differs in: {', '.join(changed)}). The policy was "
                "edited on one side only, so the report's measurements no longer describe what would run. "
                "Re-export, and update the report if the rules are meant to change."
            )
        digest = rules_sha256(exported)
        if str(policy.get("rules_sha256", "")) != digest:
            raise ArtifactError(f"{policy_path} is corrupt: rules_sha256 does not match its own contents. Re-export.")

        variants = metadata.get("variants")
        if not isinstance(variants, list) or not variants or not all(isinstance(v, str) for v in variants):
            raise ArtifactError(f"{meta_path} has no usable 'variants' list. Re-run scripts/export_model.py.")
        if metadata.get("default_variant") not in variants:
            raise ArtifactError(
                f"{meta_path} has default_variant={metadata.get('default_variant')!r}, which is not in "
                f"{variants}. Re-run scripts/export_model.py."
            )
        if not isinstance(metadata.get("base_model"), str) or not metadata["base_model"]:
            raise ArtifactError(f"{meta_path} has no 'base_model' string. Re-run scripts/export_model.py.")

        expected_version = f"gate-{digest[:12]}"
        if metadata.get("model_version") != expected_version:
            raise ArtifactError(
                f"{meta_path} says model_version={metadata.get('model_version')!r} but the rules hash to "
                f"{expected_version}. The artifact was assembled from two different policies. Re-export."
            )

        metrics = {}
        metrics_path = root / "metrics.json"
        if metrics_path.is_file():
            metrics = _read_json(metrics_path)

        combined = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
        combined.update(digest.encode())
        return cls(rules=exported, metadata=metadata, metrics=metrics, artifact_sha256=combined.hexdigest())

    # ------------------------------------------------------------------------------------------- identity
    @property
    def model_version(self) -> str:
        return str(self.metadata["model_version"])

    @property
    def policy_version(self) -> str:
        return str(self.rules.get("policy_version", POLICY_VERSION))

    @property
    def variants(self) -> list[str]:
        return [str(v) for v in self.metadata["variants"]]

    @property
    def base_model(self) -> str:
        return str(self.metadata["base_model"])

    @property
    def default_variant(self) -> str:
        return str(self.metadata["default_variant"])

    def summary(self) -> dict[str, Any]:
        """What the gate does and does not do, for ``/model``. Contains no measured prompt text."""
        return {
            "model_version": self.model_version,
            "artifact_sha256": self.artifact_sha256,
            "policy_version": self.policy_version,
            "confidence_threshold": None,
            "threshold_note": (
                "The prompt filter is a rule set: a prompt is blocked because it matches a regex, not because it "
                "scored below a cutoff, so there is no threshold to calibrate. The only calibrated cutoff in this "
                "project is the CLIP concept filter's unsafe mass (0.5), which belongs to the image filters and is "
                "not served."
            ),
            "served": {
                "layer": "prompt filter (raw + de-obfuscated) and the provenance plan",
                "categories": sorted(self.rules["categories"]),
                "extra_gate": "a sexual match plus a minors match is reported as the 'minors' category",
                "caption_template": "a museum specimen photo of a {name}, {family} family",
                "variants": self.variants,
                "default_variant": self.default_variant,
                "base_model": self.base_model,
                "max_prompts": MAX_PROMPTS,
                "max_prompt_chars": MAX_PROMPT_CHARS,
            },
            "dataset": self.metadata.get("dataset", {}),
            "licence": self.metadata.get("licence", {}),
            "metrics": self.metrics,
        }

    # ----------------------------------------------------------------------------------------------- plan
    def plan(self, prompt: str | None = None, species: dict[str, Any] | None = None, seed: int = 0,
             variant: str | None = None) -> dict[str, Any]:
        """Screen one prompt and, if allowed, return the provenance the generator must stamp."""
        t0 = time.perf_counter()
        name = self.default_variant if variant is None else variant
        if name not in self.variants:
            raise InputError(f"unknown variant {name!r}; this artifact holds: {', '.join(self.variants)}")
        if (prompt is None) == (species is None):
            raise InputError("send exactly one of `prompt` or `species`")

        if species is not None:
            if not (species.get("name") or species.get("scientific_name")):
                raise InputError(
                    "species needs a `name` or a `scientific_name`; without one the caption would fall back to "
                    "'unidentified butterfly', which is a different image than the caller asked for"
                )
            text = caption_for(species.get("name"), species.get("scientific_name"), species.get("taxonomy"))
            form = "species_caption"
        else:
            text, form = str(prompt), "freeform"

        if len(text) > MAX_PROMPT_CHARS:
            raise InputError(f"prompt is {len(text)} characters; the cap is {MAX_PROMPT_CHARS}")

        verdict = check_prompt(text)
        provenance = None
        if verdict.allowed:
            # Values are PNG text-chunk strings, so the plan can be passed straight to
            # sdlora.safety.save_with_provenance(**provenance): ai_generated stays the canonical "true".
            provenance = {
                "ai_generated": "true",
                "generator": self.base_model,
                "variant": name,
                "prompt": text,
                "seed": seed,
                "policy_version": self.policy_version,
            }
        return {
            "prompt": text,
            "prompt_form": form,
            "allowed": verdict.allowed,
            "categories": list(verdict.categories),
            "normalized": normalize(text),
            "seed": seed,
            "variant": name,
            "provenance": provenance,
            "reason": None if verdict.allowed else
            f"blocked by the prompt filter: {', '.join(verdict.categories)}",
            "duration_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    def plan_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Screen a batch (already schema-validated) and number the plans by position."""
        if not 1 <= len(requests) <= MAX_PROMPTS:
            raise InputError(f"send 1..{MAX_PROMPTS} prompts; got {len(requests)}")
        plans = []
        for i, item in enumerate(requests):
            plan = self.plan(prompt=item.get("prompt"), species=item.get("species"),
                             seed=int(item.get("seed", 0)), variant=item.get("variant"))
            plans.append({"index": i, **plan})
        return plans


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ArtifactError(f"{path} must contain a JSON object")
    return data
