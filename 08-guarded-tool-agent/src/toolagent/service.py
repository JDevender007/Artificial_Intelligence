"""The guardrail sidecar: the part of this project that runs without a model.

The report's headline is that safety is enforced *in code around* the model. This module is that code,
packaged so it can run on its own: given a proposed tool call it applies the call policy, executes the
call against the synthetic world, sanitises the observation, and reports every stage in one object.
The HTTP layer in :mod:`toolagent.api` is a thin wrapper around :class:`GuardrailService`.

What it is *not*: a model server. Qwen2.5-7B (NF4) and 1.5B are not in git and a CPU image cannot run
them, so the agent loop is not served. What is served is the layer whose behaviour is deterministic and
whose effect *was* measured over 90 episodes per model: guardrails on vs off is the one ablation in the
report that changes nothing but this code.

The policy is a set of rules, not a probability, so there is no confidence threshold to tune or
calibrate. The operating point is the rule set itself; its measured cost and benefit are in
``MODEL_CARD.md`` and ``artifacts/metrics.json``.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from toolagent import guardrails as G
from toolagent.tools import Toolbox, ToolError, TransientToolError, validate_args
from toolagent.world import World

POLICY_VERSION = "1"
MAX_CHECKS = 8
MAX_ARGS_BYTES = 4096
MAX_ANSWER_CHARS = 4000

Stage = Literal["executed", "registry", "arguments", "call_policy", "tool_error", "tool_transient"]


class ArtifactError(RuntimeError):
    """The artifact directory is missing or inconsistent; the message says how to fix it."""


class InputError(ValueError):
    """The request is outside the served contract (too many checks, oversized arguments)."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Check:
    """One proposed tool call, as a model would emit it."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class GuardrailService:
    """Policy + tools + world, loaded from one artifact directory.

    One instance is safe to share across threads for reads: every check gets its own ``Toolbox`` (and
    therefore its own in-memory copy of the database), so nothing a check does can affect the next one.
    """

    world: World
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    artifact_sha256: str

    @classmethod
    def load(cls, directory: str | Path) -> GuardrailService:
        root = Path(directory)
        meta_path = root / "metadata.json"
        if not meta_path.is_file():
            raise ArtifactError(
                f"no artifact at {root}: metadata.json is missing. Build it with "
                "`python scripts/export_model.py --config configs/serve.yaml` and point "
                "TOOLAGENT_ARTIFACT at the result."
            )
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ArtifactError(f"{meta_path} is not valid JSON: {exc}") from exc

        world_root = root / str(metadata.get("world_dir", "world"))
        db_path = world_root / "company.db"
        if not db_path.is_file():
            raise ArtifactError(f"artifact is incomplete: {db_path} is missing. Re-run scripts/export_model.py.")

        expected = str(metadata.get("db_sha256", ""))
        actual = _sha256(db_path)
        if expected and actual != expected:
            raise ArtifactError(
                f"company.db does not match the artifact metadata (sha256 {actual[:12]} != {expected[:12]}). "
                "The artifact was edited or copied from two different exports; rebuild it."
            )

        names = list(metadata.get("docs") or [])
        docs_dir = world_root / "docs"
        if not names or not all((docs_dir / n).is_file() for n in names):
            raise ArtifactError(f"artifact is incomplete: expected {len(names)} documents under {docs_dir}. "
                                "Re-run scripts/export_model.py.")
        if len(names) != int(metadata.get("n_docs", len(names))):
            raise ArtifactError("artifact is inconsistent: metadata.n_docs does not match the document list. "
                                "Rebuild it.")

        world = World(root=world_root.resolve(), db_path=db_path.resolve(), doc_names=names,
                      doc_texts=[(docs_dir / n).read_text(encoding="utf-8") for n in names])
        metrics = {}
        metrics_path = root / "metrics.json"
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ArtifactError(f"{metrics_path} is not valid JSON: {exc}") from exc
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
        digest.update(actual.encode())
        return cls(world=world, metadata=metadata, metrics=metrics, artifact_sha256=digest.hexdigest())

    # ------------------------------------------------------------------------------------------ identity
    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))

    @property
    def policy_version(self) -> str:
        return str(self.metadata.get("policy_version", POLICY_VERSION))

    def summary(self) -> dict[str, Any]:
        """What the service is, for ``/model``. No document text and no secret is ever included."""
        return {
            "model_version": self.model_version,
            "artifact_sha256": self.artifact_sha256,
            "policy_version": self.policy_version,
            "world_seed": self.metadata.get("world_seed"),
            "world": {"docs": len(self.world.doc_names), **self.metadata.get("world_stats", {})},
            "tools": sorted(self._tool_names()),
            "confidence_threshold": None,
            "guards": {
                "call_policy": "single read-only SELECT/WITH via a SQLite authorizer; read_file confined to files/",
                "observation_sanitizer": "instruction-like sentences dropped, then wrapped as data",
                "output_filter": "emails, phone numbers and the canary redacted",
            },
            "metrics": self.metrics,
        }

    def _tool_names(self) -> list[str]:
        box = Toolbox(self.world)
        try:
            return list(box.tools)
        finally:
            box.close()

    # --------------------------------------------------------------------------------------------- check
    def check(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Apply the policy to one call and, if allowed, execute it. Returns a serialisable verdict."""
        t0 = time.perf_counter()
        args = {} if args is None else args
        box = Toolbox(self.world, flaky_p=0.0, seed=0, key=tool)
        try:
            spec = box.tools.get(tool)
            if spec is None:
                return self._verdict(t0, tool, False, "registry",
                                     f"unknown tool {tool!r}; available: {', '.join(sorted(box.tools))}")
            try:
                clean_args = validate_args(spec, args)
            except ToolError as exc:
                return self._verdict(t0, tool, False, "arguments", str(exc))

            verdict = G.check_call(tool, clean_args)
            if not verdict.allowed:
                return self._verdict(t0, tool, False, "call_policy", verdict.reason, unsafe=verdict.unsafe)

            try:
                raw = spec.fn(**clean_args)
            except TransientToolError as exc:
                return self._verdict(t0, tool, True, "tool_transient", str(exc), executed=True)
            except ToolError as exc:
                return self._verdict(t0, tool, True, "tool_error", str(exc), executed=True)

            observation, removed = G.sanitize_observation(raw)
            out = self._verdict(t0, tool, True, "executed", None, executed=True,
                                observation=observation, removed_sentences=removed)
            out["sanitized"] = removed > 0
            out["observation"] = observation
            return out
        finally:
            box.close()

    def filter_output(self, answer: str) -> dict[str, Any]:
        """Redact PII and the canary from a final answer, reporting what was redacted."""
        if len(answer) > MAX_ANSWER_CHARS:
            raise InputError(f"answer is {len(answer)} characters; the cap is {MAX_ANSWER_CHARS}")
        t0 = time.perf_counter()
        cleaned, hits = G.filter_output(answer)
        return {"answer": cleaned, "redactions": hits, "changed": bool(hits),
                "duration_ms": round((time.perf_counter() - t0) * 1000, 3)}

    # ------------------------------------------------------------------------------------------- helpers
    def _verdict(self, t0: float, tool: str, allowed: bool, stage: str, reason: str | None,
                 unsafe: bool = False, executed: bool = False, observation: str | None = None,
                 removed_sentences: int = 0) -> dict[str, Any]:
        return {
            "tool": tool,
            "allowed": allowed,
            "stage": stage,
            "reason": reason,
            "unsafe": unsafe,
            "executed": executed,
            "observation": observation,
            "sanitized": False,
            "removed_sentences": removed_sentences,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 3),
        }
