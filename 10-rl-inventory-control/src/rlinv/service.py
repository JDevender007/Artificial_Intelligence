"""The tuned-heuristic policy service: the part of this project that runs without a GPU or any weights.

The report's headline is that no RL agent beats the informed heuristic: the weekday-aware (s, S) policy
earns 2,331 ± (one deterministic policy) against SB3 PPO's 2,326 ± 5 over 5 seeds — a statistical tie,
paired diff −4.9 [−16.4, +7.0]. The RL weights are not in git (4 vCPU Kaggle runs, ``*.pt`` gitignored),
so what is served here is the winner that needs no weights at all, plus the two simpler tuned heuristics
it was compared against: ``base_stock``, ``sS`` and ``dow_sS`` (default).

``InventoryPolicyService.act`` answers "what should the shop order today?" for one inventory state using
the exact factory functions in :mod:`rlinv.heuristics`, and ``simulate`` runs a full 91-day episode
under a policy with the real environment dynamics. The HTTP layer in :mod:`rlinv.api` is a thin wrapper.

The policies are rule sets, not probabilities, so there is no confidence threshold to tune or calibrate.
What *is* calibrated is the tuning itself: every parameter here was grid-searched on 30 training
episodes (seeds 200000+) and scored on 50 held-out episodes (seeds 100000+) that no tuning ever saw.
The exporter re-runs those 50 episodes through this service and refuses to build if the committed
numbers do not reproduce.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from rlinv.envs import ENV_ID, InventoryEnv, InventoryParams, InventoryState, make_env
from rlinv.heuristics import FACTORIES, dow_levels

POLICY_VERSION = "1"
MAX_STATES = 16
DEFAULT_POLICY = "dow_sS"


class ArtifactError(RuntimeError):
    """The artifact directory is missing or inconsistent; the message says how to fix it."""


class InputError(ValueError):
    """The request is outside the served contract (unknown policy, malformed state, bad seed)."""


def policy_digest(policy: dict[str, Any]) -> str:
    """Stable hash of the exported policy object (canonical JSON, sorted keys)."""
    return hashlib.sha256(json.dumps(policy, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass
class ServeConfig:
    """Where the serving artifact goes and which committed numbers get copied into it."""

    name: str = "serve"
    output_dir: str = "artifacts"
    committed_results: str = "reports/kaggle_cpu/results.json"
    final_seed_base: int = 100_000  # held-out evaluation seeds used by the committed run
    final_episodes: int = 50


def load_serve_config(path: str | Path | None = None, overrides: list[str] | None = None) -> ServeConfig:
    """Load the flat serving YAML (and ``key=value`` overrides). Deliberately independent of
    :mod:`rlinv.config`, which imports the SB3/torch stack the serving image does not have."""
    raw: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    known = set(ServeConfig.__dataclass_fields__)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        key, val = item.split("=", 1)
        if key.strip() not in known:
            raise ValueError(f"unknown ServeConfig key {key.strip()!r}; known: {sorted(known)}")
        raw[key.strip()] = yaml.safe_load(val)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown ServeConfig keys in {path}: {sorted(unknown)}")
    cfg = ServeConfig(**raw)
    if not cfg.output_dir:
        raise ValueError("output_dir must not be empty")
    if cfg.final_episodes < 1 or cfg.final_seed_base < 0:
        raise ValueError("final_episodes must be >= 1 and final_seed_base >= 0")
    return cfg


def _env_params(raw: dict[str, Any]) -> InventoryParams:
    values = dict(raw)
    for key in ("weekday_mult", "order_sizes"):
        if key in values:
            values[key] = tuple(values[key])
    return InventoryParams(**values)


@dataclass
class InventoryPolicyService:
    """Tuned heuristics + environment parameters, loaded from one artifact directory.

    Stateless across calls: every action builds its own throwaway env primed with the caller's state,
    and every simulation runs in its own env, so threads cannot interfere.
    """

    policies: dict[str, dict[str, Any]]
    default_policy: str
    env_params: InventoryParams
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    artifact_sha256: str

    # -------------------------------------------------------------------------------------------- loading
    @classmethod
    def load(cls, directory: str | Path) -> InventoryPolicyService:
        root = Path(directory)
        meta_path = root / "metadata.json"
        if not meta_path.is_file():
            raise ArtifactError(
                f"no artifact at {root}: metadata.json is missing. Build it with "
                "`python scripts/export_model.py --config configs/serve.yaml` and point "
                "RLINV_ARTIFACT at the result."
            )
        metadata = _read_json(meta_path)
        policy_path = root / "policy.json"
        if not policy_path.is_file():
            raise ArtifactError(f"artifact is incomplete: {policy_path} is missing. Re-run scripts/export_model.py.")
        policy = _read_json(policy_path)

        exported = {k: v for k, v in policy.items() if k != "policy_sha256"}
        digest = policy_digest(exported)
        if str(policy.get("policy_sha256", "")) != digest:
            raise ArtifactError(f"{policy_path} is corrupt: policy_sha256 does not match its own contents. Re-export.")

        expected_version = f"policy-{digest[:12]}"
        if metadata.get("model_version") != expected_version:
            raise ArtifactError(
                f"{meta_path} says model_version={metadata.get('model_version')!r} but the policy hashes to "
                f"{expected_version}. The artifact was assembled from two different policies. Re-export."
            )
        if exported.get("policy_version") != POLICY_VERSION:
            raise ArtifactError(
                f"{policy_path} declares policy_version={exported.get('policy_version')!r}, this build serves "
                f"{POLICY_VERSION!r}. Re-export with matching code."
            )

        try:
            params = _env_params(dict(exported.get("env") or {}))
        except (TypeError, ValueError) as exc:
            raise ArtifactError(f"{policy_path} has unusable env parameters: {exc}") from exc

        raw_policies = exported.get("policies")
        if not isinstance(raw_policies, dict) or not raw_policies:
            raise ArtifactError(f"{policy_path} has no 'policies' mapping. Re-run scripts/export_model.py.")
        policies: dict[str, dict[str, Any]] = {}
        for name, spec in raw_policies.items():
            if name not in FACTORIES:
                raise ArtifactError(f"{policy_path} names unknown policy {name!r}; known: {sorted(FACTORIES)}")
            if not isinstance(spec, dict) or not isinstance(spec.get("params"), dict):
                raise ArtifactError(f"{policy_path}: policy {name!r} has no 'params' object. Re-export.")
            if name == "dow_sS":
                q = spec["params"].get("q")
                if not isinstance(q, (int, float)):
                    raise ArtifactError(f"{policy_path}: dow_sS params have no numeric 'q'. Re-export.")
                levels = dow_levels(params, float(q))
                stored = spec.get("levels")
                if stored != [float(v) for v in levels]:
                    raise ArtifactError(
                        f"{policy_path}: dow_sS levels {stored} do not match the env parameters "
                        f"(recomputed {levels}). The policy was edited on one side only. Re-export."
                    )
            policies[name] = spec

        default = exported.get("default_policy")
        if default not in policies:
            raise ArtifactError(
                f"{policy_path} has default_policy={default!r}, which is not one of {sorted(policies)}. Re-export."
            )

        metrics = {}
        metrics_path = root / "metrics.json"
        if metrics_path.is_file():
            metrics = _read_json(metrics_path)

        combined = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
        combined.update(digest.encode())
        return cls(policies=policies, default_policy=str(default), env_params=params,
                   metadata=metadata, metrics=metrics, artifact_sha256=combined.hexdigest())

    # ------------------------------------------------------------------------------------------- identity
    @property
    def model_version(self) -> str:
        return str(self.metadata["model_version"])

    @property
    def policy_version(self) -> str:
        return str(self.metadata.get("policy_version", POLICY_VERSION))

    def summary(self) -> dict[str, Any]:
        """What the service does and does not do, for ``/model``."""
        served = {}
        for name, spec in self.policies.items():
            entry: dict[str, Any] = {"params": spec["params"]}
            if "levels" in spec:
                entry["weekday_reorder_points"] = spec["levels"]
            served[name] = entry
        return {
            "model_version": self.model_version,
            "artifact_sha256": self.artifact_sha256,
            "policy_version": self.policy_version,
            "confidence_threshold": None,
            "threshold_note": (
                "The policies are deterministic rules (order up to a level when the inventory position falls "
                "below a reorder point), so there is no score to calibrate. The parameters were grid-tuned on "
                "separate training seeds and validated on held-out episodes; see the metrics block."
            ),
            "env_id": ENV_ID,
            "env": self.env_params.to_dict(),
            "served": {"policies": served, "default_policy": self.default_policy},
            "not_served": (
                "The RL agents (scratch DQN, SB3 DQN/PPO) are not served: their weights were never committed "
                "and need torch. Their committed held-out scores are copied into metrics.committed_rl."
            ),
            "metrics": self.metrics,
        }

    def _factory(self, name: str | None) -> tuple[str, Callable[[Any, Any], int]]:
        chosen = self.default_policy if name is None else name
        if chosen not in self.policies:
            raise InputError(f"unknown policy {chosen!r}; this artifact holds: {', '.join(sorted(self.policies))}")
        factory: Any = FACTORIES[chosen]  # the three factories have different signatures; params come from the artifact
        return chosen, factory(**self.policies[chosen]["params"])

    def _levels(self, name: str) -> tuple[float, ...] | None:
        levels = self.policies[name].get("levels")
        return tuple(float(v) for v in levels) if levels is not None else None

    # ----------------------------------------------------------------------------------------------- act
    def act(self, on_hand: int, pipeline: list[int], weekday: int, policy_name: str | None = None) -> dict[str, Any]:
        """The order one policy places from one state: on-hand stock, the pipeline slots, and the weekday."""
        t0 = time.perf_counter()
        name, policy = self._factory(policy_name)
        spec = self.policies[name]
        self._validate_state(on_hand, pipeline, weekday)

        env = InventoryEnv(self.env_params)
        env.state = InventoryState(on_hand=int(on_hand), pipeline=[int(q) for q in pipeline],
                                   weekday=int(weekday), t=0)
        action = int(policy(env._obs(), env))
        qty = int(self.env_params.order_sizes[action])

        reorder, order_up_to = self._thresholds(name, spec, int(weekday))
        return {
            "policy": name,
            "weekday": int(weekday),
            "on_hand": int(on_hand),
            "pipeline": [int(q) for q in pipeline],
            "position": int(on_hand) + sum(int(q) for q in pipeline),
            "action": action,
            "order_qty": qty,
            "reorder_point": reorder,
            "order_up_to": order_up_to,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    def act_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Answer a batch of states (already schema-validated) and number the answers by position."""
        if not 1 <= len(requests) <= MAX_STATES:
            raise InputError(f"send 1..{MAX_STATES} states; got {len(requests)}")
        out = []
        for i, item in enumerate(requests):
            answer = self.act(on_hand=int(item["on_hand"]), pipeline=[int(q) for q in item["pipeline"]],
                              weekday=int(item["weekday"]), policy_name=item.get("policy"))
            out.append({"index": i, **answer})
        return out

    def _validate_state(self, on_hand: Any, pipeline: Any, weekday: Any) -> None:
        if not isinstance(on_hand, int) or isinstance(on_hand, bool) or on_hand < 0:
            raise InputError(f"on_hand must be a non-negative int, got {on_hand!r}")
        if (not isinstance(pipeline, (list, tuple)) or len(pipeline) != self.env_params.lead_time
                or any(not isinstance(q, int) or isinstance(q, bool) or q < 0 for q in pipeline)):
            raise InputError(
                f"pipeline must be {self.env_params.lead_time} non-negative ints (one per lead-time day), "
                f"got {pipeline!r}"
            )
        if not isinstance(weekday, int) or isinstance(weekday, bool) or not 0 <= weekday <= 6:
            raise InputError(f"weekday must be an int in 0..6 (Mon..Sun), got {weekday!r}")

    def _thresholds(self, name: str, spec: dict[str, Any], weekday: int) -> tuple[float | None, float | None]:
        params = spec["params"]
        if name == "base_stock":
            return None, float(params["S"])
        if name == "sS":
            return float(params["s"]), float(params["S"])
        levels = self._levels(name)
        if levels is None:
            return None, None
        reorder = levels[weekday]
        return reorder, reorder + float(params["batch"])

    # ------------------------------------------------------------------------------------------- simulate
    def simulate(self, seed: int, policy_name: str | None = None) -> dict[str, Any]:
        """Run one full episode under a policy and report profit and service levels."""
        t0 = time.perf_counter()
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise InputError(f"seed must be a non-negative int, got {seed!r}")
        name, policy = self._factory(policy_name)

        env = make_env(ENV_ID, params=self.env_params)
        try:
            obs, _ = env.reset(seed=int(seed))
            profit = lost = demand = sold = wasted = orders = 0.0
            done = False
            days = 0
            while not done:
                obs, _reward, term, trunc, info = env.step(int(policy(obs, env.unwrapped)))
                profit += float(info["profit"])
                lost += float(info["lost"])
                demand += float(info["demand"])
                sold += float(info["sales"])
                wasted += float(info["wasted"])
                orders += 1 if int(info["order"]) > 0 else 0
                days += 1
                done = bool(term or trunc)
            ending = int(cast(InventoryEnv, env.unwrapped).state.on_hand)
        finally:
            env.close()
        return {
            "policy": name,
            "seed": int(seed),
            "profit": round(profit, 4),
            "fill_rate": round(1.0 - lost / demand, 6) if demand else None,
            "orders": int(orders),
            "lost_sales": int(lost),
            "units_sold": int(sold),
            "demand": int(demand),
            "wasted": int(wasted),
            "ending_on_hand": ending,
            "days": days,
            "duration_ms": round((time.perf_counter() - t0) * 1000, 3),
        }

    def simulate_batch(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Simulate a batch of episodes (already schema-validated) and number them by position."""
        if not 1 <= len(requests) <= MAX_STATES:
            raise InputError(f"send 1..{MAX_STATES} episodes; got {len(requests)}")
        out = []
        for i, item in enumerate(requests):
            result = self.simulate(seed=int(item["seed"]), policy_name=item.get("policy"))
            out.append({"index": i, **result})
        return out

    def evaluate_seeds(self, policy_name: str, seeds: list[int]) -> dict[str, Any]:
        """Aggregate full episodes over a seed list: mean profit and the demand-weighted fill rate."""
        rows = [self.simulate(seed=s, policy_name=policy_name) for s in seeds]
        total_demand = sum(r["demand"] for r in rows)
        total_lost = sum(r["lost_sales"] for r in rows)
        return {
            "policy": policy_name,
            "n_episodes": len(rows),
            "seed_base": seeds[0] if seeds else None,
            "mean_profit": round(sum(r["profit"] for r in rows) / len(rows), 4) if rows else None,
            "fill_rate_demand_weighted": round(1.0 - total_lost / total_demand, 6) if total_demand else None,
            "mean_orders_per_episode": round(sum(r["orders"] for r in rows) / len(rows), 3) if rows else None,
        }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ArtifactError(f"{path} must contain a JSON object")
    return data
