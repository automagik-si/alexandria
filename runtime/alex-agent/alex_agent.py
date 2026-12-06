#!/usr/bin/env python3
"""Portable Alex Agent Runtime (Akasha DSH, `wa-alex` WhatsApp bridge, and `alex` CLI).

Provides:
  - Grounded read-only tool dispatch over canonical Alexandria feeds (`alex-catalog.json`,
    `web/model-cards/model-cards.json`, `intelligence-score/engine-quality-ranking.json`,
    `runtime/resilience-policy.json`, `sustainability/grid-factors.json`).
  - Hard-gated WebAuthn `signature_required` proposal generation for all fleet & billing mutations
    (aligned with Akasha `packages/coworker-bridge/` — NEVER executes mutations directly).
  - Strict `max_bot_hops == 1` delegation guard for Jerry (`wa-jerry`) ops handoffs.
  - Thesis 1 cache-aware session routing (`cognition/decide/hysteresis.py`) for `model: "alex"`.
  - Fail-closed log scrubbing (`commons/pii/brazil_validators.py` + secret token redaction).

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "commons" / "pii") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "commons" / "pii"))
if str(REPO_ROOT / "cognition" / "decide") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "cognition" / "decide"))

from brazil_validators import scrub_text  # noqa: E402
from hysteresis import CandidateDecision, SessionState, choose_route  # noqa: E402

SECRET_TOKEN_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-]{12,}|sk-[A-Za-z0-9_\-]{12,}|gh[pousr]_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{16,})"
)
USER_AGENT = "alex-agent-runtime/1.0 (+https://github.com/automagik-si/alexandria)"


def sanitize_for_log(text: str) -> str:
    """Scrub Brazilian/universal PII and bearer/API secrets before writing any log or trace."""
    redacted = SECRET_TOKEN_RE.sub("[REDACTED_SECRET]", text)
    scrubbed, _manifest = scrub_text(redacted)
    return scrubbed


class AlexAgentRuntime:
    """Zero-dependency portable Alex brain grounded in canonical Alexandria feeds."""

    def __init__(self, repo_root: Path = REPO_ROOT) -> None:
        self.repo_root = Path(repo_root)
        self.spec: dict[str, Any] = json.loads(
            (self.repo_root / "runtime" / "alex-agent" / "alex-agent-spec.json").read_text(encoding="utf-8")
        )
        self.system_prompt: str = (
            self.repo_root / self.spec["system_prompt_path"]
        ).read_text(encoding="utf-8")
        self.catalog: dict[str, Any] = json.loads(
            (self.repo_root / "alex-catalog.json").read_text(encoding="utf-8")
        )
        self.model_cards: dict[str, Any] = json.loads(
            (self.repo_root / "web" / "model-cards" / "model-cards.json").read_text(encoding="utf-8")
        )
        self.engine_ranking: dict[str, Any] = json.loads(
            (self.repo_root / "intelligence-score" / "engine-quality-ranking.json").read_text(encoding="utf-8")
        )
        self.resilience_policy: dict[str, Any] = json.loads(
            (self.repo_root / "runtime" / "resilience-policy.json").read_text(encoding="utf-8")
        )
        self.grid_factors: dict[str, Any] = json.loads(
            (self.repo_root / "sustainability" / "grid-factors.json").read_text(encoding="utf-8")
        )

        self._public_cards_by_id: dict[str, dict[str, Any]] = {
            c["model_id"]: c for c in self.model_cards.get("cards", [])
        }
        self._allowed_read_only: set[str] = set(self.spec["tool_boundaries"]["read_only_autonomous"])
        self._signature_required_actions: set[str] = set(
            self.spec["tool_boundaries"]["signature_required_proposals"]
        )
        self._max_bot_hops: int = int(self.spec["channels"]["whatsapp_bridge"]["max_bot_hops"])

    def openai_tools_schema(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function-calling definitions for Alex's grounded tools."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "lookup_model_card",
                    "description": "Look up a public alex-* model's open-weight Hugging Face repo, license, Fair Economics pricing, and live receipts.",
                    "parameters": {
                        "type": "object",
                        "properties": {"model_id": {"type": "string", "description": "Public alias like alex-free, alex-eco, alex-fast, alex-code"}},
                        "required": ["model_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_public_models",
                    "description": "List all public open-weight alex-* roles (never includes internal license-gated models).",
                    "parameters": {
                        "type": "object",
                        "properties": {"category": {"type": "string", "description": "Optional category filter"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "estimate_fair_price",
                    "description": "Estimate transparent Fair Economics cost in USD for a public alex-* model given input, cached, and output tokens.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "model_id": {"type": "string"},
                            "input_tokens": {"type": "integer", "minimum": 0},
                            "cached_tokens": {"type": "integer", "minimum": 0},
                            "output_tokens": {"type": "integer", "minimum": 0},
                        },
                        "required": ["model_id", "input_tokens", "output_tokens"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_engine_ranking",
                    "description": "Return the latest Realism Mark v2.0 x GPU Economics inference-engine quality ranking.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_resilience_policy",
                    "description": "Inspect Alexandria Cloud's priority lanes, circuit breaker, retry budget, and trust-tier isolation policy.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "check_carbon_policy",
                    "description": "Return regional grid carbon intensity factors and current honesty status of the 2x carbon removal proposal.",
                    "parameters": {
                        "type": "object",
                        "properties": {"region": {"type": "string", "description": "Optional ISO grid region like BR, NO, US"}},
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "delegate_to_jerry_ops",
                    "description": "Delegate a read-only GPU fleet, lease, TTFT, or Token Farm cost query to Jerry (wa-jerry), strictly capped at 1 bot hop.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "propose_fleet_action",
                    "description": "Construct a signature_required WebAuthn approval proposal for a fleet or billing change. Never executes directly.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {"type": "string", "enum": sorted(self._signature_required_actions)},
                            "params": {"type": "object"},
                            "rationale": {"type": "string"},
                        },
                        "required": ["action", "rationale"],
                    },
                },
            },
        ]

    def dispatch_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        bot_hop: int = 0,
    ) -> dict[str, Any]:
        """Execute a grounded read-only tool or construct a fail-closed WebAuthn mutation proposal."""
        args = arguments or {}

        if tool_name == "propose_fleet_action":
            return self._propose_fleet_action(args)

        # Direct invocation of a mutating action name is always wrapped into a WebAuthn proposal, never executed!
        if tool_name in self._signature_required_actions:
            return self._propose_fleet_action({"action": tool_name, "params": args, "rationale": str(args.get("rationale") or "Requested by user")})

        if tool_name not in self._allowed_read_only:
            return {"ok": False, "error": f"Unknown or disallowed tool: {tool_name}"}

        if tool_name == "lookup_model_card":
            mid = str(args.get("model_id") or "").strip().lower()
            card = self._public_cards_by_id.get(mid)
            if not card:
                return {
                    "ok": False,
                    "error": f"Model {mid!r} is not in the public Alexandria model cards roster.",
                }
            return {"ok": True, "card": card}

        if tool_name == "list_public_models":
            cat = str(args.get("category") or "").strip().lower()
            cards = self.model_cards.get("cards", [])
            if cat:
                cards = [
                    c
                    for c in cards
                    if cat in str(c.get("lane", "")).lower() or cat in str(c.get("lane_label", "")).lower()
                ]
            return {
                "ok": True,
                "count": len(cards),
                "models": [
                    {
                        "model_id": c["model_id"],
                        "display_name": c.get("display_name"),
                        "lane": c.get("lane"),
                        "weights": (c.get("current_open_choice") or {}).get("repo"),
                        "license": (c.get("current_open_choice") or {}).get("license"),
                        "economics": c.get("economics"),
                    }
                    for c in cards
                ],
            }

        if tool_name == "estimate_fair_price":
            mid = str(args.get("model_id") or "").strip().lower()
            card = self._public_cards_by_id.get(mid)
            if not card:
                return {"ok": False, "error": f"Model {mid!r} is not in the public roster."}
            econ = card.get("economics") or {}
            in_tok = max(0, int(args.get("input_tokens") or 0))
            cache_tok = min(in_tok, max(0, int(args.get("cached_tokens") or 0)))
            uncached_in = in_tok - cache_tok
            out_tok = max(0, int(args.get("output_tokens") or 0))

            in_rate = float(econ.get("input_usd_per_1m") or 0.0)
            cache_rate = float(econ.get("cache_read_usd_per_1m") or in_rate)
            out_rate = float(econ.get("output_usd_per_1m") or 0.0)
            wh_per_1m = float(econ.get("wh_per_1m_out") or 0.0)
            gco2e_per_1m = float(econ.get("gco2e_per_1m_out") or 0.0)

            usd = (uncached_in * in_rate + cache_tok * cache_rate + out_tok * out_rate) / 1_000_000.0
            est_wh = (out_tok / 1_000_000.0) * wh_per_1m
            est_gco2e = (out_tok / 1_000_000.0) * gco2e_per_1m
            return {
                "ok": True,
                "model_id": mid,
                "uncached_input_tokens": uncached_in,
                "cached_input_tokens": cache_tok,
                "output_tokens": out_tok,
                "estimated_usd": round(usd, 6),
                "estimated_output_wh": round(est_wh, 6),
                "estimated_output_gco2e": round(est_gco2e, 6),
                "economics": econ,
                "carbon_credits_status": self.spec["privacy_and_honesty_invariants"]["carbon_credits_honesty_label"],
            }

        if tool_name == "check_engine_ranking":
            return {
                "ok": True,
                "suite": self.engine_ranking.get("suite"),
                "updated_at_utc": self.engine_ranking.get("updated_at_utc"),
                "clean_baseline_policy": self.engine_ranking.get("clean_baseline_policy"),
                "full_runs_count": self.engine_ranking.get("full_runs_count", 0),
                "partial_runs_count": self.engine_ranking.get("partial_runs_count", 0),
                "ranked_full_runs": self.engine_ranking.get("ranked_full_runs", []),
                "in_progress_partial_runs": self.engine_ranking.get("in_progress_partial_runs", []),
            }

        if tool_name == "check_resilience_policy":
            return {
                "ok": True,
                "schema_version": self.resilience_policy.get("schema_version"),
                "priority_lanes": [l["lane"] for l in self.resilience_policy.get("priority_lanes", [])],
                "circuit_breaker": self.resilience_policy.get("circuit_breaker"),
                "trust_tiers": self.resilience_policy.get("trust_tiers"),
                "auto_rollback": self.resilience_policy.get("auto_rollback"),
            }

        if tool_name == "check_carbon_policy":
            region = str(args.get("region") or "").strip().upper()
            regions = self.grid_factors.get("regional_grid_gco2e_per_kwh") or {}
            status = self.grid_factors.get("status") or self.spec["privacy_and_honesty_invariants"]["carbon_credits_honesty_label"]
            if region:
                return {
                    "ok": region in regions,
                    "region": region,
                    "factor": regions.get(region),
                    "pue_overhead": self.grid_factors.get("pue_overhead"),
                    "retirement_multiplier": self.grid_factors.get("retirement_multiplier"),
                    "verified_removal_usd_per_tonne_co2e": self.grid_factors.get("verified_removal_usd_per_tonne_co2e"),
                    "status": status,
                    "zero_crypto_tokens": True,
                }
            return {
                "ok": True,
                "pue_overhead": self.grid_factors.get("pue_overhead"),
                "retirement_multiplier": self.grid_factors.get("retirement_multiplier"),
                "verified_removal_usd_per_tonne_co2e": self.grid_factors.get("verified_removal_usd_per_tonne_co2e"),
                "regions": regions,
                "status": status,
                "zero_crypto_tokens": True,
            }

        if tool_name == "delegate_to_jerry_ops":
            if bot_hop >= self._max_bot_hops:
                return {
                    "ok": False,
                    "error": f"Delegation blocked: max_bot_hops ({self._max_bot_hops}) reached.",
                    "delegated": False,
                }
            query = sanitize_for_log(str(args.get("query") or "").strip())
            if not query:
                return {"ok": False, "error": "Empty ops query for Jerry."}
            return {
                "ok": True,
                "delegated": True,
                "target_coworker": "wa-jerry",
                "next_bot_hop": bot_hop + 1,
                "allowed_read_endpoints": [
                    "/admin/api/token-farm/overview",
                    "/admin/api/token-farm/leases",
                    "/admin/api/token-farm/arbitrage",
                ],
                "sanitized_query": query,
            }

        return {"ok": False, "error": f"Unhandled tool: {tool_name}"}

    def _propose_fleet_action(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip()
        if action not in self._signature_required_actions:
            return {
                "ok": False,
                "executed": False,
                "error": f"Unsupported fleet action {action!r}; allowed: {sorted(self._signature_required_actions)}",
            }
        rationale = sanitize_for_log(str(args.get("rationale") or "").strip())
        params = args.get("params") if isinstance(args.get("params"), dict) else {}
        return {
            "ok": True,
            "executed": False,
            "status": "signature_required",
            "requires_webauthn_passkey": True,
            "proposal_endpoint": self.spec["channels"]["whatsapp_bridge"]["chief_of_staff_proposal_endpoint"],
            "proposal": {
                "action": action,
                "params": params,
                "rationale": rationale,
            },
        }

    def build_chat_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        session: SessionState | None = None,
        candidate: CandidateDecision | None = None,
        explicit_model: str | None = None,
        include_tools: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build an OpenAI-compatible payload wired to Thesis 1 cache-aware session routing."""
        route_meta: dict[str, Any] = {"mode": "explicit"}
        if explicit_model:
            chosen_model = explicit_model
        else:
            st = session or SessionState(session_id="alex-agent-ephemeral", pinned_model=None, context_tokens=0)
            cand = candidate or CandidateDecision(
                proposed_model=self.spec["inference"]["default_model"],
                confidence=0.95,
                expected_gain_usd=0.0,
                target_prefill_usd_per_1m=0.156,
                target_prefill_wh_per_1m=35.0,
            )
            outcome = choose_route(st, cand)
            chosen_model = outcome.chosen_model
            route_meta = {
                "mode": "thesis_1_hysteresis",
                "chosen_model": outcome.chosen_model,
                "session_pinned_hit": outcome.session_pinned_hit,
                "switched_model": outcome.switched_model,
                "estimated_prefill_tokens_saved": outcome.estimated_prefill_tokens_saved,
                "estimated_wh_saved": round(outcome.estimated_wh_saved, 4),
                "reason": outcome.reason,
                "sidecar_primitives": list(outcome.sidecar_primitives),
            }

        full_messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        full_messages.extend(messages)
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": full_messages,
            "temperature": 0.2,
        }
        if include_tools:
            payload["tools"] = self.openai_tools_schema()
        return payload, route_meta

    def ask_live(
        self,
        prompt: str,
        *,
        api_key: str,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Run one read-only completion turn against https://llm.automagik.si/v1."""
        endpoint = (base_url or self.spec["inference"]["base_url"]).rstrip("/") + "/chat/completions"
        payload, route_meta = self.build_chat_payload(
            [{"role": "user", "content": prompt}],
            explicit_model=model or self.spec["inference"]["default_model"],
            include_tools=False,
        )
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return {"route": route_meta, "response": body}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--show-tools", action="store_true", help="Print OpenAI tools schema JSON")
    ap.add_argument("--tool", help="Run a single grounded tool by name")
    ap.add_argument("--args-json", default="{}", help="JSON object passed to --tool")
    ap.add_argument("--live-ask", help="Send a read-only live turn via ALEX_API_KEY")
    ap.add_argument("--model", default=None, help="Optional model override for --live-ask")
    args = ap.parse_args()

    rt = AlexAgentRuntime()
    if args.show_tools:
        print(json.dumps(rt.openai_tools_schema(), indent=2))
        return 0
    if args.tool:
        res = rt.dispatch_tool(args.tool, json.loads(args.args_json))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    if args.live_ask:
        key = os.environ.get("ALEX_API_KEY") or os.environ.get("AUTOMAGIK_LLM_API_KEY")
        if not key:
            raise SystemExit("Set ALEX_API_KEY (or run `alex login`) to use --live-ask.")
        out = rt.ask_live(args.live_ask, api_key=key, model=args.model)
        choice = (out["response"].get("choices") or [{}])[0]
        print((choice.get("message") or {}).get("content") or "")
        return 0

    print(
        f"AlexAgentRuntime ready: {len(rt.model_cards.get('cards', []))} public cards, "
        f"{len(rt.openai_tools_schema())} tools, max_bot_hops={rt._max_bot_hops}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
