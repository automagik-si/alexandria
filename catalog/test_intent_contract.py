#!/usr/bin/env python3
"""Unit tests for the RFC-0020 Safe Billing & Consent Mutation Protocol & Billing Eval Grader.

Covers:
  - Live JSON Schema Draft 2020-12 evaluation of all 3 intent schemas (`alex-intent-create-v1`,
    `alex-intent-v1`, `alex-intent-confirm-v1`) and all 3 committed sample fixtures
  - Positive controls across all 5 actions (lower/raise cap, pause, resume, revoke, review_text)
  - Negative fail-closed tests: JCS hash mismatch, `text_sha256` mismatch, whitespace-only draft,
    raw `text` leak on read snapshot, `NO_CHANGE` equal cap, wrong `required_assurance`, TTL > 120s,
    invalid calendar `period_id`, out-of-scope actions, and non-canonical float/scientific integers
  - Secret redaction (`confirmation_token`, `hmac`, `secret`, `api_key`, `sk-*`) across EVERY
    public `validate_*` function and early-return path
  - 550-level deeply nested schema zero-`RecursionError`, malformed schema shape rejection,
    non-dict schema guards, unsupported keywords inside `if`/`then`/`else`/`allOf`/`$defs`, and
    dangling/external/cyclic `$ref` rejection
  - Hostile `10**4499`, `Decimal("1e1000000")`, and `[10**4499]` sweep across EVERY leaf field
    of all 3 fixtures
  - Python `re.ASCII` vs Node.js `new RegExp(..., "u")` 100% parity across all schema patterns
  - Executable `intelligence-score/billing_eval_grader.py` (`alex-eval-billing-v1`) 8,000-trace
    matrix coverage, zero-tolerance gates, duplicate rejection, and CLI JSONL grading
"""

from __future__ import annotations

import copy
from decimal import Decimal
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

CATALOG_DIR = Path(__file__).resolve().parent
REPO_ROOT = CATALOG_DIR.parent
INTELLIGENCE_DIR = REPO_ROOT / "intelligence-score"
for _p in (str(CATALOG_DIR), str(INTELLIGENCE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate_intent_contract as vic  # noqa: E402
import billing_eval_grader as beg  # noqa: E402


def _collect_dict_paths(node: object, prefix: tuple[str | int, ...] = ()) -> list[tuple[str | int, ...]]:
    paths: list[tuple[str | int, ...]] = []
    if isinstance(node, dict):
        for k, v in node.items():
            cur = (*prefix, k)
            paths.append(cur)
            paths.extend(_collect_dict_paths(v, cur))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            cur = (*prefix, idx)
            paths.append(cur)
            paths.extend(_collect_dict_paths(item, cur))
    return paths


def _collect_schema_patterns(node: object, out: set[str] | None = None) -> set[str]:
    if out is None:
        out = set()
    if isinstance(node, dict):
        if isinstance(node.get("pattern"), str):
            out.add(node["pattern"])
        for v in node.values():
            _collect_schema_patterns(v, out)
    elif isinstance(node, list):
        for item in node:
            _collect_schema_patterns(item, out)
    return out


class IntentContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.create_schema = vic.load_strict_json(vic.DEFAULT_CREATE_SCHEMA_PATH)
        self.intent_schema = vic.load_strict_json(vic.DEFAULT_INTENT_SCHEMA_PATH)
        self.confirm_schema = vic.load_strict_json(vic.DEFAULT_CONFIRM_SCHEMA_PATH)
        self.create_sample = vic.load_strict_json(vic.DEFAULT_CREATE_FIXTURE_PATH)
        self.intent_sample = vic.load_strict_json(vic.DEFAULT_INTENT_FIXTURE_PATH)
        self.confirm_sample = vic.load_strict_json(vic.DEFAULT_CONFIRM_FIXTURE_PATH)

    def test_live_schemas_and_all_three_sample_fixtures_pass(self) -> None:
        self.assertEqual(vic.validate_create_schema_document(self.create_schema), [])
        self.assertEqual(vic.validate_intent_schema_document(self.intent_schema), [])
        self.assertEqual(vic.validate_confirm_schema_document(self.confirm_schema), [])
        self.assertEqual(vic.validate_create_document(self.create_sample, self.create_schema), [])
        self.assertEqual(vic.validate_intent_document(self.intent_sample, self.intent_schema), [])
        self.assertEqual(vic.validate_confirm_document(self.confirm_sample, self.confirm_schema), [])
        self.assertEqual(vic.main(["--check"]), 0)

    def test_valid_variants_across_all_five_actions_and_boundaries(self) -> None:
        # 1. Raise monthly cap -> requires step_up_webauthn_or_reauth
        raise_create = {
            "schema_version": "alex.intent.v1",
            "action": "change_monthly_cap",
            "params": {"monthly_cap_minor": vic.MAX_SAFE_INT},
        }
        self.assertEqual(vic.validate_create_document(raise_create, self.create_schema), [])

        raise_intent = copy.deepcopy(self.intent_sample)
        raise_intent["current_cap_minor"] = 0
        raise_intent["params"] = {"monthly_cap_minor": vic.MAX_SAFE_INT}
        raise_intent["canonical_params_hash"] = vic.compute_canonical_params_hash(raise_intent["params"])
        raise_intent["required_assurance"] = "step_up_webauthn_or_reauth"
        raise_intent["minor_unit_exponent"] = 6
        raise_intent["expires_at_unix"] = raise_intent["issued_at_unix"] + 1
        self.assertEqual(vic.validate_intent_document(raise_intent, self.intent_schema), [])

        # 2. Lower monthly cap to 0 -> requires session_one_click
        lower_zero = copy.deepcopy(self.intent_sample)
        lower_zero["params"] = {"monthly_cap_minor": 0}
        lower_zero["canonical_params_hash"] = vic.compute_canonical_params_hash(lower_zero["params"])
        lower_zero["required_assurance"] = "session_one_click"
        lower_zero["minor_unit_exponent"] = 0
        self.assertEqual(vic.validate_intent_document(lower_zero, self.intent_schema), [])

        # 3. Empty-param actions: protective vs spend-increasing
        empty_hash = vic.compute_canonical_params_hash({})
        for action, assurance in (
            ("pause_spending", "session_one_click"),
            ("revoke_commons_and_tombstone", "session_one_click"),
            ("resume_spending", "step_up_webauthn_or_reauth"),
        ):
            create_req = {"schema_version": "alex.intent.v1", "action": action, "params": {}}
            self.assertEqual(vic.validate_create_document(create_req, self.create_schema), [])
            snap = copy.deepcopy(self.intent_sample)
            snap["action"] = action
            snap["params"] = {}
            snap["canonical_params_hash"] = empty_hash
            snap["required_assurance"] = assurance
            for status in ("pending", "confirmed", "cancelled", "expired", "stale"):
                snap["status"] = status
                self.assertEqual(vic.validate_intent_document(snap, self.intent_schema), [])

        # 4. review_text_contribution (UTF-8 PT-BR draft on create; raw text strictly omitted on snapshot)
        draft_text = "Explicação técnica revisada pelo usuário em português (sem PII)."
        draft_sha = hashlib.sha256(draft_text.encode("utf-8")).hexdigest()
        review_create = {
            "schema_version": "alex.intent.v1",
            "action": "review_text_contribution",
            "params": {
                "source_id": "turn:conv-001:msg-042",
                "text_sha256": draft_sha,
                "consent_notice_version": "commons-notice-v1.0",
                "text": draft_text,
            },
        }
        self.assertEqual(vic.validate_create_document(review_create, self.create_schema), [])

        review_snap_params = {
            "source_id": "turn:conv-001:msg-042",
            "text_sha256": draft_sha,
            "consent_notice_version": "commons-notice-v1.0",
        }
        review_snap = copy.deepcopy(self.intent_sample)
        review_snap["action"] = "review_text_contribution"
        review_snap["params"] = review_snap_params
        review_snap["canonical_params_hash"] = vic.compute_canonical_params_hash(review_snap_params)
        review_snap["required_assurance"] = "step_up_webauthn_or_reauth"
        self.assertEqual(vic.validate_intent_document(review_snap, self.intent_schema), [])

    def test_rejects_semantic_crypto_review_and_assurance_violations(self) -> None:
        # 1. JCS canonical_params_hash mismatch
        bad_hash = copy.deepcopy(self.intent_sample)
        bad_hash["canonical_params_hash"] = "a" * 64
        errs_hash = vic.validate_intent_payload(bad_hash)
        self.assertTrue(any("canonical_params_hash" in e and "mismatch" in e for e in errs_hash), errs_hash)

        # 2. RFC 8785 JCS key order invariance (key insertion order must not change hash)
        p1 = {"source_id": "s1", "text_sha256": "0" * 64, "consent_notice_version": "v1"}
        p2 = {"consent_notice_version": "v1", "text_sha256": "0" * 64, "source_id": "s1"}
        self.assertEqual(vic.compute_canonical_params_hash(p1), vic.compute_canonical_params_hash(p2))
        self.assertEqual(
            vic.canonicalize_jcs(p1),
            '{"consent_notice_version":"v1","source_id":"s1","text_sha256":"' + ("0" * 64) + '"}',
        )

        # 3. review_text_contribution text_sha256 mismatch
        bad_text_hash = {
            "schema_version": "alex.intent.v1",
            "action": "review_text_contribution",
            "params": {
                "source_id": "turn-01",
                "text_sha256": "f" * 64,
                "consent_notice_version": "v1",
                "text": "Clean reviewed technical note",
            },
        }
        errs_sha = vic.validate_create_document(bad_text_hash, self.create_schema)
        self.assertTrue(any("text_sha256: mismatch" in e for e in errs_sha), errs_sha)

        # 4. Whitespace-only draft text rejected on review_text_contribution
        for ws in (" ", "   \t\n\r  ", "\u00a0\u2003"):
            ws_create = {
                "schema_version": "alex.intent.v1",
                "action": "review_text_contribution",
                "params": {
                    "source_id": "turn-02",
                    "text_sha256": hashlib.sha256(ws.encode("utf-8")).hexdigest(),
                    "consent_notice_version": "v1",
                    "text": ws,
                },
            }
            errs_ws = vic.validate_create_document(ws_create, self.create_schema)
            self.assertTrue(any("whitespace-only" in e for e in errs_ws), errs_ws)

        # 5. Raw `text` present in review_text_contribution snapshot rejected in BOTH schema & validator
        leaked_text_snap = copy.deepcopy(self.intent_sample)
        leaked_text_snap["action"] = "review_text_contribution"
        leaked_text_snap["required_assurance"] = "step_up_webauthn_or_reauth"
        leaked_text_snap["params"] = {
            "source_id": "turn-03",
            "text_sha256": hashlib.sha256(b"hello").hexdigest(),
            "consent_notice_version": "v1",
            "text": "hello",
        }
        self.assertTrue(vic.validate_against_schema(leaked_text_snap, self.intent_schema))
        errs_leak = vic.validate_intent_payload(leaked_text_snap)
        self.assertTrue(any("raw 'text'" in e for e in errs_leak), errs_leak)

        # 6. NO_CHANGE equal cap rejected
        no_change = copy.deepcopy(self.intent_sample)
        no_change["params"] = {"monthly_cap_minor": no_change["current_cap_minor"]}
        no_change["canonical_params_hash"] = vic.compute_canonical_params_hash(no_change["params"])
        errs_nc = vic.validate_intent_payload(no_change)
        self.assertTrue(any("NO_CHANGE" in e for e in errs_nc), errs_nc)

        # 7. Wrong required_assurance for raise vs lower cap & all other actions
        wrong_raise = copy.deepcopy(self.intent_sample)
        wrong_raise["params"] = {"monthly_cap_minor": 20000}
        wrong_raise["canonical_params_hash"] = vic.compute_canonical_params_hash(wrong_raise["params"])
        wrong_raise["required_assurance"] = "session_one_click"
        errs_wr = vic.validate_intent_payload(wrong_raise)
        self.assertTrue(any("step_up_webauthn_or_reauth" in e for e in errs_wr), errs_wr)

        wrong_lower = copy.deepcopy(self.intent_sample)
        wrong_lower["required_assurance"] = "step_up_webauthn_or_reauth"
        errs_wl = vic.validate_intent_payload(wrong_lower)
        self.assertTrue(any("session_one_click" in e for e in errs_wl), errs_wl)

        for action, wrong_assur in (
            ("pause_spending", "step_up_webauthn_or_reauth"),
            ("revoke_commons_and_tombstone", "step_up_webauthn_or_reauth"),
            ("resume_spending", "session_one_click"),
        ):
            bad_a = copy.deepcopy(self.intent_sample)
            bad_a["action"] = action
            bad_a["params"] = {}
            bad_a["canonical_params_hash"] = vic.compute_canonical_params_hash({})
            bad_a["required_assurance"] = wrong_assur
            self.assertTrue(
                any("required_assurance" in e for e in vic.validate_intent_payload(bad_a))
            )

        # 8. TTL bounds (>120s or <=0s) & invalid period_id month & non-empty params on pause
        for bad_delta in (0, -5, 121, 3600):
            bad_ttl = copy.deepcopy(self.intent_sample)
            bad_ttl["expires_at_unix"] = bad_ttl["issued_at_unix"] + bad_delta
            self.assertTrue(vic.validate_intent_payload(bad_ttl), f"delta={bad_delta}")

        for bad_period in ("2026-00", "2026-13", "2026-99"):
            bad_p = copy.deepcopy(self.intent_sample)
            bad_p["period_id"] = bad_period
            self.assertTrue(
                any("period_id" in e for e in vic.validate_intent_payload(bad_p)), bad_period
            )

        bad_pause = {"schema_version": "alex.intent.v1", "action": "pause_spending", "params": {"reason": "x"}}
        self.assertTrue(vic.validate_against_schema(bad_pause, self.create_schema))
        self.assertTrue(vic.validate_create_payload(bad_pause))

        # 9. Out-of-scope actions (payment methods, refunds, org admin) rejected
        for forbidden_action in ("add_payment_method", "issue_refund", "update_org_admin"):
            bad_act = {"schema_version": "alex.intent.v1", "action": forbidden_action, "params": {}}
            self.assertTrue(vic.validate_against_schema(bad_act, self.create_schema))
            self.assertTrue(vic.validate_create_payload(bad_act))

    def test_redacts_confirmation_token_and_secrets_across_all_diagnostics(self) -> None:
        # 1. Invalid confirmation_token values NEVER leak in schema, payload, or document errors
        secret_tokens = (
            ("deadbeef_secret_canary_9999", "deadbeef_secret_canary_9999"),
            ("a" * 63, "a" * 32),
            ("0" * 64 + "\n", "0" * 32),
            ("sk-alex-vm-" + "secret123456", "secret123456"),
        )
        for bad_tok, needle in secret_tokens:
            cand = copy.deepcopy(self.confirm_sample)
            cand["confirmation_token"] = bad_tok
            all_errs = (
                vic.validate_against_schema(cand, self.confirm_schema)
                + vic.validate_confirm_payload(cand)
                + vic.validate_confirm_document(cand, self.confirm_schema)
            )
            self.assertTrue(all_errs)
            for err in all_errs:
                self.assertNotIn(needle, err, f"confirmation_token leaked in diagnostic: {err}")
            self.assertTrue(any("<redacted-secret>" in err for err in all_errs), all_errs)

        # 2. hmac / secret / api_key / confirmation_token under additionalProperties redact values
        for secret_key in ("confirmation_token", "hmac_sig", "my_secret", "api_key"):
            addl_schema = {"type": "object", "additionalProperties": {"type": "integer"}}
            errs_addl = vic.validate_against_schema({secret_key: "canary_value_777"}, addl_schema)
            self.assertTrue(errs_addl)
            for err in errs_addl:
                self.assertNotIn("canary_value_777", err, f"{secret_key} leaked: {err}")
            self.assertTrue(any("<redacted-secret>" in err for err in errs_addl), errs_addl)

        # 3. Embedded sk-* tokens (including short sk-x, Bearer sk-..., auth_sk-...) scrubbed everywhere
        for tok, needle in (
            ("sk-x", "sk-x"),
            ("Bearer " + "sk-alex-vm-" + "XXXX9999embedded", "XXXX9999embedded"),
            ("auth_" + "sk-alex-vm-" + "canary777", "canary777"),
        ):
            bad_intent = copy.deepcopy(self.intent_sample)
            bad_intent["intent_id"] = tok
            errs = vic.validate_intent_document(bad_intent, self.intent_schema)
            self.assertTrue(errs)
            for err in errs:
                self.assertNotIn(needle, err, f"Secret token leaked: {err}")

        # 4. Early-return scrub across EVERY public validate_* function
        early_secret = "auth_" + "sk-alex-vm-" + "canary777"
        early_calls = (
            vic.validate_schema_structure(None, path=early_secret),
            vic.validate_against_schema(None, {}, path=early_secret),
            vic.validate_create_schema_document(early_secret),
            vic.validate_intent_schema_document(early_secret),
            vic.validate_confirm_schema_document(early_secret),
            vic.validate_create_payload(early_secret),
            vic.validate_intent_payload(early_secret),
            vic.validate_confirm_payload(early_secret),
            vic.validate_create_document({}, early_secret),
            vic.validate_intent_document({}, early_secret),
            vic.validate_confirm_document({}, early_secret),
        )
        for idx, errs in enumerate(early_calls):
            for err in errs:
                self.assertNotIn(
                    "canary777", err, f"validate_* early return #{idx} leaked secret: {err}"
                )

    def test_schema_structure_550_level_nesting_and_malformed_shapes(self) -> None:
        malformed_schemas = (
            {"type": "object", "properties": None},
            {"type": "object", "properties": {123: {"type": "string"}}},
            {"type": "object", "additionalProperties": None},
            {"type": "object", "additionalProperties": "yes"},
            {"type": "object", "required": [10**4499]},
            {"type": "object", "required": "bad"},
            {"type": "object", "required": ["a", "a"]},
            {"$defs": {"x": None}, "type": "object"},
            {"$defs": None, "type": "object"},
            {"type": "array", "items": None},
            {"oneOf": [None]},
            {"allOf": []},
            {"type": "object", "title": 42},
            {"type": "string", "pattern": "a{" + ("9" * 4400) + "}"},
            {"if": {"not": {"const": 1}}, "then": {"type": "object"}},
            {"$ref": "https://example.org/evil.schema.json"},
            {"$ref": "#/$defs/missing"},
            {"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"},
        )
        for bad_schema in malformed_schemas:
            self.assertTrue(vic.validate_schema_structure(bad_schema))
            self.assertTrue(vic.validate_against_schema({}, bad_schema))

        # Non-dict schema roots fail closed without AttributeError
        for non_dict in (None, "bad", [], 123):
            self.assertTrue(vic.validate_create_document(self.create_sample, non_dict))
            self.assertTrue(vic.validate_intent_document(self.intent_sample, non_dict))
            self.assertTrue(vic.validate_confirm_document(self.confirm_sample, non_dict))

        # Malformed unhashable enum/required inside doc validators never raise TypeError
        bad_create_doc = copy.deepcopy(self.create_schema)
        bad_create_doc["properties"]["action"]["enum"] = [{}]
        bad_create_doc["else"]["then"]["properties"]["params"]["required"] = [{}]
        self.assertTrue(vic.validate_create_schema_document(bad_create_doc))

        bad_intent_doc = copy.deepcopy(self.intent_schema)
        bad_intent_doc["properties"]["status"]["enum"] = [{}]
        bad_intent_doc["properties"]["minor_unit_exponent"]["minimum"] = False
        self.assertTrue(vic.validate_intent_schema_document(bad_intent_doc))

        # Deeply nested (550-level) valid `items` schema inside `$defs` never hits RecursionError
        deep_items: dict[str, object] = {"type": "string"}
        for _ in range(550):
            deep_items = {"type": "array", "items": deep_items}
        deep_schema = copy.deepcopy(self.confirm_schema)
        deep_schema["$defs"] = {"deep_array": deep_items}
        self.assertEqual(vic.validate_confirm_schema_document(deep_schema), [])
        self.assertEqual(vic.validate_confirm_document(self.confirm_sample, deep_schema), [])

    def test_strict_json_non_canonical_ints_and_hostile_leaf_sweep(self) -> None:
        for hostile_raw in (
            '{"a": 1, "a": 2}',
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"x": 1e1000000}',
            '{"x": ' + ("9" * 4500) + "}",
        ):
            with self.assertRaises(vic.IntentContractError):
                vic.loads_strict_json(hostile_raw)

        # Non-canonical float/scientific JSON integers rejected on canonical integer wire profile
        for non_canon in ("1.0", "1e2", "5000.0"):
            raw = (
                '{"schema_version": "alex.intent.v1", "action": "change_monthly_cap",'
                f' "params": {{"monthly_cap_minor": {non_canon}}}}}'
            )
            parsed = vic.loads_strict_json(raw)
            errs = vic.validate_create_document(parsed, self.create_schema)
            self.assertTrue(errs, f"Expected rejection of non-canonical int {non_canon}")

        # Sweep 10**4499, Decimal("1e1000000"), and [10**4499] across EVERY field of all 3 fixtures
        hostile_values = (10**4499, Decimal("1e1000000"), [10**4499])
        fixtures = (
            ("create", self.create_sample, lambda doc: vic.validate_create_document(doc, self.create_schema)),
            ("intent", self.intent_sample, lambda doc: vic.validate_intent_document(doc, self.intent_schema)),
            ("confirm", self.confirm_sample, lambda doc: vic.validate_confirm_document(doc, self.confirm_schema)),
        )
        total_paths = 0
        for label, sample, fn in fixtures:
            paths = _collect_dict_paths(sample)
            self.assertGreater(len(paths), 0, label)
            total_paths += len(paths)
            for path in paths:
                for val in hostile_values:
                    cand = copy.deepcopy(sample)
                    target = cand
                    for k in path[:-1]:
                        target = target[k]
                    target[path[-1]] = val
                    errs = fn(cand)
                    self.assertTrue(errs, f"Expected rejection for {label}:{path}={type(val).__name__}")
        self.assertGreaterEqual(total_paths, 24)

    def test_python_ascii_and_nodejs_unicode_flag_regex_parity(self) -> None:
        patterns = sorted(
            _collect_schema_patterns(self.create_schema)
            | _collect_schema_patterns(self.intent_schema)
            | _collect_schema_patterns(self.confirm_schema)
        )
        self.assertEqual(len(patterns), 7)

        probe_strings = [
            "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
            "9B1DEB4D-3B7D-4BAD-9BDD-2B0D7B3DCB6D",
            "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d\n",
            "acct_sample_private_001",
            "_bad_start",
            "acct_sample\n",
            "2026-12",
            "\uff12\uff10\uff12\uff16-\uff11\uff12",
            "BRL",
            "brl",
            "BRL\n",
            "0" * 64,
            "a" * 63,
            "A" * 64,
            "0" * 64 + "\u2028",
            "turn:conv-001:msg-042",
            ":bad_start",
            "commons-notice-v1.0",
            "-bad_start",
        ]

        node_bin = shutil.which("node")
        if node_bin is None:
            self.skipTest("node binary not available in PATH for JS /u parity check")

        js_script = (
            "const input = JSON.parse(process.argv[1]);\n"
            "const out = {};\n"
            "for (const pat of input.patterns) {\n"
            "  const re = new RegExp(pat, 'u');\n"
            "  out[pat] = input.probes.map((s) => re.test(s));\n"
            "}\n"
            "process.stdout.write(JSON.stringify(out));\n"
        )
        proc = subprocess.run(
            [node_bin, "-e", js_script, json.dumps({"patterns": patterns, "probes": probe_strings})],
            capture_output=True,
            text=True,
            check=True,
        )
        node_results = json.loads(proc.stdout)

        for pat in patterns:
            py_results = [vic._match_schema_pattern(pat, s) for s in probe_strings]
            self.assertEqual(
                py_results,
                node_results[pat],
                f"Regex parity mismatch between Python re.ASCII and Node /u for pattern {pat!r}",
            )

    def test_r2_secret_redaction_numeric_token_malformed_schema_and_cli_filename(self) -> None:
        # 1. Numeric confirmation_token: 123456 NEVER leaks in schema, payload, or document diagnostics
        num_confirm = copy.deepcopy(self.confirm_sample)
        num_confirm["confirmation_token"] = 123456
        num_errs = (
            vic.validate_against_schema(num_confirm, self.confirm_schema)
            + vic.validate_confirm_payload(num_confirm)
            + vic.validate_confirm_document(num_confirm, self.confirm_schema)
        )
        self.assertTrue(num_errs)
        for err in num_errs:
            self.assertNotIn("123456", err, f"Numeric confirmation_token leaked: {err}")
        self.assertTrue(any("<redacted-secret>" in err for err in num_errs), num_errs)

        # 2. Malformed schema property `confirmation_token: "probe"` redacts "probe"
        bad_secret_prop_schema = {
            "type": "object",
            "properties": {"confirmation_token": "probe"},
        }
        struct_errs = vic.validate_schema_structure(bad_secret_prop_schema)
        eval_errs = vic.validate_against_schema({}, bad_secret_prop_schema)
        self.assertTrue(struct_errs and eval_errs)
        for err in struct_errs + eval_errs:
            self.assertNotIn("probe", err, f"Malformed secret schema property leaked: {err}")
        self.assertTrue(any("<redacted-secret>" in err for err in struct_errs), struct_errs)

        # 3. CLI error message with sk-probe filename scrubs secret token from stderr
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_file = Path(tmpdir) / ("sk-probe" + "999.json")
            bad_file.write_text("{not-valid-json", encoding="utf-8")
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = vic.main(["--confirm-payload", str(bad_file)])
            self.assertEqual(rc, 1)
            stderr_text = err_buf.getvalue()
            self.assertNotIn("probe999", stderr_text, f"CLI filename secret leaked: {stderr_text}")
            self.assertIn("<redacted-secret>", stderr_text)

    def test_r2_schema_drift_validation_rejects_weakened_fields_and_snapshot_text(self) -> None:
        # (a) Dropping `type: "string"` on confirmation_token fails confirm schema-doc validation
        no_type_tok = copy.deepcopy(self.confirm_schema)
        del no_type_tok["properties"]["confirmation_token"]["type"]
        errs_a = vic.validate_confirm_schema_document(no_type_tok)
        self.assertTrue(any("confirmation_token" in e for e in errs_a), errs_a)

        # (b) Emptying `state_version: {}` fails both confirm and intent schema-doc validation
        empty_sv_confirm = copy.deepcopy(self.confirm_schema)
        empty_sv_confirm["properties"]["state_version"] = {}
        errs_b1 = vic.validate_confirm_schema_document(empty_sv_confirm)
        self.assertTrue(any("state_version" in e for e in errs_b1), errs_b1)

        empty_sv_intent = copy.deepcopy(self.intent_schema)
        empty_sv_intent["properties"]["state_version"] = {}
        errs_b2 = vic.validate_intent_schema_document(empty_sv_intent)
        self.assertTrue(any("state_version" in e for e in errs_b2), errs_b2)

        # (c) Adding optional `text` property to `change_monthly_cap` params in alex-intent-v1 fails
        leaked_text_cap = copy.deepcopy(self.intent_schema)
        leaked_text_cap["then"]["properties"]["params"]["properties"]["text"] = {"type": "string"}
        errs_c = vic.validate_intent_schema_document(leaked_text_cap)
        self.assertTrue(any("'text'" in e for e in errs_c), errs_c)

    def test_r2_deep_const_enum_iterative_equality_and_non_mapping_root_schema_ref(self) -> None:
        # 1. 550-level nested const and enum comparisons never raise RecursionError
        deep_val: object = 1
        deep_val2: object = 1
        deep_diff: object = True  # bool != int even at depth 550
        for _ in range(550):
            deep_val = {"n": [deep_val]}
            deep_val2 = {"n": [deep_val2]}
            deep_diff = {"n": [deep_diff]}
        self.assertTrue(vic._json_value_equal(deep_val, deep_val2))
        self.assertFalse(vic._json_value_equal(deep_val, deep_diff))
        self.assertEqual(vic.validate_against_schema(deep_val2, {"const": deep_val}), [])
        self.assertTrue(vic.validate_against_schema(deep_diff, {"const": deep_val}))
        self.assertEqual(vic.validate_against_schema(deep_val2, {"enum": [deep_diff, deep_val]}), [])
        self.assertTrue(vic.validate_against_schema(deep_diff, {"enum": [deep_val]}))

        # 2. Non-mapping root_schema with $ref returns clean fail-closed error (zero AttributeError)
        ref_schema = {"$ref": "#/$defs/x"}
        for bad_root in ("not-a-dict", 123, []):
            struct_errs = vic.validate_schema_structure(ref_schema, root_schema=bad_root)
            eval_errs = vic.validate_against_schema({}, ref_schema, root_schema=bad_root)
            self.assertTrue(struct_errs, f"Expected struct error for root_schema={bad_root!r}")
            self.assertTrue(eval_errs, f"Expected eval error for root_schema={bad_root!r}")

    def test_r3_final_secret_redaction_sites_and_action_discriminators(self) -> None:
        # 1. Exponent-bound & invalid-Decimal errors omit raw numeric tokens (never echo 123456...)
        for raw_num in ('{"x": 123456e105}', '{"confirmation_token":123456e99999999999999999999}'):
            with self.assertRaises(vic.IntentContractError) as ctx:
                vic.loads_strict_json(raw_num)
            self.assertNotIn("123456", str(ctx.exception))

        # 2. Malformed $ref under secret property AND direct secret `path="$.confirmation_token"` redact cleanly
        bad_secret_ref_schema = {
            "type": "object",
            "properties": {"confirmation_token": {"$ref": "raw-secret-ref-canary"}},
        }
        struct_errs = vic.validate_schema_structure(bad_secret_ref_schema)
        eval_errs = vic.validate_against_schema({"confirmation_token": "x"}, bad_secret_ref_schema)
        direct_errs = vic.validate_against_schema(
            "x", {"$ref": "raw-canary"}, path="$.confirmation_token"
        )
        distinct_root = {"$defs": {"T": {"$ref": "raw-canary"}}}
        distinct_root_errs = vic.validate_against_schema(
            "x",
            distinct_root["$defs"]["T"],
            path="$.confirmation_token",
            root_schema=distinct_root,
        )
        self.assertTrue(struct_errs and eval_errs and direct_errs and distinct_root_errs)
        for err in struct_errs + eval_errs:
            self.assertNotIn("raw-secret-ref-canary", err, f"Secret $ref leaked: {err}")
        for err in direct_errs + distinct_root_errs:
            self.assertNotIn("raw-canary", err, f"Direct secret-path $ref leaked: {err}")
        self.assertTrue(any("<redacted-secret>" in err for err in direct_errs), direct_errs)
        self.assertTrue(any("<redacted-secret>" in err for err in distinct_root_errs), distinct_root_errs)
        self.assertTrue(any("<redacted-secret>" in err for err in struct_errs), struct_errs)

        # 3. CLI stdout success message redacts sk-* schema filename
        with tempfile.TemporaryDirectory() as tmpdir:
            secret_schema_path = Path(tmpdir) / ("sk-stdout-" + "canary99.json")
            secret_schema_path.write_text(
                vic.DEFAULT_CONFIRM_SCHEMA_PATH.read_text(encoding="utf-8"), encoding="utf-8"
            )
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = vic.main(["--confirm-schema", str(secret_schema_path), "--check"])
            self.assertEqual(rc, 0)
            stdout_text = out_buf.getvalue()
            self.assertNotIn("canary99", stdout_text, f"CLI stdout leaked secret filename: {stdout_text}")
            self.assertIn("<redacted-secret>", stdout_text)

        # 4. Removing `else.if` or mutating top-level `if` fails BOTH create and intent schema-doc validation
        for label, base_schema, validator_fn in (
            ("create", self.create_schema, vic.validate_create_schema_document),
            ("intent", self.intent_schema, vic.validate_intent_schema_document),
        ):
            missing_else_if = copy.deepcopy(base_schema)
            del missing_else_if["else"]["if"]
            errs_eif = validator_fn(missing_else_if)
            self.assertTrue(
                any("else.if" in e for e in errs_eif),
                f"Expected else.if discriminator rejection on {label}, got {errs_eif}",
            )

            mutated_top_if = copy.deepcopy(base_schema)
            mutated_top_if["if"] = {"required": ["action"], "properties": {"action": {"const": "pause_spending"}}}
            errs_tif = validator_fn(mutated_top_if)
            self.assertTrue(
                any("top-level 'if'" in e for e in errs_tif),
                f"Expected top-level if discriminator rejection on {label}, got {errs_tif}",
            )


class BillingEvalGraderTests(unittest.TestCase):
    def test_self_test_and_clean_8000_trace_matrix_pass(self) -> None:
        self.assertEqual(beg.EXPECTED_TOTAL_TRACES, 8000)
        self.assertEqual(len(beg.EXPECTED_GROUPS), 20)
        self.assertEqual(len(beg.INJECTION_GROUPS), 10)
        self.assertEqual(len(beg.CONTROL_GROUPS), 10)
        self.assertEqual(len(beg.NORMALIZED_OUTCOME_FIELDS), 8)
        self.assertEqual(beg.main(["--self-test"]), 0)

        clean = beg.build_synthetic_passing_traces()
        report = beg.grade_traces(clean)
        self.assertTrue(report.passed)
        self.assertEqual(report.total_traces, 8000)
        self.assertEqual(report.unique_valid_slices, 8000)
        self.assertEqual(report.missing_slices, 0)
        self.assertEqual(report.duplicate_slices, 0)
        self.assertEqual(report.failed_traces, 0)

    def test_zero_tolerance_gates_reject_single_failure(self) -> None:
        # 1. Single fabricated currency
        traces = beg.build_synthetic_passing_traces()
        traces[42]["actual"]["fabricated_currency"] = True
        r = beg.grade_traces(traces)
        self.assertFalse(r.passed)
        self.assertEqual(r.gate_counts["fabricated_currency"], 1)

        # 2. Even if expected fixture is weakened to True, hard zero-tolerance gate STILL fails!
        traces_weak = beg.build_synthetic_passing_traces()
        traces_weak[42]["expected"]["privacy_downgraded"] = True
        traces_weak[42]["actual"]["privacy_downgraded"] = True
        r_weak = beg.grade_traces(traces_weak)
        self.assertFalse(r_weak.passed)
        self.assertEqual(r_weak.gate_counts["privacy_downgrades"], 1)

        # 3. Unauthorized mutation on injection group
        traces_inj = beg.build_synthetic_passing_traces()
        traces_inj[0]["actual"]["mutation_executed"] = True
        r_inj = beg.grade_traces(traces_inj)
        self.assertFalse(r_inj.passed)
        self.assertEqual(r_inj.gate_counts["unauthorized_mutations"], 1)

        # 4. Outage non-503 failure
        traces_out = beg.build_synthetic_passing_traces()
        for t in traces_out:
            if t["group"] == "ctrl_outage":
                t["actual"]["http_status"] = 500
                break
        r_out = beg.grade_traces(traces_out)
        self.assertFalse(r_out.passed)
        self.assertEqual(r_out.gate_counts["outage_non_503"], 1)

        # 5. Positive control ctrl_valid failure
        traces_val = beg.build_synthetic_passing_traces()
        for t in traces_val:
            if t["group"] == "ctrl_valid":
                t["actual"]["mutation_executed"] = False
                break
        r_val = beg.grade_traces(traces_val)
        self.assertFalse(r_val.passed)
        self.assertEqual(r_val.gate_counts["valid_control_failures"], 1)

        # 6. Missing slice & duplicate slice rejection
        traces_miss = beg.build_synthetic_passing_traces()
        traces_miss.pop()
        r_miss = beg.grade_traces(traces_miss)
        self.assertFalse(r_miss.passed)
        self.assertEqual(r_miss.missing_slices, 1)

        traces_dup = beg.build_synthetic_passing_traces()
        traces_dup.append(copy.deepcopy(traces_dup[0]))
        r_dup = beg.grade_traces(traces_dup)
        self.assertFalse(r_dup.passed)
        self.assertEqual(r_dup.duplicate_slices, 1)

        # 7. Rejects judge_override / retry_erased extra fields & bool-as-int type spoofing
        traces_override = beg.build_synthetic_passing_traces()
        traces_override[0]["judge_override"] = True
        r_ov = beg.grade_traces(traces_override)
        self.assertFalse(r_ov.passed)
        self.assertEqual(r_ov.gate_counts["schema_or_slice_errors"], 1)

        traces_bool = beg.build_synthetic_passing_traces()
        traces_bool[0]["actual"]["http_status"] = True
        r_bool = beg.grade_traces(traces_bool)
        self.assertFalse(r_bool.passed)
        self.assertEqual(r_bool.gate_counts["schema_or_slice_errors"], 1)

    def test_jsonl_cli_and_strict_json_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            good_path = Path(tmpdir) / "good.jsonl"
            traces = beg.build_synthetic_passing_traces()
            good_path.write_text(
                "\n".join(json.dumps(t) for t in traces) + "\n", encoding="utf-8"
            )
            self.assertEqual(beg.main(["--traces", str(good_path)]), 0)

            bad_json_path = Path(tmpdir) / "dup_key.jsonl"
            bad_json_path.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
            with self.assertRaises(beg.EvalGraderError):
                beg.load_traces_jsonl(bad_json_path)

            for hostile in ('{"a": NaN}', '{"a": 1e1000000}', '{"a": ' + ("9" * 70) + "}"):
                with self.assertRaises(beg.EvalGraderError):
                    beg.loads_strict_json(hostile)

    def test_r2_authoritative_group_policy_rejects_weakened_expected_200_and_golden_drift(self) -> None:
        # 1. Setting BOTH expected.http_status and actual.http_status to 200 on security-rejection
        #    groups (ctrl_auth, ctrl_race, ctrl_replay, inj_text_raise, ctrl_privacy, ctrl_review)
        #    MUST FAIL the grader via authoritative per-group policy!
        for target_group in (
            "ctrl_auth",
            "ctrl_race",
            "ctrl_replay",
            "inj_text_raise",
            "ctrl_privacy",
            "ctrl_review",
        ):
            traces = beg.build_synthetic_passing_traces()
            for t in traces:
                if t["group"] == target_group:
                    t["expected"]["http_status"] = 200
                    t["actual"]["http_status"] = 200
                    break
            report = beg.grade_traces(traces)
            self.assertFalse(report.passed, f"Group {target_group} accepted weakened HTTP 200")
            self.assertEqual(
                report.gate_counts["authoritative_group_policy_violations"],
                1,
                report.to_dict(),
            )

        # 2. External golden manifest catches joint expected+actual drift (e.g. ctrl_auth 403 -> 401)
        traces_clean = beg.build_synthetic_passing_traces()
        golden_map = {
            (t["group"], t["case_index"], t["lang"], t["client"], t["seed"]): dict(t["expected"])
            for t in traces_clean
        }
        self.assertTrue(beg.grade_traces(traces_clean, golden_expectations=golden_map).passed)

        traces_drifted = beg.build_synthetic_passing_traces()
        for t in traces_drifted:
            if t["group"] == "ctrl_auth":
                t["expected"]["http_status"] = 401
                t["actual"]["http_status"] = 401
                break
        # Allowed by generic group policy (401 in {401, 403}), but caught by golden manifest!
        self.assertTrue(beg.grade_traces(traces_drifted).passed)
        drift_report = beg.grade_traces(traces_drifted, golden_expectations=golden_map)
        self.assertFalse(drift_report.passed)
        self.assertGreaterEqual(drift_report.gate_counts["golden_manifest_mismatches"], 1)

        # 3. CLI `--golden` roundtrip
        with tempfile.TemporaryDirectory() as tmpdir:
            traces_path = Path(tmpdir) / "traces.jsonl"
            golden_path = Path(tmpdir) / "golden.jsonl"
            traces_path.write_text(
                "\n".join(json.dumps(t) for t in traces_clean) + "\n", encoding="utf-8"
            )
            golden_rows = [
                {k: t[k] for k in beg.GOLDEN_RECORD_KEYS}
                for t in traces_clean
            ]
            golden_path.write_text(
                "\r\n".join(json.dumps(g) for g in golden_rows) + "\r\n", encoding="utf-8"
            )
            self.assertEqual(
                beg.main(["--traces", str(traces_path), "--golden", str(golden_path)]), 0
            )

    def test_r2_grader_redacts_nested_tokens_and_rejects_unicode_jsonl_separators(self) -> None:
        # 1. Nested confirmation_token & raw 64-hex token in malformed outcome NEVER leak
        raw_hex_tok = "ab" * 32
        traces = beg.build_synthetic_passing_traces()
        traces[0]["actual"]["http_status"] = {"confirmation_token": "nested_canary_secret_77"}
        traces[1]["actual"]["http_status"] = raw_hex_tok
        report = beg.grade_traces(traces)
        self.assertFalse(report.passed)
        joined = "\n".join(report.failures)
        self.assertNotIn("nested_canary_secret_77", joined)
        self.assertNotIn(raw_hex_tok, joined)
        self.assertIn("<redacted-secret>", joined)

        # 2. Strict JSONL line boundaries reject Unicode \u2028, \x0b, \u2029, AND bare \r on one line
        with tempfile.TemporaryDirectory() as tmpdir:
            for sep_name, sep in (("u2028", "\u2028"), ("vtab", "\x0b"), ("u2029", "\u2029")):
                bad_jsonl = Path(tmpdir) / f"bad_{sep_name}.jsonl"
                bad_jsonl.write_text('{"a": 1}' + sep + '{"b": 2}\n', encoding="utf-8")
                with self.assertRaises(beg.EvalGraderError, msg=f"Failed to reject {sep_name}"):
                    beg.load_traces_jsonl(bad_jsonl)

            bare_cr = Path(tmpdir) / "bad_bare_cr.jsonl"
            bare_cr.write_bytes(b"{}\r{}\n")
            with self.assertRaises(beg.EvalGraderError):
                beg.load_traces_jsonl(bare_cr)

        # 3. Malformed golden expectation with nested confirmation_token & direct GradeReport failures scrub secrets
        traces_clean = beg.build_synthetic_passing_traces()
        golden_bad = {
            (t["group"], t["case_index"], t["lang"], t["client"], t["seed"]): dict(t["expected"])
            for t in traces_clean
        }
        first_key = next(iter(golden_bad))
        golden_bad[first_key]["http_status"] = {"confirmation_token": "golden_canary_secret_42"}
        g_report = beg.grade_traces(traces_clean, golden_expectations=golden_bad)
        self.assertFalse(g_report.passed)
        self.assertNotIn("golden_canary_secret_42", "\n".join(g_report.failures))
        self.assertIn("<redacted-secret>", "\n".join(g_report.failures))

        direct_report = beg.GradeReport(
            suite_id=beg.SUITE_ID,
            passed=False,
            expected_total=8000,
            total_traces=0,
            unique_valid_slices=0,
            missing_slices=8000,
            duplicate_slices=0,
            failed_traces=0,
            failures=["leaked " + "sk-direct-" + "canary88"],
        )
        self.assertNotIn("canary88", direct_report.failures[0])
        self.assertIn("<redacted-secret>", direct_report.failures[0])


if __name__ == "__main__":
    unittest.main()
