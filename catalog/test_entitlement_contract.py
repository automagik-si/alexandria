#!/usr/bin/env python3
"""Unit tests for the RFC-0019 MicroVM Entitlement Contracts.

Covers live JSON Schema Draft 2020-12 evaluation (with `$defs`, `$ref`, `oneOf`, `allOf`,
`maxItems`), committed create/created/list fixtures, valid variants, negative fail-closed tests
for every temporal/privacy/scope/uniqueness/bounds invariant, recursive unsupported-keyword &
cyclic-`$ref` rejection, hostile `10**4499` / `Decimal('1e1000000')` / `[10**4499]` sweeps across
every field of all 3 fixtures, strict JSON parsing, and Python `re.ASCII` vs Node.js `/u` regex
parity.
"""

from __future__ import annotations

import copy
from decimal import Decimal
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

CATALOG_DIR = Path(__file__).resolve().parent
if str(CATALOG_DIR) not in sys.path:
    sys.path.insert(0, str(CATALOG_DIR))

import validate_entitlement_contract as vec  # noqa: E402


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


class EntitlementContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.create_schema = vec.load_strict_json(vec.DEFAULT_CREATE_SCHEMA_PATH)
        self.ent_schema = vec.load_strict_json(vec.DEFAULT_ENTITLEMENT_SCHEMA_PATH)
        self.create_sample = vec.load_strict_json(vec.DEFAULT_CREATE_FIXTURE_PATH)
        self.created_sample = vec.load_strict_json(vec.DEFAULT_CREATED_FIXTURE_PATH)
        self.list_sample = vec.load_strict_json(vec.DEFAULT_LIST_FIXTURE_PATH)

    def test_live_schemas_and_all_three_sample_fixtures_pass(self) -> None:
        self.assertEqual(vec.validate_create_schema_document(self.create_schema), [])
        self.assertEqual(vec.validate_entitlement_schema_document(self.ent_schema), [])
        self.assertEqual(vec.validate_create_document(self.create_sample, self.create_schema), [])
        self.assertEqual(vec.validate_created_document(self.created_sample, self.ent_schema), [])
        self.assertEqual(vec.validate_list_document(self.list_sample, self.ent_schema), [])
        self.assertEqual(vec.main(["--check"]), 0)

    def test_valid_variants_and_boundary_values(self) -> None:
        # 1. Create with omitted vm_cap_minor, null, 0, and exact 2^53 - 1
        no_cap = copy.deepcopy(self.create_sample)
        del no_cap["vm_cap_minor"]
        self.assertEqual(vec.validate_create_document(no_cap, self.create_schema), [])

        for cap_val in (None, 0, vec.MAX_SAFE_INT):
            cand = copy.deepcopy(self.create_sample)
            cand["vm_cap_minor"] = cap_val
            self.assertEqual(vec.validate_create_document(cand, self.create_schema), [])

        # 2. List with 0 items and exact maxItems=10 distinct live items
        empty_list = copy.deepcopy(self.list_sample)
        empty_list["entitlements"] = []
        self.assertEqual(vec.validate_list_document(empty_list, self.ent_schema), [])

        ten_list = copy.deepcopy(self.list_sample)
        base_item = copy.deepcopy(self.list_sample["entitlements"][0])
        ten_list["entitlements"] = []
        for i in range(10):
            item = copy.deepcopy(base_item)
            item["entitlement_id"] = f"7c9e6679-7425-40de-944b-e07fc1f90a{i:02x}"
            item["vm_id"] = f"6ba7b810-9dad-41d1-80b4-00c04fd430{i:02x}"
            ten_list["entitlements"].append(item)
        self.assertEqual(vec.validate_list_document(ten_list, self.ent_schema), [])

        # 3. Standalone revoked and expired entitlement records pass #/$defs/entitlement
        ent_def = self.ent_schema["$defs"]["entitlement"]
        for terminal_status in ("revoked", "expired"):
            rec = copy.deepcopy(base_item)
            rec["status"] = terminal_status
            self.assertEqual(
                vec.validate_against_schema(rec, ent_def, root_schema=self.ent_schema), []
            )
            errs, _ = vec.validate_entitlement_record(rec)
            self.assertEqual(errs, [])

    def test_rejects_invalid_calendar_and_temporal_order_invariants(self) -> None:
        # Invalid calendar dates (leap / impossible dates / non-whole-second / offset)
        bad_timestamps = (
            "2026-02-30T00:00:00Z",
            "2026-02-29T00:00:00Z",  # 2026 is not a leap year
            "2026-13-01T00:00:00Z",
            "2026-12-17T24:00:00Z",
            "2026-12-17T15:00:60Z",
            "2026-12-17T15:00:00.000Z",
            "2026-12-17T15:00:00+00:00",
            "2026-12-17T15:00:00Z\n",
            "\uff12\uff10\uff12\uff16-\uff11\uff12-\uff11\uff17T\uff11\uff15:\uff10\uff10:\uff10\uff10Z",
        )
        for bad_ts in bad_timestamps:
            cand = copy.deepcopy(self.created_sample)
            cand["entitlement"]["created_at"] = bad_ts
            errs = vec.validate_created_payload(cand)
            self.assertTrue(
                any("created_at" in e for e in errs),
                f"Expected created_at rejection for {bad_ts!r}, got {errs}",
            )

        # created_at > lease_expires_at rejected
        bad_order1 = copy.deepcopy(self.created_sample)
        bad_order1["entitlement"]["created_at"] = "2026-12-17T15:02:00Z"
        bad_order1["entitlement"]["lease_expires_at"] = "2026-12-17T15:01:00Z"
        errs1 = vec.validate_created_payload(bad_order1)
        self.assertTrue(any("created_at" in e and "lease_expires_at" in e for e in errs1), errs1)

        # lease_expires_at > key_expires_at rejected
        bad_order2 = copy.deepcopy(self.list_sample)
        bad_order2["entitlements"][0]["key_expires_at"] = "2026-12-17T15:08:00Z"
        errs2 = vec.validate_list_payload(bad_order2)
        self.assertTrue(any("lease_expires_at" in e and "key_expires_at" in e for e in errs2), errs2)

        # key_expires_at - created_at > 24h (86401s) rejected
        bad_24h = copy.deepcopy(self.created_sample)
        bad_24h["entitlement"]["key_expires_at"] = "2026-12-18T15:00:01Z"
        errs3 = vec.validate_created_payload(bad_24h)
        self.assertTrue(any("24h" in e for e in errs3), errs3)

        # pending entitlement exceeding 60s activation deadline (61s and 301s) rejected
        for bad_lease in ("2026-12-17T15:01:01Z", "2026-12-17T15:05:01Z"):
            bad_pending = copy.deepcopy(self.created_sample)
            bad_pending["entitlement"]["lease_expires_at"] = bad_lease
            errs_p = vec.validate_created_payload(bad_pending)
            self.assertTrue(any("60s activation deadline" in e for e in errs_p), errs_p)

        # list active entitlement exceeding 300s sliding lease beyond generated_at_utc rejected
        bad_active_lease = copy.deepcopy(self.list_sample)
        bad_active_lease["entitlements"][0]["lease_expires_at"] = "2026-12-17T15:10:01Z"
        errs4 = vec.validate_list_payload(bad_active_lease)
        self.assertTrue(any("300s sliding lease window" in e for e in errs4), errs4)

        # list item created_at in the future relative to generated_at_utc rejected
        bad_future = copy.deepcopy(self.list_sample)
        bad_future["entitlements"][1]["created_at"] = "2026-12-17T15:05:01Z"
        errs5 = vec.validate_list_payload(bad_future)
        self.assertTrue(any("later than generated_at_utc" in e for e in errs5), errs5)

    def test_rejects_expired_leases_and_expired_keys_in_live_list(self) -> None:
        # Positive control: renewed 6h-old active entitlement passes cleanly
        renewed_6h = copy.deepcopy(self.list_sample)
        renewed_6h["entitlements"][0]["created_at"] = "2026-12-17T09:05:00Z"
        renewed_6h["entitlements"][0]["lease_expires_at"] = "2026-12-17T15:09:30Z"
        renewed_6h["entitlements"][0]["key_expires_at"] = "2026-12-18T09:05:00Z"
        self.assertEqual(vec.validate_list_document(renewed_6h, self.ent_schema), [])

        # Expired pending lease (remaining == 0 and remaining < 0) rejected
        for expired_pending_ts in ("2026-12-17T15:05:00Z", "2026-12-17T15:04:59Z"):
            cand = copy.deepcopy(self.list_sample)
            cand["entitlements"][1]["lease_expires_at"] = expired_pending_ts
            errs = vec.validate_list_payload(cand)
            self.assertTrue(
                any("expired live lease" in e for e in errs),
                f"Expected expired pending lease rejection for {expired_pending_ts}, got {errs}",
            )

        # Expired active lease (remaining == 0 and remaining < 0) rejected
        for expired_active_ts in ("2026-12-17T15:05:00Z", "2026-12-17T15:04:00Z"):
            cand = copy.deepcopy(self.list_sample)
            cand["entitlements"][0]["lease_expires_at"] = expired_active_ts
            errs = vec.validate_list_payload(cand)
            self.assertTrue(
                any("expired live lease" in e for e in errs),
                f"Expected expired active lease rejection for {expired_active_ts}, got {errs}",
            )

        # Past key_expires_at (key_expires_at == generated_at_utc and < generated_at_utc) rejected
        for expired_key_ts in ("2026-12-17T15:05:00Z", "2026-12-17T15:04:59Z"):
            cand = copy.deepcopy(self.list_sample)
            cand["entitlements"][0]["created_at"] = "2026-12-16T15:05:00Z"
            cand["entitlements"][0]["lease_expires_at"] = expired_key_ts
            cand["entitlements"][0]["key_expires_at"] = expired_key_ts
            errs = vec.validate_list_payload(cand)
            self.assertTrue(
                any("expired entitlement key" in e for e in errs),
                f"Expected expired key_expires_at rejection for {expired_key_ts}, got {errs}",
            )

    def test_redacts_api_key_and_secret_tokens_in_all_diagnostics(self) -> None:
        # 1. Trailing-newline valid-format fixture key and short synthetic sk- key never appear in diagnostics
        secret_tokens = (
            ("sk-alex-vm-test000000000000000000000000000000000000000\n", "test000000000000000000000000000000000000000"),
            ("sk-alex-vm-" + "secret123", "secret123"),
            ("raw-non-sk-leaked-value", "raw-non-sk-leaked-value"),
        )
        for bad_api_key, needle in secret_tokens:
            cand = copy.deepcopy(self.created_sample)
            cand["api_key"] = bad_api_key
            all_errs = (
                vec.validate_against_schema(cand, self.ent_schema)
                + vec.validate_created_payload(cand)
                + vec.validate_created_document(cand, self.ent_schema)
            )
            self.assertTrue(all_errs)
            for err in all_errs:
                self.assertNotIn(needle, err, f"Secret leaked in diagnostic: {err}")
            self.assertTrue(
                any("<redacted-secret>" in err for err in all_errs),
                f"Expected <redacted-secret> marker in diagnostics, got {all_errs}",
            )

        # 2. Any sk- token placed in an unrelated field or nested container is also redacted
        leaked_other = "sk-alex-vm-" + "unrelated987654"
        bad_create = copy.deepcopy(self.create_sample)
        bad_create["device_id"] = leaked_other
        errs_other = vec.validate_create_document(bad_create, self.create_schema)
        self.assertTrue(errs_other)
        for err in errs_other:
            self.assertNotIn("unrelated987654", err, f"Secret leaked in create diagnostic: {err}")

        bad_type_obj = copy.deepcopy(self.created_sample)
        bad_type_obj["entitlement"] = {"api_key": leaked_other}
        errs_nested = vec.validate_created_document(bad_type_obj, self.ent_schema)
        self.assertTrue(errs_nested)
        for err in errs_nested:
            self.assertNotIn("unrelated987654", err, f"Secret leaked in nested diagnostic: {err}")

        # 3. Embedded sk- token inside a longer string (e.g. "Bearer sk-alex-vm-...") is redacted
        embedded_token = "Bearer " + "sk-alex-vm-" + "XXXX9999embedded"
        bad_bearer = copy.deepcopy(self.create_sample)
        bad_bearer["device_id"] = embedded_token
        errs_bearer = (
            vec.validate_against_schema(bad_bearer, self.create_schema)
            + vec.validate_create_payload(bad_bearer)
            + vec.validate_create_document(bad_bearer, self.create_schema)
        )
        self.assertTrue(errs_bearer)
        for err in errs_bearer:
            self.assertNotIn("XXXX9999embedded", err, f"Embedded secret leaked: {err}")
        self.assertTrue(any("<redacted-secret>" in err for err in errs_bearer))

        # 4. Schema-valued additionalProperties with key "api_key": "canary" redacts value
        addl_schema = {"type": "object", "additionalProperties": {"type": "integer"}}
        errs_addl = vec.validate_against_schema({"api_key": "canary"}, addl_schema)
        self.assertTrue(errs_addl)
        for err in errs_addl:
            self.assertNotIn("canary", err, f"additionalProperties api_key leaked: {err}")
        self.assertTrue(any("<redacted-secret>" in err for err in errs_addl))

        # 5. Secret-shaped required key name ("sk-canary") is redacted in schema & doc errors
        req_secret_schema = {"type": "object", "required": ["sk-" + "canary"]}
        errs_req_eval = vec.validate_against_schema({}, req_secret_schema)
        self.assertTrue(errs_req_eval)
        for err in errs_req_eval:
            self.assertNotIn("canary", err, f"Required key secret leaked: {err}")

        bad_req_doc = copy.deepcopy(self.create_schema)
        bad_req_doc["required"] = ["sk-" + "canary"]
        errs_req_doc = vec.validate_create_schema_document(bad_req_doc)
        self.assertTrue(errs_req_doc)
        for err in errs_req_doc:
            self.assertNotIn("canary", err, f"Schema doc required key secret leaked: {err}")

        # 6. Underscore-prefixed secret ("auth_sk-alex-vm-..."), secret pattern, secret prop key, secret $defs/$ref
        auth_prefixed = "auth_" + "sk-alex-vm-" + "canary777"
        bad_auth = copy.deepcopy(self.create_sample)
        bad_auth["device_id"] = auth_prefixed
        errs_auth = (
            vec.validate_against_schema(bad_auth, self.create_schema)
            + vec.validate_create_payload(bad_auth)
            + vec.validate_create_document(bad_auth, self.create_schema)
        )
        self.assertTrue(errs_auth)
        for err in errs_auth:
            self.assertNotIn("canary777", err, f"Underscore-prefixed secret leaked: {err}")

        secret_pat_schema = {"type": "string", "pattern": "^" + "sk-pat-" + "canary888$"}
        errs_pat = vec.validate_against_schema("mismatch", secret_pat_schema)
        self.assertTrue(errs_pat)
        for err in errs_pat:
            self.assertNotIn("canary888", err, f"Secret pattern leaked: {err}")

        secret_prop_name = "sk-prop-" + "canary999"
        secret_prop_schema = {"type": "object", "properties": {secret_prop_name: {"type": "integer"}}}
        errs_prop = vec.validate_against_schema({secret_prop_name: "bad"}, secret_prop_schema)
        self.assertTrue(errs_prop)
        for err in errs_prop:
            self.assertNotIn("canary999", err, f"Secret property name leaked: {err}")

        secret_def_name = "sk-def-" + "canary555"
        secret_def_schema = {
            "$defs": {secret_def_name: {"type": "invalid_type"}},
            "$ref": f"#/$defs/{secret_def_name}",
        }
        errs_def = (
            vec.validate_schema_structure(secret_def_schema)
            + vec.validate_against_schema({}, secret_def_schema)
        )
        self.assertTrue(errs_def)
        for err in errs_def:
            self.assertNotIn("canary555", err, f"Secret $defs/$ref name leaked: {err}")

        # 7. Short sk-x / sk-xy tokens and EVERY validate_* early-return path scrub secrets
        for short_tok in ("sk-x", "sk-xy"):
            cand_short = copy.deepcopy(self.create_sample)
            cand_short["device_id"] = short_tok
            errs_short = vec.validate_create_document(cand_short, self.create_schema)
            self.assertTrue(errs_short)
            for err in errs_short:
                self.assertNotIn(short_tok, err, f"Short secret token leaked: {err}")

        early_secret = "auth_" + "sk-alex-vm-" + "canary777"
        rec_errs, _ = vec.validate_entitlement_record(None, path=early_secret)
        self.assertTrue(rec_errs)
        for err in rec_errs:
            self.assertNotIn("canary777", err, f"Early return path leaked secret: {err}")

        early_calls = (
            vec.validate_schema_structure(None, path=early_secret),
            vec.validate_against_schema(None, {}, path=early_secret),
            vec.validate_create_schema_document(early_secret),
            vec.validate_entitlement_schema_document(early_secret),
            vec.validate_create_payload(early_secret),
            vec.validate_created_payload(early_secret),
            vec.validate_list_payload(early_secret),
            vec.validate_create_document({}, early_secret),
            vec.validate_created_document({}, early_secret),
            vec.validate_list_document({}, early_secret),
        )
        for idx, errs in enumerate(early_calls):
            for err in errs:
                self.assertNotIn(
                    "canary777", err, f"validate_* early return #{idx} leaked secret: {err}"
                )

    def test_schema_structure_and_doc_validators_reject_malformed_shapes_cleanly(self) -> None:
        malformed_schemas = (
            {"type": "object", "properties": None},
            {"type": "object", "properties": {123: {"type": "string"}}},
            {"type": "object", "additionalProperties": None},
            {"type": "object", "additionalProperties": "yes"},
            {"type": "object", "required": [10**4499]},
            {"type": "object", "required": "bad"},
            {"$defs": {"x": None}, "type": "object"},
            {"$defs": None, "type": "object"},
            {"type": "array", "items": None},
            {"oneOf": [None]},
            {"allOf": []},
            {"type": "object", "title": 42},
            {"type": "object", "required": ["a", "a"]},
            {"type": "string", "pattern": "a{" + ("9" * 4400) + "}"},
        )
        for bad_schema in malformed_schemas:
            struct_errs = vec.validate_schema_structure(bad_schema)
            self.assertTrue(
                struct_errs, f"Expected structure rejection for {vec._safe_repr(bad_schema)}"
            )
            eval_errs = vec.validate_against_schema({}, bad_schema)
            self.assertTrue(
                eval_errs, f"Expected eval rejection for {vec._safe_repr(bad_schema)}"
            )

        # Non-dict schema roots return clean fail-closed errors without AttributeError
        for non_dict_schema in (None, "not-a-dict", [], 123):
            self.assertTrue(vec.validate_create_document(self.create_sample, non_dict_schema))
            self.assertTrue(vec.validate_created_document(self.created_sample, non_dict_schema))
            self.assertTrue(vec.validate_list_document(self.list_sample, non_dict_schema))

        # Deeply nested (550-level) valid `items` schema inside `$defs` never hits RecursionError
        deep_items: dict[str, object] = {"type": "string"}
        for _ in range(550):
            deep_items = {"type": "array", "items": deep_items}
        deep_create_schema = copy.deepcopy(self.create_schema)
        deep_create_schema["$defs"] = {"deep_array": deep_items}
        self.assertEqual(vec.validate_create_schema_document(deep_create_schema), [])
        self.assertEqual(vec.validate_create_document(self.create_sample, deep_create_schema), [])

        # Document-level validators must never raise TypeError/AttributeError on malformed schema fields
        bad_create_doc = copy.deepcopy(self.create_schema)
        bad_create_doc["required"] = "bad"
        bad_create_doc["properties"] = None
        self.assertTrue(vec.validate_create_schema_document(bad_create_doc))

        bad_create_doc_huge = copy.deepcopy(self.create_schema)
        bad_create_doc_huge["required"] = [10**4499]
        self.assertTrue(vec.validate_create_schema_document(bad_create_doc_huge))

        bad_ent_doc = copy.deepcopy(self.ent_schema)
        bad_ent_doc["$defs"]["entitlement"] = "bad"
        bad_ent_doc["$defs"]["created"] = {"type": "object", "required": 123, "properties": None}
        bad_ent_doc["$defs"]["list"] = {"type": "object", "required": [10**4499], "properties": "bad"}
        self.assertTrue(vec.validate_entitlement_schema_document(bad_ent_doc))

    def test_rejects_non_canonical_float_and_scientific_json_integers(self) -> None:
        for non_canonical in ("1.0", "1e2", "2500.0"):
            raw = (
                '{"device_id": "550e8400-e29b-41d4-a716-446655440001",'
                ' "vm_id": "6ba7b810-9dad-41d1-80b4-00c04fd430c8",'
                ' "binding_sha256": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",'
                f' "vm_cap_minor": {non_canonical}}}'
            )
            parsed = vec.loads_strict_json(raw)
            errs = vec.validate_create_document(parsed, self.create_schema)
            self.assertTrue(errs, f"Expected rejection of non-canonical JSON integer {non_canonical}")

    def test_rejects_created_and_list_policy_privacy_scope_and_uniqueness_violations(self) -> None:
        # 1. created must be pending, private, inference:invoke, valid api_key
        for bad_status in ("active", "revoked", "expired"):
            cand = copy.deepcopy(self.created_sample)
            cand["entitlement"]["status"] = bad_status
            self.assertTrue(vec.validate_against_schema(cand, self.ent_schema))
            self.assertTrue(vec.validate_created_payload(cand))

        bad_privacy = copy.deepcopy(self.created_sample)
        bad_privacy["entitlement"]["privacy_lane"] = "commons_opt_in"
        self.assertTrue(vec.validate_against_schema(bad_privacy, self.ent_schema))
        self.assertTrue(vec.validate_created_payload(bad_privacy))

        bad_scope = copy.deepcopy(self.created_sample)
        bad_scope["entitlement"]["scope"] = "billing:write"
        self.assertTrue(vec.validate_against_schema(bad_scope, self.ent_schema))
        self.assertTrue(vec.validate_created_payload(bad_scope))

        bad_keys = (
            "sk-alex-vm-" + "0" * 42,  # too short
            "sk-alex-vm-" + "0" * 44,  # too long
            "sk-live-" + "0" * 43,  # wrong prefix
            "sk-alex-vm-" + "0" * 42 + "=",  # disallowed '=' padding
            "sk-alex-vm-" + "0" * 43 + "\n",  # trailing newline
        )
        for bk in bad_keys:
            cand = copy.deepcopy(self.created_sample)
            cand["api_key"] = bk
            self.assertTrue(vec.validate_against_schema(cand, self.ent_schema), repr(bk))
            self.assertTrue(vec.validate_created_payload(cand), repr(bk))

        # 2. list rejects revoked and expired records in BOTH schema and validator
        for bad_live_status in ("revoked", "expired"):
            cand = copy.deepcopy(self.list_sample)
            cand["entitlements"][0]["status"] = bad_live_status
            self.assertTrue(vec.validate_against_schema(cand, self.ent_schema))
            self.assertTrue(vec.validate_list_payload(cand))

        # 3. list rejects > 10 live items (11 items) in BOTH schema and validator
        eleven_list = copy.deepcopy(self.list_sample)
        base_item = copy.deepcopy(self.list_sample["entitlements"][0])
        eleven_list["entitlements"] = []
        for i in range(11):
            item = copy.deepcopy(base_item)
            item["entitlement_id"] = f"7c9e6679-7425-40de-944b-e07fc1f90b{i:02x}"
            item["vm_id"] = f"6ba7b810-9dad-41d1-80b4-00c04fd431{i:02x}"
            eleven_list["entitlements"].append(item)
        self.assertTrue(vec.validate_against_schema(eleven_list, self.ent_schema))
        self.assertTrue(any("maxItems" in e for e in vec.validate_list_payload(eleven_list)))

        # 4. list rejects duplicate entitlement_id
        dup_id = copy.deepcopy(self.list_sample)
        dup_id["entitlements"][1]["entitlement_id"] = dup_id["entitlements"][0]["entitlement_id"]
        errs_dup_id = vec.validate_list_payload(dup_id)
        self.assertTrue(any("duplicate entitlement_id" in e for e in errs_dup_id), errs_dup_id)

        # 5. list rejects duplicate (device_id, vm_id) pair
        dup_pair = copy.deepcopy(self.list_sample)
        dup_pair["entitlements"][1]["device_id"] = dup_pair["entitlements"][0]["device_id"]
        dup_pair["entitlements"][1]["vm_id"] = dup_pair["entitlements"][0]["vm_id"]
        errs_dup_pair = vec.validate_list_payload(dup_pair)
        self.assertTrue(any("duplicate live (device_id, vm_id)" in e for e in errs_dup_pair), errs_dup_pair)

    def test_rejects_invalid_create_fields_bounds_and_extra_keys(self) -> None:
        # Uppercase UUID rejected (prevents case-aliasing on (device_id, vm_id) uniqueness)
        upper_uuid = copy.deepcopy(self.create_sample)
        upper_uuid["device_id"] = upper_uuid["device_id"].upper()
        self.assertTrue(vec.validate_against_schema(upper_uuid, self.create_schema))
        self.assertTrue(vec.validate_create_payload(upper_uuid))

        # Bad binding_sha256 rejected
        for bad_bind in ("A" * 42, "A" * 44, "A" * 42 + "=", "A" * 42 + "+", "A" * 43 + "\n"):
            cand = copy.deepcopy(self.create_sample)
            cand["binding_sha256"] = bad_bind
            self.assertTrue(vec.validate_against_schema(cand, self.create_schema), repr(bad_bind))
            self.assertTrue(vec.validate_create_payload(cand), repr(bad_bind))

        # Bad vm_cap_minor bounds & types rejected
        for bad_cap in (-1, vec.MAX_SAFE_INT + 1, True, False, Decimal("10.5"), "2500"):
            cand = copy.deepcopy(self.create_sample)
            cand["vm_cap_minor"] = bad_cap
            self.assertTrue(vec.validate_against_schema(cand, self.create_schema), repr(bad_cap))
            self.assertTrue(vec.validate_create_payload(cand), repr(bad_cap))

        # Unknown extra key rejected
        extra = copy.deepcopy(self.create_sample)
        extra["privacy_lane"] = "commons_opt_in"
        self.assertTrue(vec.validate_against_schema(extra, self.create_schema))
        self.assertTrue(vec.validate_create_payload(extra))

    def test_schema_structure_fails_closed_on_unsupported_keywords_and_bad_refs(self) -> None:
        # Unsupported keyword inside $defs
        bad_defs_kw = copy.deepcopy(self.ent_schema)
        bad_defs_kw["$defs"]["entitlement"]["unevaluatedProperties"] = False
        self.assertTrue(
            any("unsupported JSON Schema keyword" in e for e in vec.validate_schema_structure(bad_defs_kw))
        )
        self.assertTrue(
            any(
                "unsupported JSON Schema keyword" in e
                for e in vec.validate_against_schema(self.created_sample, bad_defs_kw)
            )
        )

        # Unsupported keyword inside allOf & if/then
        bad_allof_kw = copy.deepcopy(self.ent_schema)
        bad_allof_kw["$defs"]["created"]["properties"]["entitlement"]["allOf"].append(
            {"if": {"not": {"const": 0}}, "then": {"type": "object"}}
        )
        self.assertTrue(
            any("unsupported JSON Schema keyword" in e for e in vec.validate_schema_structure(bad_allof_kw))
        )

        # External $ref rejected fail-closed
        ext_ref = copy.deepcopy(self.ent_schema)
        ext_ref["oneOf"] = [{"$ref": "https://example.org/evil.schema.json"}]
        self.assertTrue(any("unsupported $ref" in e for e in vec.validate_schema_structure(ext_ref)))

        # Dangling $ref rejected fail-closed
        dangling_ref = copy.deepcopy(self.ent_schema)
        dangling_ref["oneOf"] = [{"$ref": "#/$defs/does_not_exist"}]
        self.assertTrue(any("dangling $ref" in e for e in vec.validate_schema_structure(dangling_ref)))

        # Cyclic $ref (a -> b -> a) rejected without RecursionError
        cyclic = {
            "$defs": {
                "a": {"$ref": "#/$defs/b"},
                "b": {"$ref": "#/$defs/a"},
            },
            "$ref": "#/$defs/a",
        }
        errs_cyc = vec.validate_schema_structure(cyclic)
        self.assertTrue(any("cyclic reference" in e for e in errs_cyc), errs_cyc)
        self.assertTrue(vec.validate_against_schema({}, cyclic))

        # Mutated schema bound (maxItems: 1) rejects 2-item list sample
        tight_list = copy.deepcopy(self.ent_schema)
        tight_list["$defs"]["list"]["properties"]["entitlements"]["maxItems"] = 1
        errs_tight = vec.validate_against_schema(self.list_sample, tight_list)
        self.assertTrue(errs_tight)

    def test_strict_json_parsing_and_hostile_value_sweep_across_all_three_fixtures(self) -> None:
        # Duplicate JSON keys, NaN/Infinity, huge exponents & 4500-digit integer rejected
        for hostile_raw in (
            '{"a": 1, "a": 2}',
            '{"a": NaN}',
            '{"a": Infinity}',
            '{"a": -Infinity}',
            '{"x": 1e1000000}',
            '{"x": 1e400}',
            '{"x": ' + ("9" * 4500) + "}",
        ):
            with self.assertRaises(vec.EntitlementContractError):
                vec.loads_strict_json(hostile_raw)

        # Sweep 10**4499, Decimal("1e1000000"), and [10**4499] across EVERY field of all 3 fixtures
        hostile_values = (10**4499, Decimal("1e1000000"), [10**4499])
        fixtures = (
            ("create", self.create_sample, lambda doc: vec.validate_create_document(doc, self.create_schema)),
            ("created", self.created_sample, lambda doc: vec.validate_created_document(doc, self.ent_schema)),
            ("list", self.list_sample, lambda doc: vec.validate_list_document(doc, self.ent_schema)),
        )
        total_paths_tested = 0
        for label, sample, validator_fn in fixtures:
            paths = _collect_dict_paths(sample)
            self.assertGreater(len(paths), 0, label)
            total_paths_tested += len(paths)
            for path in paths:
                for hostile_val in hostile_values:
                    cand = copy.deepcopy(sample)
                    target = cand
                    for key in path[:-1]:
                        target = target[key]
                    target[path[-1]] = hostile_val
                    errs = validator_fn(cand)
                    self.assertTrue(
                        errs,
                        f"Expected fail-closed rejection for {label}:{path} = {type(hostile_val).__name__}",
                    )
        self.assertGreaterEqual(total_paths_tested, 40)

    def test_python_ascii_and_nodejs_unicode_flag_regex_parity(self) -> None:
        patterns = sorted(
            _collect_schema_patterns(self.create_schema) | _collect_schema_patterns(self.ent_schema)
        )
        self.assertEqual(len(patterns), 4)

        probe_strings = [
            "550e8400-e29b-41d4-a716-446655440001",
            "550E8400-E29B-41D4-A716-446655440001",
            "550e8400-e29b-41d4-a716-446655440001\n",
            "550e8400-e29b-41d4-a716-446655440001\u2028",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n",
            "2026-12-17T15:00:00Z",
            "2026-12-17T15:00:00.000Z",
            "2026-12-17T15:00:00Z\n",
            "\uff12\uff10\uff12\uff16-\uff11\uff12-\uff11\uff17T\uff11\uff15:\uff10\uff10:\uff10\uff10Z",
            "sk-alex-vm-test000000000000000000000000000000000000000",
            "sk-alex-vm-" + "A" * 42,
            "sk-alex-vm-" + "A" * 43 + "\n",
            "sk-alex-vm-" + "A" * 42 + "\r",
            "sk-alex-vm-" + "A" * 42 + "\u2029",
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
            py_results = [vec._match_schema_pattern(pat, s) for s in probe_strings]
            self.assertEqual(
                py_results,
                node_results[pat],
                f"Regex parity mismatch between Python re.ASCII and Node /u for pattern {pat!r}",
            )


if __name__ == "__main__":
    unittest.main()
