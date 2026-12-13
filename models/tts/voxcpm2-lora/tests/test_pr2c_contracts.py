"""Offline contract and controller tests. No credentials or GPU required."""

import hashlib
import importlib
import json
import re
import signal
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

try:
    from jsonschema import Draft202012Validator, FormatChecker
except ModuleNotFoundError:
    Draft202012Validator = None
    FormatChecker = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
runner = importlib.import_module("verda_voxcpm2_lora_runner")
sys.path.pop(0)

SHA = "7936080b41163874f38610f46f438e2c0757f9fd"
BASE = {"base_model_sha": SHA, "sample_rate_hz": 48000}
CONSENT = "consent_" + "c" * 32
DIGEST = {"adapter_sha256": "d" * 64}
INPUTS = {**BASE, "dataset_ref": "dataset_" + "2" * 32, "consent_ref": CONSENT}
CREATE = {"kind": "voice.train", "title": "Train voice", "metadata": INPUTS}
JOB = {
    **CREATE,
    "id": "job-1",
    "status": "queued",
    "stage": None,
    "progress_pct": None,
    "external_job_id": None,
    "terminal_id": None,
    "error": None,
    "created_at_ms": 0,
    "updated_at_ms": 0,
    "finished_at_ms": None,
}
RECEIPT = {"vm_absent": True, "os_volume_absent": True}
COMPLETE = {"seq": 2, "state": "succeeded", **DIGEST}


_RFC3339_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|([+-])(\d{2}):(\d{2}))\Z"
)
_SUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "$defs",
        "$ref",
        "title",
        "description",
        "type",
        "const",
        "enum",
        "required",
        "properties",
        "additionalProperties",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "pattern",
        "format",
        "oneOf",
        "anyOf",
        "allOf",
        "not",
        "if",
        "then",
        "else",
    }
)


def _json_equal(left, right):
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _json_equal(left[k], right[k]) for k in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right)
        )
    return left == right


def _is_json_type(value, expected):
    if expected == "null":
        return value is None
    if expected == "boolean":
        return type(value) is bool
    if expected == "integer":
        return type(value) is int or (type(value) is float and value.is_integer())
    if expected == "number":
        return isinstance(value, (int, float)) and type(value) is not bool
    if expected == "string":
        return isinstance(value, str)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    raise ValueError(f"unsupported JSON Schema type: {expected}")


def _is_rfc3339_datetime(value):
    match = _RFC3339_DATETIME_RE.match(value)
    if not match:
        return False
    if match.group(2) is not None:
        tz_hours, tz_minutes = int(match.group(2)), int(match.group(3))
        if tz_hours > 23 or tz_minutes > 59:
            return False
    normalized = value.replace(" ", "T").replace("t", "T")
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    try:
        datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return True


class _StdlibDraft202012Validator:
    """Strict stdlib Draft 2020-12 JSON Schema validator used when jsonschema is absent."""

    def __init__(self, schema_doc, root=None):
        self.schema = schema_doc
        self._root = schema_doc if root is None else root
        self._check_schema(schema_doc)

    def evolve(self, *, schema):
        return _StdlibDraft202012Validator(schema, root=self._root)

    def _resolve_ref(self, ref):
        if ref == "#":
            return self._root
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"unsupported $ref: {ref!r}")
        node = self._root
        for raw_part in ref[2:].split("/"):
            part = raw_part.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or part not in node:
                raise ValueError(f"unresolved $ref: {ref!r}")
            node = node[part]
        return node

    def _check_schema(self, node):
        if isinstance(node, bool):
            return
        if not isinstance(node, dict):
            raise ValueError(f"invalid schema node: {type(node).__name__}")
        unknown = set(node) - _SUPPORTED_SCHEMA_KEYWORDS
        if unknown:
            raise ValueError(f"unsupported JSON Schema keywords: {sorted(unknown)}")
        if "$ref" in node:
            self._resolve_ref(node["$ref"])
        for sub in node.get("$defs", {}).values():
            self._check_schema(sub)
        for sub in node.get("properties", {}).values():
            self._check_schema(sub)
        if "additionalProperties" in node:
            self._check_schema(node["additionalProperties"])
        for key in ("oneOf", "anyOf", "allOf"):
            if key in node:
                for sub in node[key]:
                    self._check_schema(sub)
        for key in ("not", "if", "then", "else"):
            if key in node:
                self._check_schema(node[key])

    def _matches(self, instance, subschema):
        return next(self._errors(instance, subschema, "$"), None) is None

    def _errors(self, instance, subschema, path="$"):
        if isinstance(subschema, bool):
            if not subschema:
                yield f"{path}: rejected by false schema"
            return

        if "$ref" in subschema:
            yield from self._errors(instance, self._resolve_ref(subschema["$ref"]), path)

        if "type" in subschema:
            expected = subschema["type"]
            allowed = [expected] if isinstance(expected, str) else list(expected)
            if not any(_is_json_type(instance, item) for item in allowed):
                yield f"{path}: expected type {expected!r}, got {type(instance).__name__}"

        if "const" in subschema and not _json_equal(instance, subschema["const"]):
            yield f"{path}: value does not match const"

        if "enum" in subschema and not any(
            _json_equal(instance, option) for option in subschema["enum"]
        ):
            yield f"{path}: value not in enum"

        if isinstance(instance, str):
            if "minLength" in subschema and len(instance) < subschema["minLength"]:
                yield f"{path}: string shorter than minLength"
            if "maxLength" in subschema and len(instance) > subschema["maxLength"]:
                yield f"{path}: string longer than maxLength"
            if "pattern" in subschema and re.search(subschema["pattern"], instance) is None:
                yield f"{path}: string does not match pattern"
            if "format" in subschema:
                fmt = subschema["format"]
                if fmt != "date-time":
                    raise ValueError(f"unsupported JSON Schema format: {fmt!r}")
                if not _is_rfc3339_datetime(instance):
                    yield f"{path}: invalid date-time format"

        if isinstance(instance, (int, float)) and type(instance) is not bool:
            if "minimum" in subschema and instance < subschema["minimum"]:
                yield f"{path}: value below minimum"
            if "maximum" in subschema and instance > subschema["maximum"]:
                yield f"{path}: value above maximum"

        if isinstance(instance, dict):
            for req in subschema.get("required", ()):
                if req not in instance:
                    yield f"{path}: missing required key {req!r}"
            props = subschema.get("properties", {})
            for key, prop_schema in props.items():
                if key in instance:
                    yield from self._errors(instance[key], prop_schema, f"{path}.{key}")
            if "additionalProperties" in subschema:
                additional = subschema["additionalProperties"]
                for key, value in instance.items():
                    if key in props:
                        continue
                    if additional is False:
                        yield f"{path}: unexpected additional property {key!r}"
                    elif isinstance(additional, dict):
                        yield from self._errors(value, additional, f"{path}.{key}")

        if "allOf" in subschema:
            for item in subschema["allOf"]:
                yield from self._errors(instance, item, path)

        if "anyOf" in subschema and not any(
            self._matches(instance, item) for item in subschema["anyOf"]
        ):
            yield f"{path}: did not match anyOf"

        if "oneOf" in subschema:
            matched = sum(1 for item in subschema["oneOf"] if self._matches(instance, item))
            if matched != 1:
                yield f"{path}: matched {matched} schemas in oneOf (expected 1)"

        if "not" in subschema and self._matches(instance, subschema["not"]):
            yield f"{path}: matched forbidden 'not' schema"

        if "if" in subschema:
            if self._matches(instance, subschema["if"]):
                if "then" in subschema:
                    yield from self._errors(instance, subschema["then"], path)
            elif "else" in subschema:
                yield from self._errors(instance, subschema["else"], path)

    def is_valid(self, instance):
        return self._matches(instance, self.schema)

    def validate(self, instance):
        err = next(self._errors(instance, self.schema, "$"), None)
        if err is not None:
            raise ValueError(err)


def schema(name):
    data = json.loads((ROOT / "contracts" / f"{name}.schema.json").read_text())
    if Draft202012Validator is not None:
        Draft202012Validator.check_schema(data)
        return Draft202012Validator(data, format_checker=FormatChecker())
    return _StdlibDraft202012Validator(data)


def privacy_findings(record):
    # Scan decoded keys and values without echoing potential leaks in test logs.
    text = json.dumps(record, ensure_ascii=False)
    patterns = {
        "IP": r"\b(?:\d{1,3}\.){3}\d{1,3}\b|:{2}|(?:[a-f0-9]{1,4}:){3}",
        "UUID": r"\b[a-f0-9]{8}(?:-?[a-f0-9]{4}){3}-?[a-f0-9]{12}\b",
        "home path": r"/(?:home|users|root)/|~[\w.-]*/|[a-z]:\\+users\\+",
        "email": r"@",
        "pane": r"\b(?:t\d+[a-z0-9]*|pane[-_:]\w+|hc_terminal_id)\b|%\d+",
        "host": r"\b(?:(?:local)?host(?:name)?|hx\d+)\b|\b[\w-]+\.(?:local|lan|internal|corp)\b",
    }
    return [
        category
        for category, pattern in patterns.items()
        if re.search(pattern, text, re.IGNORECASE)
    ]


class RecipeTests(unittest.TestCase):
    def test_proof3_defaults_and_trainer_config(self):
        config = runner.load_yaml(runner.RECIPE.read_text())
        for key, value in {
            "base_model_repo": "openbmb/VoxCPM2",
            "base_model_sha": SHA,
            "sample_rate": 16000,
            "out_sample_rate": 48000,
            "batch_size": 2,
            "grad_accum_steps": 8,
            "lr": 1e-4,
            "warmup_steps": 50,
            "max_steps": 500,
            "num_iters": 500,
            "valid_interval": 250,
            "save_interval": 250,
            "lora": {
                "enable_lm": True,
                "enable_dit": True,
                "enable_proj": False,
                "r": 32,
                "alpha": 32,
                "dropout": 0.0,
            },
        }.items():
            self.assertEqual(config[key], value, key)
        rendered = runner.trainer_config()
        self.assertEqual(rendered["learning_rate"], config.pop("lr"))
        self.assertEqual(rendered["hf_model_id"], config.pop("base_model_repo"))
        self.assertEqual(rendered["pretrained_path"], "/work/" + config.pop("base_model_sha"))
        for key in ("base_model_repo", "base_model_sha", "lr"):
            self.assertNotIn(key, rendered)
        for key, value in config.items():
            self.assertEqual(rendered[key], value)

    def test_pin_drift_fails_closed(self):
        with patch.object(runner, "REVISION", "0" * 40), self.assertRaises(ValueError):
            runner.trainer_config()


class ProofReceiptTests(unittest.TestCase):
    path = ROOT / "receipts" / "early_risk_proof3_rtx6000ada_spot.json"

    def test_measured_receipt(self):
        receipt = json.loads(self.path.read_bytes())
        self.assertEqual(receipt["model"]["revision"], SHA)
        self.assertEqual(receipt["dataset"]["input_sample_rate_hz"], 16000)
        self.assertEqual(receipt["training_config"]["sample_rate"], 16000)
        self.assertEqual(receipt["training_config"]["out_sample_rate"], 48000)
        for name in ("base_zero_lora", "lora_step_250", "lora_step_500"):
            with self.subTest(checkpoint=name):
                result = receipt["eval_48khz"][name]
                self.assertTrue(result["clips"])
                for clip in result["clips"]:
                    self.assertEqual(clip["sample_rate_hz"], 48000)
                if name != "base_zero_lora":
                    self.assertEqual(result["pure_adapter_noref_probe"]["sample_rate_hz"], 48000)
                    self.assertRegex(result["adapter_digest"]["adapter_sha256"], r"^[0-9a-f]{64}\Z")

        teardown = receipt["economics_and_teardown"]
        self.assertIs(teardown["teardown_verified_zero_vms"], True)
        self.assertIs(teardown["teardown_verified_zero_volumes"], True)
        failure = receipt["comparison_1000step_schedule"]["failure_mode_tested"]
        self.assertIn("0 remaining VMs, 0 remaining volumes", failure)

    def test_public_receipt_privacy(self):
        raw = self.path.read_bytes()
        self.assertEqual(privacy_findings(json.loads(raw)), [])

        # Catch any unreviewed change, including hostnames that look like ordinary words.
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "65f9599039a6b8182575346720457d9df88b676eced32fbc2fe6e5328a39e3e5",
        )


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.job = schema("voice-train-job")
        cls.voice = schema("voice-identity-v1")
        cls.identity = {**BASE, **DIGEST, "provider": "openbmb/VoxCPM2", "consent_ref": CONSENT}
        cls.outputs = {
            "heartbeat_at": "2026-01-01T00:01:00Z",
            "teardown_receipt": RECEIPT,
            "artifact_digest": DIGEST,
        }
        cls.success = {
            **JOB,
            "status": "succeeded",
            "stage": "complete",
            "progress_pct": 100,
            "metadata": {**INPUTS, **cls.outputs},
            "updated_at_ms": 60000,
            "finished_at_ms": 60000,
        }

    def test_documented_payloads(self):
        contract = (ROOT / "contracts" / "VOICE-TRAIN-AND-HOTLOAD-CONTRACT.md").read_text()
        examples = re.findall(r"```json\n(.*?)\n```", contract, re.DOTALL)
        create, response, event, cancel, voice = map(json.loads, examples)
        self.assertEqual(privacy_findings([create, response, event, cancel, voice]), [])
        self.assertIn("201", contract)
        self.assertIn("POST /_alex/jobs/:id/cancel", contract)
        self.assertIn("empty body", contract)
        self.assertEqual(create, CREATE)
        self.assertEqual(response["job"]["status"], "queued")
        self.assertEqual(event["job"]["metadata"], self.success["metadata"])
        self.assertEqual(event["job"]["id"], response["job"]["id"])
        self.assertEqual(cancel, {})
        self.assertEqual(voice, self.identity)
        for item in (create, response, event, cancel):
            self.job.validate(item)
        self.voice.validate(voice)

    def test_voice_config_exact_five_fields(self):
        self.assertEqual(set(self.voice.schema["properties"]), set(self.identity))
        self.assertIs(self.voice.schema["additionalProperties"], False)
        self.voice.validate(self.identity)
        self.voice.validate({**self.identity, "adapter_sha256": None, "consent_ref": None})
        for field in self.identity:
            record = self.identity.copy()
            del record[field]
            self.assertFalse(self.voice.is_valid(record), field)
        for consent in ("x", "opaque.id-1", "x" * 128):
            self.voice.validate(
                {
                    **self.identity,
                    "base_model_sha": "A" * 64,
                    "adapter_sha256": "sha256:" + "B" * 64,
                    "consent_ref": consent,
                }
            )
        for digest in ("a" * 63, "G" * 64, "a" * 64 + "\n", "sha256:" + "d" * 65, "weights"):
            self.assertFalse(self.voice.is_valid({**self.identity, "adapter_sha256": digest}))
        self.assertFalse(self.voice.is_valid({**self.identity, "provider": "voice.automagik.si"}))

    def test_consent_and_privacy(self):
        for patch_data in [
            {"audio_path": "clip.wav"},
            {"weights": "model.safetensors"},
            {"email": "redacted"},
            {"speaker_name": "speaker"},
            {"transcript": "text"},
            {"base_model_repo": "openbmb/VoxCPM2"},
            {"base_model_sha": "g" * 40},
            {"base_model_sha": "a" * 41},
            {"sample_rate_hz": 16000},
            *({"consent_ref": ref} for ref in (None, "", " ", "x" * 129, "a/b", r"a\b", "a..b")),
        ]:
            with self.subTest(fields=list(patch_data)):
                self.assertFalse(self.voice.is_valid({**self.identity, **patch_data}))
                self.assertFalse(
                    self.job.is_valid({**CREATE, "metadata": {**INPUTS, **patch_data}})
                )
                self.assertFalse(self.job.is_valid({**JOB, "metadata": {**INPUTS, **patch_data}}))

    def test_create_job_request_deny_unknown_fields(self):
        options = {"stage": "s" * 96, "external_job_id": "external", "terminal_id": "terminal"}
        self.job.validate(CREATE)
        self.job.validate({**CREATE, **options, "title": "x" * 160})
        self.job.validate({**CREATE, **dict.fromkeys(options)})
        request = self.job.schema["$defs"]["CreateJobRequest"]
        self.assertEqual(set(request["properties"]), CREATE.keys() | options.keys())
        self.assertIs(request["additionalProperties"], False)
        for field in CREATE:
            item = CREATE.copy()
            del item[field]
            self.assertFalse(self.job.is_valid(item), field)
        for field in INPUTS:
            metadata = INPUTS.copy()
            del metadata[field]
            self.assertFalse(self.job.is_valid({**CREATE, "metadata": metadata}), field)
        for patch_data in [
            {"kind": "other"},
            {"payload": INPUTS},
            {"status": "queued"},
            {"id": "job-1"},
            {"stage": "s" * 97},
            {"title": "x" * 161},
            {"external_job_id": 1},
            {"metadata": None},
            {"metadata": {**INPUTS, "dataset_ref": "raw/clip.wav"}},
            *({"metadata": {**INPUTS, key: value}} for key, value in self.outputs.items()),
        ]:
            self.assertFalse(self.job.is_valid({**CREATE, **patch_data}))

    def test_metadata_envelope_and_byte_limit(self):
        for key, value in self.success["metadata"].items():
            self.assertFalse(self.job.is_valid({**CREATE, key: value}), key)
            self.assertFalse(self.job.is_valid({**JOB, key: value}), key)
        # Control characters serialize to six bytes each in compact UTF-8 JSON.
        largest_ref = "\x01" * 128
        metadata = {
            **self.success["metadata"],
            "dataset_ref": largest_ref,
            "consent_ref": largest_ref,
            "base_model_sha": "a" * 64,
            "artifact_digest": {"adapter_sha256": "sha256:" + "a" * 64},
        }
        self.job.validate({**self.success, "metadata": metadata})
        self.assertLessEqual(len(json.dumps(metadata, ensure_ascii=False).encode()), 8192)
        oversized = {**INPUTS, "dataset_ref": "界" * 2800}
        self.assertGreater(len(json.dumps(oversized, ensure_ascii=False).encode()), 8192)
        for item in (CREATE, JOB):
            self.assertFalse(self.job.is_valid({**item, "metadata": oversized}))

    def test_alex_job_and_response(self):
        self.assertEqual(set(self.job.schema["$defs"]["AlexJob"]["properties"]), set(JOB))
        for status in ("queued", "running", "failed", "cancelled"):
            self.job.validate({"job": {**JOB, "status": status}})
        for progress in (None, 0, 42, 100):
            self.job.validate({**JOB, "status": "running", "progress_pct": progress})
        self.job.validate({"job": self.success})
        self.job.validate({**JOB, "status": "failed", "error": "x" * 512})
        for patch_data in [
            {"status": "complete"},
            {"state": "queued"},
            {"progress": {"percent": 50}},
            {"progress_pct": -1},
            {"progress_pct": 101},
            {"progress_pct": 0.5},
            {"error": "x" * 513},
            {"stage": "x" * 97},
            {"created_at_ms": -1},
            {"updated_at_ms": 2**64},
            {"finished_at_ms": "now"},
            {"terminal_id": 4},
        ]:
            self.assertFalse(self.job.is_valid({"job": {**JOB, **patch_data}}))
        self.assertFalse(self.job.is_valid({"job": JOB, "extra": True}))

    def test_success_requires_verified_cleanup_and_digest(self):
        self.job.validate(self.success)
        self.assertFalse(self.job.is_valid({**self.success, "status": "failed"}))
        for patch_data in [
            {"artifact_digest": {**DIGEST, "url": "private"}},
            {"artifact_digest": {"adapter_sha256": "G" * 64}},
            {"teardown_receipt": {**RECEIPT, "os_volume_absent": False}},
            {"heartbeat_at": "yesterday"},
        ]:
            metadata = {**self.success["metadata"], **patch_data}
            self.assertFalse(self.job.is_valid({**self.success, "metadata": metadata}))
        for key in ("teardown_receipt", "artifact_digest"):
            metadata = self.success["metadata"].copy()
            del metadata[key]
            self.assertFalse(self.job.is_valid({**self.success, "metadata": metadata}))

    def test_sse_job_event(self):
        event = {"seq": 1, "event": "updated", "ts_utc_ms": 60000, "job": self.success}
        self.job.validate(event)
        for key in event:
            partial = event.copy()
            del partial[key]
            self.assertFalse(self.job.is_valid(partial), key)
        for data in ({"seq": -1}, {"ts_utc_ms": 2**64}, {"job": CREATE}, {"event": 1}):
            self.assertFalse(self.job.is_valid({**event, **data}))

    def test_empty_cancel_body(self):
        cancel = self.job.evolve(schema={"$ref": "#/$defs/cancel"})
        cancel.validate({})
        for item in [None, "", {"id": "job-1"}, {"action": "cancel"}, CREATE, JOB]:
            self.assertFalse(cancel.is_valid(item))
        self.assertFalse(
            self.job.is_valid({"kind": "voice.train", "id": "job-1", "action": "cancel"})
        )


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.api = runner.MockAPI()
        self.call = self.api.call
        self.api.call = Mock(wraps=self.call)
        self.spot = runner.Spot(self.api, "voice-" + "a" * 32)
        self.stop = Event()

    def execute(self, poll, **kwargs):
        result = runner.run(self.spot, {}, poll, self.stop, sleep=lambda _: None, **kwargs)
        self.assertEqual(result["metadata"]["teardown_receipt"], RECEIPT)
        job = {**JOB, **result, "metadata": {**INPUTS, **result["metadata"]}}
        schema("voice-train-job").validate({"job": job})
        self.assertEqual(self.api.vms, [])
        self.assertEqual(self.api.volumes, [])
        self.api.call.assert_any_call(
            "PUT",
            "/instances",
            {"id": ["vm"], "action": "delete", "delete_permanently": True, "volume_ids": ["os"]},
        )
        self.api.call.assert_any_call(
            "PUT", "/volumes", {"id": "os", "action": "delete", "is_permanent": True}
        )
        return result

    def test_success_and_spot_policy(self):
        result = self.execute(lambda: COMPLETE)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["metadata"]["artifact_digest"], DIGEST)
        spec = self.api.call.call_args_list[0].args[2]
        self.assertTrue(spec["is_spot"])
        self.assertEqual(spec["os_volume"]["on_spot_discontinue"], "delete_permanently")

    def test_prefixed_digest(self):
        digest = {"adapter_sha256": "sha256:" + "A" * 64}
        result = self.execute(lambda: {**COMPLETE, **digest})
        self.assertEqual(result["metadata"]["artifact_digest"], digest)

    def test_worker_exception(self):
        result = self.execute(Mock(side_effect=RuntimeError("private detail")))
        self.assertEqual(
            result,
            {"status": "failed", "error": "run_failed", "metadata": {"teardown_receipt": RECEIPT}},
        )

    def test_invalid_digest(self):
        result = self.execute(lambda: {**COMPLETE, "adapter_sha256": "bad"})
        self.assertEqual(result["status"], "failed")
        self.assertNotIn("artifact_digest", result["metadata"])

    def check_signal(self, sig):
        old = signal.getsignal(sig)
        with runner.cancellation() as self.stop:

            def poll():
                signal.raise_signal(sig)

            self.assertEqual(self.execute(poll)["status"], "cancelled")
        self.assertEqual(signal.getsignal(sig), old)

    def test_sigint(self):
        self.check_signal(signal.SIGINT)

    def test_sigterm(self):
        self.check_signal(signal.SIGTERM)

    def test_cancel_before_create(self):
        self.stop.set()
        result = runner.run(self.spot, {}, Mock(), self.stop)
        self.api.call.assert_not_called()
        self.assertEqual(result, {"status": "cancelled", "metadata": {"teardown_receipt": RECEIPT}})

    def test_cancel_with_late_upload(self):
        def poll():
            self.stop.set()
            return COMPLETE

        result = self.execute(poll)
        self.assertEqual(result, {"status": "cancelled", "metadata": {"teardown_receipt": RECEIPT}})

    def test_cancel_during_create(self):
        create = self.spot.create

        def cancel(spec):
            self.stop.set()
            create(spec)

        with patch.object(self.spot, "create", cancel):
            poll = Mock()
            self.assertEqual(self.execute(poll)["status"], "cancelled")
            poll.assert_not_called()

    def test_replayed_heartbeat_expires(self):
        clock = Mock(side_effect=[0, 1, 4, 6])
        with patch.object(self.stop, "wait"):
            result = self.execute(lambda: {"seq": 1, "state": "running"}, timeout=5, clock=clock)
        self.assertEqual(result["error"], "heartbeat_timeout")

    def test_healthy_run_has_no_elapsed_time_limit(self):
        clock = Mock(side_effect=[0, 4, 8, 12])
        events = [{"seq": i, "state": "running"} for i in (0, 1)] + [COMPLETE]
        with patch.object(self.stop, "wait"):
            result = self.execute(Mock(side_effect=events), timeout=5, clock=clock)
        self.assertEqual(result["status"], "succeeded")

    def test_recover_lost_create_response(self):

        def lose_response(method, *args):
            response = self.call(method, *args)
            if method == "POST":
                raise ConnectionError()
            return response

        self.api.call.side_effect = lose_response
        self.assertEqual(self.execute(lambda: COMPLETE)["status"], "failed")
        self.assertEqual(self.spot.vm_id, "vm")

    def test_delayed_inventory_cannot_confirm_absence_after_create(self):
        hidden = [True, True]

        def delayed(method, endpoint, *args):
            if method == "GET" and hidden:
                if endpoint == "/volumes":
                    hidden.pop()
                return []
            return self.call(method, endpoint, *args)

        self.api.call.side_effect = delayed
        self.assertEqual(self.execute(lambda: COMPLETE)["status"], "succeeded")
        self.assertFalse(hidden)

    def test_missing_first_heartbeat(self):
        result = self.execute(lambda: None, timeout=5, clock=Mock(side_effect=[0, 5]))
        self.assertEqual(result["error"], "heartbeat_timeout")

    def test_retry_transient_delete(self):
        failures = [True]

        def flaky(method, endpoint, *args):
            if method == "PUT" and endpoint == "/volumes" and failures:
                failures.pop()
                raise ConnectionError()
            return self.call(method, endpoint, *args)

        self.api.call.side_effect = flaky
        self.assertEqual(self.execute(lambda: COMPLETE)["status"], "succeeded")
        self.assertFalse(failures)

    def test_never_report_success_with_orphan(self):
        with patch.object(self.spot, "remove_volume", side_effect=ConnectionError):
            result = runner.run(self.spot, {}, lambda: COMPLETE, self.stop, sleep=lambda _: None)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "cleanup_unconfirmed")
        self.assertFalse(result["metadata"]["teardown_receipt"]["os_volume_absent"])
        self.assertNotIn("artifact_digest", result["metadata"])
        self.assertEqual(self.api.vms, [])

    def test_unrelated_and_reattached_disks_are_untouched(self):
        self.api.volumes = [{"id": "other", "name": "other-os", "status": "detached"}]
        self.assertTrue(self.spot.remove_volume())
        self.api.volumes.append(
            {
                "id": "os",
                "name": self.spot.name + "-os",
                "status": "detached",
                "instance_id": "other",
                "is_os_volume": True,
            }
        )
        self.assertFalse(self.spot.remove_volume())
        self.assertTrue(all(call.args[0] == "GET" for call in self.api.call.call_args_list))

    def test_reconcile_journal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.spot.marker = path / "spot.json"
            self.spot.save()
            self.assertIsNone(json.loads(self.spot.marker.read_text())["vm_id"])
            self.spot.create({})
            self.assertEqual(json.loads(self.spot.marker.read_text())["vm_id"], "vm")
            with (
                patch.object(runner, "Verda", return_value=self.api),
                patch.object(sys, "argv", ["runner", "--reconcile", "--run-dir", directory]),
                patch.object(runner.time, "sleep"),
                redirect_stdout(StringIO()) as output,
            ):
                self.assertEqual(runner.main(), 0)
            self.assertEqual(json.loads(output.getvalue())["metadata"]["teardown_receipt"], RECEIPT)
            self.assertFalse(self.api.vms or self.api.volumes)

    def test_reconcile_preserves_awaiting_visibility_across_delayed_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.spot.marker = path / "spot.json"
            self.spot.save()
            self.spot.create({})
            journal = json.loads(self.spot.marker.read_text())
            self.assertEqual(journal["vm_id"], "vm")
            self.assertIs(journal["awaiting_visibility"], True)

            hidden = [True, True]

            def delayed(method, endpoint, *args):
                if method == "GET" and hidden:
                    if endpoint == "/volumes":
                        hidden.pop()
                    return []
                return self.call(method, endpoint, *args)

            self.api.call.side_effect = delayed
            with (
                patch.object(runner, "Verda", return_value=self.api),
                patch.object(sys, "argv", ["runner", "--reconcile", "--run-dir", directory]),
                patch.object(runner.time, "sleep"),
                redirect_stdout(StringIO()) as output,
            ):
                self.assertEqual(runner.main(), 0)
            self.assertFalse(hidden)
            self.assertEqual(json.loads(output.getvalue())["metadata"]["teardown_receipt"], RECEIPT)
            self.assertFalse(self.api.vms or self.api.volumes)
            self.api.call.assert_any_call(
                "PUT",
                "/instances",
                {"id": ["vm"], "action": "delete", "delete_permanently": True, "volume_ids": ["os"]},
            )
            self.api.call.assert_any_call(
                "PUT", "/volumes", {"id": "os", "action": "delete", "is_permanent": True}
            )
            updated = json.loads(self.spot.marker.read_text())
            self.assertIs(updated["awaiting_visibility"], False)
            self.assertEqual(updated["volume_id"], "os")

    def test_reconcile_legacy_journal_missing_awaiting_visibility_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            marker = path / "spot.json"
            marker.write_text(json.dumps({"name": self.spot.name, "vm_id": "vm"}))
            with (
                patch.object(runner, "Verda", return_value=self.api),
                patch.object(sys, "argv", ["runner", "--reconcile", "--run-dir", directory]),
                patch.object(runner.time, "sleep"),
                redirect_stdout(StringIO()) as output,
            ):
                self.assertEqual(runner.main(), 1)
            receipt = json.loads(output.getvalue())["metadata"]["teardown_receipt"]
            self.assertIs(receipt["vm_absent"], False)

            # Once the VM appears after delayed empty inventory, legacy reconcile deletes and confirms.
            self.spot.create({})
            marker.write_text(json.dumps({"name": self.spot.name, "vm_id": "vm"}))
            hidden = [True, True]

            def delayed(method, endpoint, *args):
                if method == "GET" and hidden:
                    if endpoint == "/volumes":
                        hidden.pop()
                    return []
                return self.call(method, endpoint, *args)

            self.api.call.side_effect = delayed
            with (
                patch.object(runner, "Verda", return_value=self.api),
                patch.object(sys, "argv", ["runner", "--reconcile", "--run-dir", directory]),
                patch.object(runner.time, "sleep"),
                redirect_stdout(StringIO()) as output,
            ):
                self.assertEqual(runner.main(), 0)
            self.assertFalse(hidden)
            self.assertEqual(json.loads(output.getvalue())["metadata"]["teardown_receipt"], RECEIPT)
            self.assertFalse(self.api.vms or self.api.volumes)
            self.assertIs(json.loads(marker.read_text())["awaiting_visibility"], False)

    def test_lost_vm_delete_response_still_confirms_cleanup_and_reconcile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.spot.marker = path / "spot.json"
            self.spot.save()
            drop_once = [True]

            def lose_vm_delete_response(method, endpoint, *args):
                response = self.call(method, endpoint, *args)
                if method == "PUT" and endpoint == "/instances" and drop_once:
                    drop_once.pop()
                    raise ConnectionError("lost DELETE response")
                return response

            self.api.call.side_effect = lose_vm_delete_response
            result = self.execute(lambda: COMPLETE)
            self.assertEqual(result["status"], "succeeded")
            self.assertEqual(result["metadata"]["artifact_digest"], DIGEST)
            self.assertFalse(drop_once)
            self.assertIs(json.loads(self.spot.marker.read_text())["awaiting_visibility"], False)

        # Also prove --reconcile recovers if the controller dies on that lost DELETE response.
        with tempfile.TemporaryDirectory() as directory:
            api = runner.MockAPI()
            spot = runner.Spot(api, "voice-" + "b" * 32, Path(directory) / "spot.json")
            spot.save()
            spot.create({})
            orig_call = api.call

            def crash_after_delete(method, endpoint, *args):
                response = orig_call(method, endpoint, *args)
                if method == "PUT" and endpoint == "/instances":
                    raise ConnectionError("controller died after server delete")
                return response

            api.call = Mock(side_effect=crash_after_delete)
            with self.assertRaises(ConnectionError):
                spot.remove_vm()
            # Server deleted the VM and journal recorded awaiting_visibility=False on sighting.
            self.assertEqual(api.vms, [])
            self.assertIs(json.loads(spot.marker.read_text())["awaiting_visibility"], False)

            api.call = Mock(wraps=orig_call)
            with (
                patch.object(runner, "Verda", return_value=api),
                patch.object(sys, "argv", ["runner", "--reconcile", "--run-dir", directory]),
                patch.object(runner.time, "sleep"),
                redirect_stdout(StringIO()) as output,
            ):
                self.assertEqual(runner.main(), 0)
            self.assertEqual(json.loads(output.getvalue())["metadata"]["teardown_receipt"], RECEIPT)
            self.assertFalse(api.vms or api.volumes)

    def test_teardown_fallback_requires_two_clear_reads_per_resource(self):
        volume_results = [False] * 29 + [True]
        with (
            patch.object(self.spot, "remove_vm", return_value=False),
            patch.object(self.spot, "remove_volume", side_effect=volume_results),
        ):
            receipt = self.spot.teardown(sleep=lambda _: None)
        self.assertEqual(receipt, {"vm_absent": False, "os_volume_absent": False})

    def test_mock_lifecycle_passes_heartbeat_timeout(self):
        canned = {
            "status": "succeeded",
            "metadata": {"teardown_receipt": RECEIPT, "artifact_digest": DIGEST},
        }
        with (
            patch.object(runner, "run", return_value=canned) as mock_run,
            patch.object(
                sys,
                "argv",
                ["runner", "--mock-lifecycle", "--heartbeat-timeout", "5"],
            ),
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(runner.main(), 0)
        self.assertEqual(mock_run.call_args.args[4], 5)
        self.assertEqual(json.loads(output.getvalue()), canned)


if __name__ == "__main__":
    unittest.main()
