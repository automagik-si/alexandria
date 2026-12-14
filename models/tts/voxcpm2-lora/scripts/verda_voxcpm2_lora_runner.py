#!/usr/bin/env python3
"""Run on the controller, outside the lifetime of the Spot VM."""

import argparse
import json
import os
import re
import secrets
import signal
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event

MODEL = "openbmb/VoxCPM2"
REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"
RECIPE = Path(__file__).resolve().parents[1] / "voxcpm2_lora_recipe.yaml"


def _strip_yaml_comment(line):
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx]
    return line


def _parse_yaml_scalar(raw):
    value = raw.strip()
    if value in ("", "null", "Null", "NULL", "~"):
        return None
    if value in ("true", "True", "TRUE"):
        return True
    if value in ("false", "False", "FALSE"):
        return False
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return json.loads(value)
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if re.fullmatch(r"[+-]?\d+", value):
        return int(value)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)", value):
        return float(value)
    return value


def _load_yaml_stdlib(text):
    root = {}
    stack = [(-1, root)]
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        stripped = cleaned.lstrip(" ")
        if stripped.startswith("\t"):
            raise ValueError(f"YAML tabs not supported on line {lineno}")
        indent = len(cleaned) - len(stripped)
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        if indent <= stack[-1][0]:
            raise ValueError(f"invalid YAML indentation on line {lineno}")
        match = re.match(r"^([^:\s][^:]*?)\s*:(?:\s+(.*)|\s*)$", stripped)
        if not match:
            raise ValueError(f"unsupported YAML syntax on line {lineno}")
        key = str(_parse_yaml_scalar(match.group(1)))
        rest = match.group(2)
        parent = stack[-1][1]
        if rest is None:
            child = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_yaml_scalar(rest)
    return root


def _format_yaml_scalar(value):
    if value is None:
        return "null"
    if type(value) is bool:
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value)
    if (
        not text
        or text != text.strip()
        or text.lower() in ("null", "true", "false", "~")
        or any(ch in text for ch in (":", "#", "\n", "\r", '"', "'"))
    ):
        return json.dumps(text, ensure_ascii=False)
    return text


def _dump_yaml_stdlib(data, indent=0):
    lines = []
    prefix = " " * indent
    for key, value in data.items():
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            lines.extend(_dump_yaml_stdlib(value, indent + 2).splitlines())
        else:
            lines.append(f"{prefix}{key}: {_format_yaml_scalar(value)}")
    return "\n".join(lines) + "\n"


def load_yaml(text):
    try:
        import yaml
    except ModuleNotFoundError:
        return _load_yaml_stdlib(text)
    return yaml.safe_load(text)


def dump_yaml(data):
    try:
        import yaml
    except ModuleNotFoundError:
        return _dump_yaml_stdlib(data)
    return yaml.safe_dump(data, sort_keys=False)


def trainer_config():
    config = load_yaml(RECIPE.read_text())
    if config.pop("base_model_sha") != REVISION or config.pop("base_model_repo") != MODEL:
        raise ValueError("unexpected base model")
    config["pretrained_path"] = f"/work/{REVISION}"
    config["hf_model_id"] = MODEL
    config["learning_rate"] = config.pop("lr")
    return config


class Verda:
    """Bound each request and never replay a potentially accepted create."""

    def __init__(self):
        import requests

        self.request = requests.request
        self.credentials = {
            "grant_type": "client_credentials",
            "client_id": os.environ["VERDA_CLIENT_ID"],
            "client_secret": os.environ["VERDA_CLIENT_SECRET"],
        }
        self.expires = 0

    def call(self, method, endpoint, payload=None):
        base = "https://api.verda.com/v1"
        options = {"timeout": (5, 15), "allow_redirects": False}
        if time.monotonic() >= self.expires:
            auth = self.request("POST", base + "/oauth2/token", json=self.credentials, **options)
            auth.raise_for_status()
            data = auth.json()
            self.authorization = "Bearer " + data["access_token"]
            self.expires = time.monotonic() + data["expires_in"] - 30
        response = self.request(
            method,
            base + endpoint,
            json=payload,
            headers={"Authorization": self.authorization},
            **options,
        )
        if response.status_code == 401:
            self.expires = 0
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Verda HTTP {response.status_code}")
        if method == "GET":
            inventory = response.json()
            if not isinstance(inventory, list):
                raise ValueError("invalid Verda inventory")
            return inventory
        if method == "POST":
            return response.text.strip()


class Spot:
    def __init__(self, api, name, marker=None):
        if not re.fullmatch(r"voice-[0-9a-f]{32}", name):
            raise ValueError("invalid run name")
        self.api = api
        self.name = name
        self.marker = marker
        self.vm_id = None
        self.volume_id = None
        self.awaiting_visibility = False

    def save(self):
        if self.marker:
            temporary = self.marker.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "name": self.name,
                        "vm_id": self.vm_id,
                        "volume_id": self.volume_id,
                        "awaiting_visibility": self.awaiting_visibility,
                    }
                )
            )
            temporary.replace(self.marker)

    def create(self, spec):
        self.awaiting_visibility = True
        self.vm_id = self.api.call(
            "POST",
            "/instances",
            {
                **spec,
                "hostname": self.name,
                "description": self.name,
                "is_spot": True,
                "os_volume": {
                    "name": self.name + "-os",
                    "size": 100,
                    "on_spot_discontinue": "delete_permanently",
                },
            },
        )
        if not self.vm_id:
            raise RuntimeError("missing instance ID")
        self.save()

    def remove_vm(self):
        # Recover a lost POST response by the unique, pre-journaled run name.
        for vm in self.api.call("GET", "/instances"):
            if vm["hostname"] != self.name and vm["id"] != self.vm_id:
                continue
            if vm["hostname"] != self.name or (self.vm_id and vm["id"] != self.vm_id):
                raise RuntimeError("instance identity changed")
            changed = (
                self.awaiting_visibility
                or not self.vm_id
                or bool(vm.get("os_volume_id") and vm.get("os_volume_id") != self.volume_id)
            )
            self.awaiting_visibility = False
            self.vm_id = vm["id"]
            self.volume_id = vm.get("os_volume_id") or self.volume_id
            if changed:
                self.save()
            self.api.call(
                "PUT",
                "/instances",
                {
                    "id": [self.vm_id],
                    "action": "delete",
                    "delete_permanently": True,
                    "volume_ids": [self.volume_id] if self.volume_id else [],
                },
            )
            return False
        # Recently accepted VMs can be missing from the first inventory pages.
        return not self.awaiting_visibility and bool(self.vm_id)

    def remove_volume(self):
        for disk in self.api.call("GET", "/volumes"):
            if disk["name"] != self.name + "-os" and disk["id"] != self.volume_id:
                continue
            if not disk["is_os_volume"] or (self.volume_id and disk["id"] != self.volume_id):
                raise RuntimeError("unexpected volume")
            self.volume_id = disk["id"]
            if (
                disk["status"] == "detached"
                and not disk.get("instance_id")
                and not disk.get("instances")
            ):
                self.api.call(
                    "PUT",
                    "/volumes",
                    {
                        "id": self.volume_id,
                        "action": "delete",
                        "is_permanent": True,
                    },
                )
            return False
        return True

    def teardown(self, sleep=None):
        sleep = sleep or time.sleep
        previous = {"vm_absent": False, "os_volume_absent": False}
        confirmed = {"vm_absent": False, "os_volume_absent": False}
        for attempt in range(30):
            if attempt:
                sleep(5)
            receipt = {}
            for key, remove in (
                ("vm_absent", self.remove_vm),
                ("os_volume_absent", self.remove_volume),
            ):
                try:
                    receipt[key] = remove()
                except Exception:  # noqa: BLE001 - always attempt both resource deletions
                    # A failed lookup or delete is never proof of absence.
                    receipt[key] = False
            confirmed = {key: previous[key] and receipt[key] for key in receipt}
            if all(confirmed.values()):
                return confirmed
            previous = receipt
        return confirmed


@contextmanager
def cancellation():
    # Defer cancellation across provisioning and cleanup, including repeated signals.
    stop = Event()

    def request_stop(signum, frame):
        stop.set()

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def read_status(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None


class HeartbeatExpired(TimeoutError):
    pass


def monitor(poll, stop, timeout, clock=time.monotonic):
    deadline = clock() + timeout
    last_seq = -1
    while not stop.is_set():
        event = poll()
        now = clock()
        if now >= deadline:
            raise HeartbeatExpired("heartbeat expired")
        if event is not None:
            seq = event["seq"]
            if type(seq) is not int or seq < 0:
                raise ValueError("invalid sequence")
            if seq > last_seq:
                last_seq, deadline = seq, now + timeout
                if event["state"] == "succeeded":
                    digest = event["adapter_sha256"]
                    if not re.fullmatch(r"(?:sha256:)?[0-9a-fA-F]{64}", digest):
                        raise ValueError("invalid artifact digest")
                    return {"adapter_sha256": digest}
                if event["state"] == "cancelled":
                    stop.set()
                    return None
                if event["state"] != "running":
                    raise RuntimeError("worker failed")
        stop.wait(min(2, deadline - now))
    return None


def run(spot, spec, poll, stop, timeout=600, clock=time.monotonic, sleep=None):
    if timeout <= 0:
        raise ValueError("heartbeat timeout must be positive")
    if stop.is_set():
        receipt = {"vm_absent": True, "os_volume_absent": True}
        return {"status": "cancelled", "metadata": {"teardown_receipt": receipt}}

    result = {"status": "failed"}
    artifact = None
    try:
        spot.create(spec)
        artifact = monitor(poll, stop, timeout, clock)
    except HeartbeatExpired:
        result["error"] = "heartbeat_timeout"
    except Exception:  # noqa: BLE001 - redact provider and worker errors at the job boundary
        result["error"] = "run_failed"
    finally:
        receipt = spot.teardown(sleep)

    metadata = {"teardown_receipt": receipt}
    if not all(receipt.values()):
        result["error"] = "cleanup_unconfirmed"
    elif stop.is_set():
        result = {"status": "cancelled"}
    elif artifact:
        result = {"status": "succeeded"}
        metadata["artifact_digest"] = artifact
    return {**result, "metadata": metadata}


class MockAPI:
    """Exercise the detached-disk fallback without cloud credentials."""

    def __init__(self):
        self.vms = []
        self.volumes = []

    def call(self, method, endpoint, payload=None):
        if method == "POST":
            self.vms = [{"hostname": payload["hostname"], "id": "vm", "os_volume_id": "os"}]
            self.volumes = [
                {
                    "name": payload["os_volume"]["name"],
                    "id": "os",
                    "is_os_volume": True,
                    "status": "attached",
                }
            ]
            return "vm"
        if method == "GET":
            return self.vms if endpoint == "/instances" else self.volumes
        if endpoint == "/instances":
            self.vms.clear()
            self.volumes[0]["status"] = "detached"
        else:
            self.volumes.clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--render-config", action="store_true")
    mode.add_argument("--mock-lifecycle", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--reconcile", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--heartbeat-timeout", type=int, default=600)
    args = parser.parse_args()
    if args.heartbeat_timeout <= 0:
        parser.error("heartbeat timeout must be positive")
    if args.render_config:
        print(dump_yaml(trainer_config()), end="")
        return 0
    if args.dry_run:
        print(
            json.dumps(
                {
                    "provider": MODEL,
                    "metadata": {"base_model_sha": REVISION, "sample_rate_hz": 48000},
                    "is_spot": True,
                    "heartbeat_timeout": args.heartbeat_timeout,
                    "delete_vm_and_os_volume": True,
                }
            )
        )
        return 0
    name = "voice-" + secrets.token_hex(16)
    with cancellation() as stop:
        if args.mock_lifecycle:
            event = {"seq": 1, "state": "succeeded", "adapter_sha256": "a" * 64}
            result = run(
                Spot(MockAPI(), name),
                {},
                lambda: event,
                stop,
                args.heartbeat_timeout,
                sleep=lambda _: None,
            )
        else:
            if not args.run_dir:
                parser.error("--run-dir required for live operations")
            api = Verda()
            marker = args.run_dir / "spot.json"
            if args.reconcile:
                record = json.loads(marker.read_text())
                spot = Spot(api, record["name"], marker)
                spot.vm_id = record.get("vm_id")
                spot.volume_id = record.get("volume_id")
                spot.awaiting_visibility = bool(record.get("awaiting_visibility", True))
                receipt = spot.teardown()
                print(json.dumps({"metadata": {"teardown_receipt": receipt}}))
                return 0 if all(receipt.values()) else 1
            spec = {
                "instance_type": os.environ["VERDA_INSTANCE_TYPE"],
                "location_code": os.environ["VERDA_LOCATION"],
                "image": os.environ["VERDA_IMAGE"],
                "ssh_key_ids": [os.environ["VERDA_SSH_KEY_ID"]],
                "startup_script_id": os.environ["VERDA_STARTUP_SCRIPT_ID"],
            }
            args.run_dir.mkdir(mode=0o700)
            spot = Spot(api, name, marker)
            spot.save()

            def poll():
                return read_status(args.run_dir / "status.json")

            result = run(spot, spec, poll, stop, args.heartbeat_timeout)
    print(json.dumps(result))
    return {"succeeded": 0, "cancelled": 130, "failed": 1}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
