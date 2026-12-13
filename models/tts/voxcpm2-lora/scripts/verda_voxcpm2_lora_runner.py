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


def trainer_config():
    import yaml

    config = yaml.safe_load(RECIPE.read_text())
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
            temporary.write_text(json.dumps({"name": self.name, "vm_id": self.vm_id}))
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
            self.awaiting_visibility = False
            recovered = not self.vm_id
            self.vm_id = vm["id"]
            self.volume_id = vm.get("os_volume_id") or self.volume_id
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
            if recovered:
                self.save()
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
        previous_clear = False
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
            clear = all(receipt.values())
            if clear and previous_clear:
                return receipt
            previous_clear = clear
        if previous_clear:
            return {"vm_absent": False, "os_volume_absent": False}
        return receipt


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
        import yaml

        print(yaml.safe_dump(trainer_config(), sort_keys=False), end="")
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
            result = run(Spot(MockAPI(), name), {}, lambda: event, stop, sleep=lambda _: None)
        else:
            if not args.run_dir:
                parser.error("--run-dir required for live operations")
            api = Verda()
            marker = args.run_dir / "spot.json"
            if args.reconcile:
                record = json.loads(marker.read_text())
                spot = Spot(api, record["name"], marker)
                spot.vm_id = record.get("vm_id")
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
