#!/usr/bin/env python3
"""Fail-closed validator and canonical digest tool for Alexandria Compute Manifests.

Implements the `arca-compute-manifest-v1` schema locked across Alexandria, Arca,
and Akasha for heterogeneous CPU + GPU BYOC ComputeSource scheduling:
  - Canonical sorted-key SHA-256 `workload_digest` (`arca.compute-manifest.v1\\0`)
  - Canonical sorted-key SHA-256 `catalog_digest` (`arca.compute-catalog.v1\\0`)
  - Deterministic `model_digest` (`arca.model-source.v1\\0`) from verified 40-hex pinned HF `model_source`
  - Strict separation of execution-ready pinned runtimes (`oci` with `@sha256:<64hex>`,
    `native_binary` with on-disk in-repo file SHA-256) from unpinned logical contracts
    (`runner_spec` with `sha256: null`, `runtime_image_digest: null`, and allowlisted
    `runner_spec_digest`)
  - Fail-closed `artifact_class` (`proprietary_weights`) and `default_data_tier` (`LocalPrivate`)
  - Permissive commercial SPDX allowlist, secret env-key denylist, SSRF/control-char-safe
    paths, monotonic context profiles, and cross-reference verification against `recipes.json`.

Zero external dependencies (pure Python 3.12 stdlib).
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG_PATH = REPO_ROOT / "catalog" / "compute-manifests.json"
DEFAULT_RECIPES_PATH = REPO_ROOT / "recipes.json"

SCHEMA_VERSION = "arca-compute-manifest-v1"
MANIFEST_DIGEST_DOMAIN = b"arca.compute-manifest.v1\x00"
CATALOG_DIGEST_DOMAIN = b"arca.compute-catalog.v1\x00"
MODEL_SOURCE_DIGEST_DOMAIN = b"arca.model-source.v1\x00"
RUNNER_SPEC_DIGEST_DOMAIN = b"arca.runner-spec.v1\x00"

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
OCI_PINNED_RE = re.compile(
    r"^(?:[a-zA-Z0-9][a-zA-Z0-9._-]*(?::\d+)?/)?"
    r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9][a-z0-9._-]*)*"
    r"@sha256:([0-9a-f]{64})$"
)
HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
HF_REVISION_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
COMPUTE_CAP_RE = re.compile(r"^\d+\.\d+$")
VERSION_RE = re.compile(r"^\d+(?:\.\d+){1,2}$")
ROCM_GFX_RE = re.compile(r"^gfx[0-9a-f]+$")
RFC3339_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
SECRET_ENV_KEY_RE = re.compile(
    r"(KEY|SECRET|TOKEN|PASSWORD|DSN|DATABASE_URL|CREDENTIAL|PRIVATE|BEARER|COOKIE)",
    re.IGNORECASE,
)
SECRET_ENV_VALUE_RE = re.compile(
    r"(?:sk-|hf_|ghp_|gho_|github_pat_|AKIA[0-9A-Z]{16}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"Bearer\s+\S+|"
    r"(?:postgres(?:ql)?|mysql|redis|amqp)://[^/\s:@]+:[^/\s@]+@)"
)
WHITESPACE_RE = re.compile(r"\s")

WORKLOAD_CLASSES = frozenset({"gpu_inference", "cpu_microvm", "gpu_training"})
ALLOWED_LICENSES_SPDX = frozenset(
    {"Apache-2.0", "MIT", "BSD-3-Clause", "CC-BY-4.0"}
)
ARTIFACT_CLASSES = frozenset({"open_weights", "proprietary_weights"})
DATA_TIERS = frozenset({"LocalPrivate", "EnterpriseDPA", "SyntheticOnly"})
CAPABILITIES = frozenset(
    {
        "chat",
        "code",
        "reasoning",
        "tool_use",
        "vision",
        "embeddings",
        "microvm",
        "sandbox",
        "rlvr_training",
    }
)
SUPPORTED_ENDPOINTS = frozenset(
    {"openai_chat", "openai_embeddings", "http_service", "batch_job"}
)
BACKENDS = frozenset(
    {"cuda_nvml", "metal_native_sandbox", "rocm_hip", "cpu_microvm"}
)
ARCHES = frozenset({"x86_64", "aarch64"})
MEMORY_KINDS = frozenset({"dedicated_vram", "unified_ram", "system_ram"})
RUNTIME_KINDS = frozenset({"oci", "native_binary", "runner_spec"})
PROBE_METHODS = frozenset({"GET", "POST"})

# Closed canonical allowlist of logical external runner contracts not yet backed by a
# pinned OCI image or in-repo native binary. Execution planes MUST fail closed on
# `kind == "runner_spec"` (runtime_image_digest == null) until replaced by a pinned artifact.
KNOWN_RUNNER_SPECS: dict[str, dict[str, str]] = {
    "runner://arca/metal-native-sandbox/qwen4-v1": {
        "backend": "metal_native_sandbox",
        "arch": "aarch64",
        "workload_class": "gpu_inference",
        "protocol": "openai_chat",
        "execution_status": "unpinned_logical_spec",
    },
    "runner://arca/rocm-hip-sglang/qwen4-v1": {
        "backend": "rocm_hip",
        "arch": "x86_64",
        "workload_class": "gpu_inference",
        "protocol": "openai_chat",
        "execution_status": "unpinned_logical_spec",
    },
    "runner://arca/cuda-embedding-server/qwen3-0.6b-v1": {
        "backend": "cuda_nvml",
        "arch": "x86_64",
        "workload_class": "gpu_inference",
        "protocol": "openai_embeddings",
        "execution_status": "unpinned_logical_spec",
    },
    "runner://arca/metal-native-sandbox/qwen3-embed-v1": {
        "backend": "metal_native_sandbox",
        "arch": "aarch64",
        "workload_class": "gpu_inference",
        "protocol": "openai_embeddings",
        "execution_status": "unpinned_logical_spec",
    },
    "runner://arca/rocm-hip-embedding-server/qwen3-0.6b-v1": {
        "backend": "rocm_hip",
        "arch": "x86_64",
        "workload_class": "gpu_inference",
        "protocol": "openai_embeddings",
        "execution_status": "unpinned_logical_spec",
    },
    "runner://arca/cpu-microvm-kvm/standard-x86_64-v1": {
        "backend": "cpu_microvm",
        "arch": "x86_64",
        "workload_class": "cpu_microvm",
        "protocol": "http_service",
        "execution_status": "unpinned_logical_spec",
    },
    "runner://arca/cpu-microvm-kvm/standard-aarch64-v1": {
        "backend": "cpu_microvm",
        "arch": "aarch64",
        "workload_class": "cpu_microvm",
        "protocol": "http_service",
        "execution_status": "unpinned_logical_spec",
    },
    "runner://arca/cuda-rlvr-trainer/qwen4-35b-v1": {
        "backend": "cuda_nvml",
        "arch": "x86_64",
        "workload_class": "gpu_training",
        "protocol": "batch_job",
        "execution_status": "unpinned_logical_spec",
    },
}


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize JSON deterministically (sorted keys, compact separators, UTF-8)."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def compute_model_digest(model_source: Mapping[str, Any]) -> str:
    """Compute deterministic sha256 digest of a canonical Hugging Face model_source."""
    canonical = {
        "repo_id": model_source["repo_id"],
        "revision": model_source["revision"],
        "weight_format": model_source["weight_format"],
    }
    digest = hashlib.sha256(
        MODEL_SOURCE_DIGEST_DOMAIN + canonical_json_bytes(canonical)
    ).hexdigest()
    return f"sha256:{digest}"


def compute_runner_spec_digest(runner_ref: str) -> str:
    """Compute deterministic sha256 digest over the canonical KNOWN_RUNNER_SPECS entry."""
    if runner_ref not in KNOWN_RUNNER_SPECS:
        raise KeyError(f"Unknown logical runner_spec ref: {runner_ref!r}")
    material = {"ref": runner_ref, "spec": KNOWN_RUNNER_SPECS[runner_ref]}
    digest = hashlib.sha256(
        RUNNER_SPEC_DIGEST_DOMAIN + canonical_json_bytes(material)
    ).hexdigest()
    return f"sha256:{digest}"


def compute_file_digest(path: Path) -> str:
    """Compute exact sha256 digest of an in-repo file's raw bytes."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"sha256:{digest}"


def compute_workload_digest(manifest: Mapping[str, Any]) -> str:
    """Compute canonical workload_digest excluding the `workload_digest` field."""
    material = {k: v for k, v in manifest.items() if k != "workload_digest"}
    digest = hashlib.sha256(
        MANIFEST_DIGEST_DOMAIN + canonical_json_bytes(material)
    ).hexdigest()
    return f"sha256:{digest}"


def compute_catalog_digest(manifests: list[dict[str, Any]]) -> str:
    """Compute canonical catalog_digest over the finalized manifests array."""
    digest = hashlib.sha256(
        CATALOG_DIGEST_DOMAIN + canonical_json_bytes(manifests)
    ).hexdigest()
    return f"sha256:{digest}"


def resolve_artifact_class(manifest: Mapping[str, Any]) -> str:
    """Fail-closed helper: omitted/None artifact_class defaults to `proprietary_weights`."""
    raw = manifest.get("artifact_class")
    if raw is None:
        return "proprietary_weights"
    if not isinstance(raw, str) or raw not in ARTIFACT_CLASSES:
        raise ValueError(f"invalid artifact_class: {raw!r}")
    return raw


def resolve_default_data_tier(manifest: Mapping[str, Any]) -> str:
    """Fail-closed helper: omitted/None default_data_tier defaults to `LocalPrivate`."""
    raw = manifest.get("default_data_tier")
    if raw is None:
        return "LocalPrivate"
    if not isinstance(raw, str) or raw not in DATA_TIERS:
        raise ValueError(f"invalid default_data_tier: {raw!r}")
    return raw


def load_recipes_index(
    recipes_path: Path = DEFAULT_RECIPES_PATH,
) -> dict[str, dict[str, Any]]:
    """Load verified recipes indexed by id from repo root `recipes.json`."""
    doc = json.loads(recipes_path.read_text(encoding="utf-8"))
    return {
        str(item["id"]): item
        for item in doc.get("recipes", [])
        if isinstance(item, dict) and item.get("id")
    }


def load_recipe_ids(recipes_path: Path = DEFAULT_RECIPES_PATH) -> set[str]:
    """Load verified recipe IDs from repo root `recipes.json`."""
    return set(load_recipes_index(recipes_path).keys())


def _validate_safe_relative_path(
    path_value: Any, label: str, errors: list[str]
) -> None:
    if not isinstance(path_value, str) or not path_value:
        errors.append(f"{label}: must be a non-empty string")
        return
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path_value):
        errors.append(f"{label}: ASCII control characters are forbidden")
    if not path_value.startswith("/"):
        errors.append(f"{label}: must start with '/' (got {path_value!r})")
    if path_value.startswith("//"):
        errors.append(f"{label}: scheme-relative path '//' is forbidden (SSRF risk)")
    if "://" in path_value:
        errors.append(f"{label}: absolute URL '://' is forbidden (SSRF risk)")
    if ".." in path_value:
        errors.append(f"{label}: parent traversal '..' is forbidden")
    if "?" in path_value or "#" in path_value:
        errors.append(f"{label}: query '?' and fragment '#' are forbidden")
    if WHITESPACE_RE.search(path_value):
        errors.append(f"{label}: whitespace is forbidden")
    if "\\" in path_value or "@" in path_value:
        errors.append(f"{label}: unsafe URI character ('\\\\' or '@') is forbidden")


def _resolve_in_repo_file(ref: str, repo_root: Path) -> Path | None:
    if not ref or ref.startswith("/") or "://" in ref or WHITESPACE_RE.search(ref):
        return None
    parts = Path(ref).parts
    if any(part in ("..", "") for part in parts):
        return None
    resolved_root = repo_root.resolve()
    candidate = (resolved_root / ref).resolve()
    try:
        candidate.relative_to(resolved_root)
    except ValueError:
        return None
    return candidate


def _validate_runtime(
    runtime: Any,
    runtime_image_digest: Any,
    backend_kind: Any,
    arch: Any,
    workload_class: Any,
    prefix: str,
    repo_root: Path,
    errors: list[str],
) -> None:
    if not isinstance(runtime, dict):
        errors.append(f"{prefix}.runtime: must be an object")
        return

    kind = runtime.get("kind")
    ref = runtime.get("ref")
    sha256_val = runtime.get("sha256")
    runner_spec_digest = runtime.get("runner_spec_digest")

    if kind not in RUNTIME_KINDS:
        errors.append(
            f"{prefix}.runtime.kind: must be one of {sorted(RUNTIME_KINDS)} (got {kind!r})"
        )
        return

    if not isinstance(ref, str) or not ref:
        errors.append(f"{prefix}.runtime.ref: must be a non-empty string")
        return

    if kind == "runner_spec":
        if sha256_val is not None:
            errors.append(
                f"{prefix}.runtime.sha256: MUST be null for unpinned runner_spec (got {sha256_val!r})"
            )
        if runtime_image_digest is not None:
            errors.append(
                f"{prefix}.runtime_image_digest: MUST be null for unpinned runner_spec "
                f"(got {runtime_image_digest!r})"
            )
        if ref not in KNOWN_RUNNER_SPECS:
            errors.append(
                f"{prefix}.runtime.ref: unknown runner_spec {ref!r} not in KNOWN_RUNNER_SPECS"
            )
            return
        spec = KNOWN_RUNNER_SPECS[ref]
        if spec["backend"] != backend_kind:
            errors.append(
                f"{prefix}.runtime.ref: runner_spec backend {spec['backend']!r} != {backend_kind!r}"
            )
        if spec["arch"] != arch:
            errors.append(
                f"{prefix}.runtime.ref: runner_spec arch {spec['arch']!r} != {arch!r}"
            )
        if spec["workload_class"] != workload_class:
            errors.append(
                f"{prefix}.runtime.ref: runner_spec workload_class {spec['workload_class']!r} != {workload_class!r}"
            )
        expected_rsd = compute_runner_spec_digest(ref)
        if not isinstance(runner_spec_digest, str) or not SHA256_RE.match(
            runner_spec_digest
        ):
            errors.append(
                f"{prefix}.runtime.runner_spec_digest: required sha256:<64hex> for runner_spec "
                f"(got {runner_spec_digest!r})"
            )
        elif runner_spec_digest != expected_rsd:
            errors.append(
                f"{prefix}.runtime.runner_spec_digest: canonical spec digest mismatch "
                f"({runner_spec_digest!r} != {expected_rsd!r})"
            )
        return

    # Pinned executable artifact kinds: `oci` and `native_binary`
    if runner_spec_digest is not None:
        errors.append(
            f"{prefix}.runtime.runner_spec_digest: MUST be null/omitted for kind={kind!r}"
        )

    if not isinstance(sha256_val, str) or not SHA256_RE.match(sha256_val):
        errors.append(
            f"{prefix}.runtime.sha256: must match sha256:<64hex> (got {sha256_val!r})"
        )

    if not isinstance(runtime_image_digest, str) or not SHA256_RE.match(
        runtime_image_digest
    ):
        errors.append(
            f"{prefix}.runtime_image_digest: must match sha256:<64hex> (got {runtime_image_digest!r})"
        )
    elif isinstance(sha256_val, str) and runtime_image_digest != sha256_val:
        errors.append(
            f"{prefix}.runtime_image_digest: must equal runtime.sha256 "
            f"({runtime_image_digest!r} != {sha256_val!r})"
        )

    if kind == "oci":
        match = OCI_PINNED_RE.match(ref)
        if not match:
            errors.append(
                f"{prefix}.runtime.ref: OCI image must be pinned by @sha256:<64hex> "
                f"(mutable tags forbidden, got {ref!r})"
            )
        else:
            ref_digest = f"sha256:{match.group(1)}"
            if sha256_val != ref_digest:
                errors.append(
                    f"{prefix}.runtime.sha256: OCI digest mismatch "
                    f"({sha256_val!r} != {ref_digest!r})"
                )
    elif kind == "native_binary":
        if "://" in ref:
            errors.append(
                f"{prefix}.runtime.ref: native_binary must be an in-repo file path, "
                f"not URI {ref!r} (use kind='runner_spec' for logical specs)"
            )
            return
        candidate = _resolve_in_repo_file(ref, repo_root)
        if candidate is None or not candidate.is_file():
            errors.append(
                f"{prefix}.runtime.ref: in-repo native_binary path does not exist: {ref!r}"
            )
        else:
            actual = compute_file_digest(candidate)
            if sha256_val != actual:
                errors.append(
                    f"{prefix}.runtime.sha256: file digest mismatch for {ref!r} "
                    f"({sha256_val!r} != {actual!r})"
                )


def _validate_backend(
    backend_entry: Any,
    workload_class: Any,
    model_source: Any,
    default_context_length: Any,
    prefix: str,
    repo_root: Path,
    recipes_index: dict[str, dict[str, Any]],
    errors: list[str],
) -> None:
    if not isinstance(backend_entry, dict):
        errors.append(f"{prefix}: must be an object")
        return

    variant_id = backend_entry.get("variant_id")
    if not isinstance(variant_id, str) or not SLUG_RE.match(variant_id):
        errors.append(f"{prefix}.variant_id: invalid slug {variant_id!r}")

    backend_kind = backend_entry.get("backend")
    if backend_kind not in BACKENDS:
        errors.append(
            f"{prefix}.backend: must be one of {sorted(BACKENDS)} (got {backend_kind!r})"
        )

    arch = backend_entry.get("arch")
    if arch not in ARCHES:
        errors.append(f"{prefix}.arch: must be one of {sorted(ARCHES)} (got {arch!r})")

    memory_kind = backend_entry.get("memory_kind")
    if memory_kind not in MEMORY_KINDS:
        errors.append(
            f"{prefix}.memory_kind: must be one of {sorted(MEMORY_KINDS)} (got {memory_kind!r})"
        )

    if workload_class == "cpu_microvm":
        if backend_kind != "cpu_microvm":
            errors.append(
                f"{prefix}.backend: cpu_microvm workload requires backend 'cpu_microvm' (got {backend_kind!r})"
            )
        if memory_kind != "system_ram":
            errors.append(
                f"{prefix}.memory_kind: cpu_microvm workload requires 'system_ram' (got {memory_kind!r})"
            )
    elif workload_class in {"gpu_inference", "gpu_training"}:
        if backend_kind == "cpu_microvm":
            errors.append(
                f"{prefix}.backend: {workload_class} workload cannot use 'cpu_microvm' backend"
            )

    if backend_kind == "metal_native_sandbox":
        if arch != "aarch64":
            errors.append(f"{prefix}.arch: metal_native_sandbox requires 'aarch64'")
        if memory_kind != "unified_ram":
            errors.append(
                f"{prefix}.memory_kind: metal_native_sandbox requires 'unified_ram'"
            )

    _validate_runtime(
        backend_entry.get("runtime"),
        backend_entry.get("runtime_image_digest"),
        backend_kind,
        arch,
        workload_class,
        prefix,
        repo_root,
        errors,
    )

    recipe_id = backend_entry.get("recipe_id")
    if recipe_id is not None:
        if not isinstance(recipe_id, str) or not recipe_id:
            errors.append(f"{prefix}.recipe_id: must be a non-empty string or null")
        elif recipe_id not in recipes_index:
            errors.append(
                f"{prefix}.recipe_id: {recipe_id!r} not found in repo root recipes.json"
            )
        else:
            recipe = recipes_index[recipe_id]
            recipe_weights = recipe.get("weights_repo")
            if (
                isinstance(recipe_weights, str)
                and isinstance(model_source, dict)
                and isinstance(model_source.get("repo_id"), str)
                and recipe_weights != model_source["repo_id"]
            ):
                errors.append(
                    f"{prefix}.recipe_id: recipe {recipe_id!r} uses weights_repo "
                    f"{recipe_weights!r} != manifest model_source.repo_id "
                    f"{model_source['repo_id']!r}"
                )

    # Backend-specific required hardware/runtime gates
    if backend_kind == "cuda_nvml":
        for field in ("min_driver_version", "min_cuda_version"):
            val = backend_entry.get(field)
            if not isinstance(val, str) or not VERSION_RE.match(val):
                errors.append(
                    f"{prefix}.{field}: cuda_nvml requires version string (got {val!r})"
                )
        cap = backend_entry.get("min_compute_capability")
        if not isinstance(cap, str) or not COMPUTE_CAP_RE.match(cap):
            errors.append(
                f"{prefix}.min_compute_capability: cuda_nvml requires 'X.Y' string (got {cap!r})"
            )
    elif backend_kind == "rocm_hip":
        rocm_ver = backend_entry.get("min_rocm_version")
        if not isinstance(rocm_ver, str) or not VERSION_RE.match(rocm_ver):
            errors.append(
                f"{prefix}.min_rocm_version: rocm_hip requires version string (got {rocm_ver!r})"
            )
        targets = backend_entry.get("rocm_gfx_targets")
        if not isinstance(targets, list) or not targets:
            errors.append(
                f"{prefix}.rocm_gfx_targets: rocm_hip requires non-empty list of gfx targets"
            )
        else:
            for idx, tgt in enumerate(targets):
                if not isinstance(tgt, str) or not ROCM_GFX_RE.match(tgt):
                    errors.append(
                        f"{prefix}.rocm_gfx_targets[{idx}]: invalid gfx target {tgt!r}"
                    )
    elif backend_kind == "metal_native_sandbox":
        macos_ver = backend_entry.get("min_macos_version")
        if not isinstance(macos_ver, str) or not VERSION_RE.match(macos_ver):
            errors.append(
                f"{prefix}.min_macos_version: metal_native_sandbox requires version string (got {macos_ver!r})"
            )
    elif backend_kind == "cpu_microvm":
        if not isinstance(backend_entry.get("requires_kvm"), bool):
            errors.append(
                f"{prefix}.requires_kvm: cpu_microvm requires boolean requires_kvm"
            )

    min_vcpu = backend_entry.get("min_vcpu")
    if not _is_strict_int(min_vcpu) or min_vcpu < 1:
        errors.append(f"{prefix}.min_vcpu: must be integer >= 1")

    min_sys_ram = backend_entry.get("min_system_ram_bytes")
    if not _is_strict_int(min_sys_ram) or min_sys_ram <= 0:
        errors.append(f"{prefix}.min_system_ram_bytes: must be integer > 0")

    disk_fp = backend_entry.get("disk_footprint_bytes")
    if not _is_strict_int(disk_fp) or disk_fp <= 0:
        errors.append(f"{prefix}.disk_footprint_bytes: must be integer > 0")

    min_disk = backend_entry.get("min_disk_bytes")
    if not _is_strict_int(min_disk) or min_disk <= 0:
        errors.append(f"{prefix}.min_disk_bytes: must be integer > 0")
    elif _is_strict_int(disk_fp) and min_disk < disk_fp:
        errors.append(
            f"{prefix}.min_disk_bytes: must be >= disk_footprint_bytes ({min_disk} < {disk_fp})"
        )

    env_defaults = backend_entry.get("env_defaults")
    if not isinstance(env_defaults, dict):
        errors.append(f"{prefix}.env_defaults: must be an object")
    else:
        for env_key, env_val in env_defaults.items():
            if not isinstance(env_key, str) or not env_key:
                errors.append(f"{prefix}.env_defaults: key must be non-empty string")
                continue
            if SECRET_ENV_KEY_RE.search(env_key):
                errors.append(
                    f"{prefix}.env_defaults.{env_key}: secret-like env key forbidden"
                )
            if not isinstance(env_val, str):
                errors.append(
                    f"{prefix}.env_defaults.{env_key}: value must be a string"
                )
            elif SECRET_ENV_VALUE_RE.search(env_val):
                errors.append(
                    f"{prefix}.env_defaults.{env_key}: secret-like env value forbidden"
                )

    profiles = backend_entry.get("context_profiles")
    if not isinstance(profiles, list) or not profiles:
        errors.append(f"{prefix}.context_profiles: must be a non-empty list")
        return

    seen_ctx: set[int] = set()
    ordered_mem: list[tuple[int, int]] = []
    for p_idx, prof in enumerate(profiles):
        p_prefix = f"{prefix}.context_profiles[{p_idx}]"
        if not isinstance(prof, dict):
            errors.append(f"{p_prefix}: must be an object")
            continue

        ctx_len = prof.get("context_length")
        if not _is_strict_int(ctx_len) or ctx_len < 0:
            errors.append(f"{p_prefix}.context_length: must be integer >= 0")
        else:
            if workload_class in {"gpu_inference", "gpu_training"} and ctx_len < 1:
                errors.append(
                    f"{p_prefix}.context_length: GPU workload requires context_length >= 1"
                )
            if ctx_len in seen_ctx:
                errors.append(
                    f"{p_prefix}.context_length: duplicate context_length {ctx_len}"
                )
            seen_ctx.add(ctx_len)

        gpu_count = prof.get("gpu_count")
        if not _is_strict_int(gpu_count) or gpu_count < 0:
            errors.append(f"{p_prefix}.gpu_count: must be integer >= 0")
        elif workload_class == "cpu_microvm" and gpu_count != 0:
            errors.append(
                f"{p_prefix}.gpu_count: cpu_microvm requires gpu_count == 0 (got {gpu_count})"
            )
        elif workload_class in {"gpu_inference", "gpu_training"} and gpu_count < 1:
            errors.append(
                f"{p_prefix}.gpu_count: {workload_class} requires gpu_count >= 1 (got {gpu_count})"
            )

        for pos_field in (
            "min_working_memory_bytes_per_device",
            "min_host_ram_bytes",
            "min_vcpus",
            "recommended_max_running_requests",
        ):
            val = prof.get(pos_field)
            if not _is_strict_int(val) or val < 1:
                errors.append(f"{p_prefix}.{pos_field}: must be integer >= 1")

        prof_host_ram = prof.get("min_host_ram_bytes")
        if (
            _is_strict_int(prof_host_ram)
            and _is_strict_int(min_sys_ram)
            and prof_host_ram < min_sys_ram
        ):
            errors.append(
                f"{p_prefix}.min_host_ram_bytes: must be >= backend.min_system_ram_bytes "
                f"({prof_host_ram} < {min_sys_ram})"
            )

        prof_vcpus = prof.get("min_vcpus")
        if (
            _is_strict_int(prof_vcpus)
            and _is_strict_int(min_vcpu)
            and prof_vcpus < min_vcpu
        ):
            errors.append(
                f"{p_prefix}.min_vcpus: must be >= backend.min_vcpu "
                f"({prof_vcpus} < {min_vcpu})"
            )

        prof_dev_mem = prof.get("min_working_memory_bytes_per_device")
        if _is_strict_int(ctx_len) and _is_strict_int(prof_dev_mem):
            ordered_mem.append((ctx_len, prof_dev_mem))

    # Working memory per device must be monotonically non-decreasing as context_length rises
    ordered_mem.sort(key=lambda pair: pair[0])
    for (prev_ctx, prev_mem), (curr_ctx, curr_mem) in zip(
        ordered_mem, ordered_mem[1:]
    ):
        if curr_mem < prev_mem:
            errors.append(
                f"{prefix}.context_profiles: min_working_memory_bytes_per_device must be "
                f"non-decreasing as context_length rises "
                f"(ctx={curr_ctx}: {curr_mem} < ctx={prev_ctx}: {prev_mem})"
            )

    if _is_strict_int(default_context_length) and default_context_length not in seen_ctx:
        errors.append(
            f"{prefix}.context_profiles: must contain default_context_length={default_context_length}"
        )


def _normalize_recipes_arg(
    repo_root: Path,
    known_recipes: set[str] | dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    if known_recipes is None:
        return load_recipes_index(repo_root / "recipes.json")
    if isinstance(known_recipes, dict):
        return known_recipes
    return {rid: {"id": rid} for rid in known_recipes}


def validate_manifest(
    manifest: Any,
    *,
    index: int = 0,
    repo_root: Path = REPO_ROOT,
    known_recipes: set[str] | dict[str, dict[str, Any]] | None = None,
    verify_digests: bool = True,
) -> list[str]:
    """Validate a single compute manifest entry. Returns list of error strings."""
    errors: list[str] = []
    prefix = f"manifests[{index}]"
    if not isinstance(manifest, dict):
        return [f"{prefix}: must be an object"]

    mid = manifest.get("id")
    if not isinstance(mid, str) or not SLUG_RE.match(mid):
        errors.append(f"{prefix}.id: invalid manifest slug {mid!r}")
    else:
        prefix = f"manifests[{mid}]"

    recipes_index = _normalize_recipes_arg(repo_root, known_recipes)

    workload_class = manifest.get("workload_class")
    if workload_class not in WORKLOAD_CLASSES:
        errors.append(
            f"{prefix}.workload_class: must be one of {sorted(WORKLOAD_CLASSES)} (got {workload_class!r})"
        )

    # Model source & model_digest invariants
    model_source = manifest.get("model_source")
    model_digest = manifest.get("model_digest")
    if workload_class == "cpu_microvm":
        if model_digest is not None:
            errors.append(
                f"{prefix}.model_digest: MUST be null for cpu_microvm (got {model_digest!r})"
            )
        if model_source is not None:
            errors.append(
                f"{prefix}.model_source: MUST be null for cpu_microvm (got {model_source!r})"
            )
    elif workload_class in {"gpu_inference", "gpu_training"}:
        if not isinstance(model_source, dict):
            errors.append(
                f"{prefix}.model_source: required object for {workload_class}"
            )
        else:
            repo_id = model_source.get("repo_id")
            revision = model_source.get("revision")
            weight_format = model_source.get("weight_format")
            if not isinstance(repo_id, str) or not HF_REPO_RE.match(repo_id):
                errors.append(
                    f"{prefix}.model_source.repo_id: invalid HF repo_id {repo_id!r}"
                )
            if not isinstance(revision, str) or not HF_REVISION_SHA_RE.match(revision):
                errors.append(
                    f"{prefix}.model_source.revision: must be a pinned 40-hex commit SHA "
                    f"(mutable refs like 'main'/'HEAD'/tags forbidden, got {revision!r})"
                )
            if not isinstance(weight_format, str) or not weight_format:
                errors.append(
                    f"{prefix}.model_source.weight_format: must be non-empty string"
                )
        if not isinstance(model_digest, str) or not SHA256_RE.match(model_digest):
            errors.append(
                f"{prefix}.model_digest: required sha256:<64hex> for {workload_class} (got {model_digest!r})"
            )
        elif (
            verify_digests
            and isinstance(model_source, dict)
            and all(
                isinstance(model_source.get(k), str) and model_source.get(k)
                for k in ("repo_id", "revision", "weight_format")
            )
        ):
            expected_md = compute_model_digest(model_source)
            if model_digest != expected_md:
                errors.append(
                    f"{prefix}.model_digest: canonical digest mismatch "
                    f"({model_digest!r} != {expected_md!r})"
                )

    display_name = manifest.get("display_name")
    if not isinstance(display_name, str) or not display_name.strip():
        errors.append(f"{prefix}.display_name: must be a non-empty string")

    summary = manifest.get("summary")
    if not isinstance(summary, str) or not summary.strip() or "\n" in summary:
        errors.append(f"{prefix}.summary: must be a single-line non-empty string")

    license_spdx = manifest.get("license_spdx")
    if license_spdx not in ALLOWED_LICENSES_SPDX:
        errors.append(
            f"{prefix}.license_spdx: must be permissive commercial SPDX "
            f"{sorted(ALLOWED_LICENSES_SPDX)} (got {license_spdx!r})"
        )

    artifact_class = manifest.get("artifact_class")
    if artifact_class not in ARTIFACT_CLASSES:
        errors.append(
            f"{prefix}.artifact_class: must be one of {sorted(ARTIFACT_CLASSES)} (got {artifact_class!r})"
        )

    default_data_tier = manifest.get("default_data_tier")
    if default_data_tier not in DATA_TIERS:
        errors.append(
            f"{prefix}.default_data_tier: must be one of {sorted(DATA_TIERS)} (got {default_data_tier!r})"
        )

    capabilities = manifest.get("capabilities")
    if not isinstance(capabilities, list) or not capabilities:
        errors.append(f"{prefix}.capabilities: must be a non-empty list")
    else:
        if len(set(capabilities)) != len(capabilities):
            errors.append(f"{prefix}.capabilities: duplicate entries forbidden")
        for cap in capabilities:
            if cap not in CAPABILITIES:
                errors.append(
                    f"{prefix}.capabilities: unknown capability {cap!r}"
                )

    endpoints = manifest.get("supported_endpoints")
    if not isinstance(endpoints, list) or not endpoints:
        errors.append(f"{prefix}.supported_endpoints: must be a non-empty list")
    else:
        if len(set(endpoints)) != len(endpoints):
            errors.append(f"{prefix}.supported_endpoints: duplicate entries forbidden")
        for ep in endpoints:
            if ep not in SUPPORTED_ENDPOINTS:
                errors.append(
                    f"{prefix}.supported_endpoints: unknown endpoint {ep!r}"
                )

    default_ctx = manifest.get("default_context_length")
    if not _is_strict_int(default_ctx) or default_ctx < 0:
        errors.append(f"{prefix}.default_context_length: must be integer >= 0")
    elif workload_class == "cpu_microvm" and default_ctx != 0:
        errors.append(
            f"{prefix}.default_context_length: cpu_microvm must use 0 (got {default_ctx})"
        )
    elif workload_class in {"gpu_inference", "gpu_training"} and default_ctx < 1:
        errors.append(
            f"{prefix}.default_context_length: {workload_class} must be >= 1"
        )

    serve = manifest.get("serve")
    if not isinstance(serve, dict):
        errors.append(f"{prefix}.serve: must be an object")
    else:
        port = serve.get("port")
        if not _is_strict_int(port) or not (1 <= port <= 65535):
            errors.append(f"{prefix}.serve.port: must be integer in 1..=65535")
        _validate_safe_relative_path(
            serve.get("health_path"), f"{prefix}.serve.health_path", errors
        )
        for t_field in ("image_build_timeout_secs", "startup_timeout_secs"):
            t_val = serve.get(t_field)
            if not _is_strict_int(t_val) or t_val <= 0:
                errors.append(f"{prefix}.serve.{t_field}: must be integer > 0")

    backends = manifest.get("backends")
    if not isinstance(backends, list) or not backends:
        errors.append(f"{prefix}.backends: must be a non-empty list")
    else:
        seen_variants: set[str] = set()
        for b_idx, backend_entry in enumerate(backends):
            b_prefix = f"{prefix}.backends[{b_idx}]"
            if isinstance(backend_entry, dict) and isinstance(
                backend_entry.get("variant_id"), str
            ):
                vid = backend_entry["variant_id"]
                if vid in seen_variants:
                    errors.append(f"{prefix}.backends: duplicate variant_id {vid!r}")
                seen_variants.add(vid)
                b_prefix = f"{prefix}.backends[{vid}]"
            _validate_backend(
                backend_entry,
                workload_class,
                model_source,
                default_ctx,
                b_prefix,
                repo_root,
                recipes_index,
                errors,
            )

    smoke_probe = manifest.get("smoke_probe")
    if not isinstance(smoke_probe, dict):
        errors.append(f"{prefix}.smoke_probe: must be an object")
    else:
        _validate_safe_relative_path(
            smoke_probe.get("endpoint"), f"{prefix}.smoke_probe.endpoint", errors
        )
        method = smoke_probe.get("method")
        if method not in PROBE_METHODS:
            errors.append(
                f"{prefix}.smoke_probe.method: must be 'GET' or 'POST' (got {method!r})"
            )
        req_body = smoke_probe.get("request_body")
        if req_body is not None and not isinstance(req_body, dict):
            errors.append(
                f"{prefix}.smoke_probe.request_body: must be an object or null"
            )
        if method == "GET" and req_body is not None:
            errors.append(
                f"{prefix}.smoke_probe.request_body: GET probe must have null request_body"
            )
        endpoint_val = smoke_probe.get("endpoint")
        if (
            method == "POST"
            and isinstance(endpoint_val, str)
            and "completions" in endpoint_val
        ):
            if not isinstance(req_body, dict):
                errors.append(
                    f"{prefix}.smoke_probe.request_body: POST completions probe requires request_body object with max_tokens in 1..=64"
                )
            else:
                max_tokens = req_body.get("max_tokens")
                if not _is_strict_int(max_tokens) or not (1 <= max_tokens <= 64):
                    errors.append(
                        f"{prefix}.smoke_probe.request_body.max_tokens: POST completions probe requires integer max_tokens in 1..=64 (got {max_tokens!r})"
                    )
        timeout = smoke_probe.get("timeout_secs")
        if not _is_strict_int(timeout) or not (1 <= timeout <= 60):
            errors.append(
                f"{prefix}.smoke_probe.timeout_secs: must be integer in 1..=60"
            )
        expect_status = smoke_probe.get("expect_http_status")
        if not _is_strict_int(expect_status) or not (200 <= expect_status <= 299):
            errors.append(
                f"{prefix}.smoke_probe.expect_http_status: must be integer in 200..=299"
            )
        expect_paths = smoke_probe.get("expect_json_paths")
        if (
            not isinstance(expect_paths, list)
            or not expect_paths
            or not all(isinstance(p, str) and p.strip() for p in expect_paths)
        ):
            errors.append(
                f"{prefix}.smoke_probe.expect_json_paths: must be non-empty list of strings"
            )

    workload_digest = manifest.get("workload_digest")
    if not isinstance(workload_digest, str) or not SHA256_RE.match(workload_digest):
        errors.append(
            f"{prefix}.workload_digest: must match sha256:<64hex> (got {workload_digest!r})"
        )
    elif verify_digests:
        expected_wd = compute_workload_digest(manifest)
        if workload_digest != expected_wd:
            errors.append(
                f"{prefix}.workload_digest: canonical digest mismatch "
                f"({workload_digest!r} != {expected_wd!r})"
            )

    return errors


def validate_catalog(
    catalog: Any,
    *,
    repo_root: Path = REPO_ROOT,
    known_recipes: set[str] | dict[str, dict[str, Any]] | None = None,
    verify_digests: bool = True,
) -> list[str]:
    """Validate an entire `arca-compute-manifest-v1` catalog document."""
    errors: list[str] = []
    if not isinstance(catalog, dict):
        return ["catalog root must be a JSON object"]

    if catalog.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version: expected {SCHEMA_VERSION!r}, got {catalog.get('schema_version')!r}"
        )

    revision = catalog.get("revision")
    if not _is_strict_int(revision) or revision < 1:
        errors.append(f"revision: must be integer >= 1 (got {revision!r})")

    generated_at = catalog.get("generated_at")
    if not isinstance(generated_at, str) or not RFC3339_UTC_RE.match(generated_at):
        errors.append(
            f"generated_at: must be UTC RFC 3339 timestamp ending with 'Z' (got {generated_at!r})"
        )
    else:
        try:
            datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
        except ValueError as exc:
            errors.append(f"generated_at: invalid ISO timestamp: {exc}")

    manifests = catalog.get("manifests")
    if not isinstance(manifests, list) or not manifests:
        errors.append("manifests: must be a non-empty list")
        return errors

    recipes_index = _normalize_recipes_arg(repo_root, known_recipes)

    seen_ids: set[str] = set()
    for idx, entry in enumerate(manifests):
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            mid = entry["id"]
            if mid in seen_ids:
                errors.append(f"manifests: duplicate manifest id {mid!r}")
            seen_ids.add(mid)
        errors.extend(
            validate_manifest(
                entry,
                index=idx,
                repo_root=repo_root,
                known_recipes=recipes_index,
                verify_digests=verify_digests,
            )
        )

    catalog_digest = catalog.get("catalog_digest")
    if not isinstance(catalog_digest, str) or not SHA256_RE.match(catalog_digest):
        errors.append(
            f"catalog_digest: must match sha256:<64hex> (got {catalog_digest!r})"
        )
    elif verify_digests:
        expected_cd = compute_catalog_digest(manifests)
        if catalog_digest != expected_cd:
            errors.append(
                f"catalog_digest: canonical digest mismatch "
                f"({catalog_digest!r} != {expected_cd!r})"
            )

    return errors


def recompute_all_digests(
    catalog: dict[str, Any], *, repo_root: Path = REPO_ROOT
) -> dict[str, Any]:
    """Return a deep copy of catalog with all deterministic digests recomputed."""
    updated = copy.deepcopy(catalog)
    for manifest in updated.get("manifests", []):
        if manifest.get("workload_class") == "cpu_microvm":
            manifest["model_source"] = None
            manifest["model_digest"] = None
        elif isinstance(manifest.get("model_source"), dict):
            manifest["model_digest"] = compute_model_digest(manifest["model_source"])

        for backend in manifest.get("backends", []):
            runtime = backend.get("runtime", {})
            kind = runtime.get("kind")
            ref = runtime.get("ref", "")
            if kind == "runner_spec":
                if str(ref) not in KNOWN_RUNNER_SPECS:
                    raise ValueError(
                        f"Unknown logical runner_spec ref (not in KNOWN_RUNNER_SPECS): {ref!r}"
                    )
                runtime["sha256"] = None
                runtime["runner_spec_digest"] = compute_runner_spec_digest(str(ref))
                backend["runtime_image_digest"] = None
            elif kind == "native_binary":
                if "://" in str(ref):
                    raise ValueError(
                        f"native_binary ref must be an in-repo path, not URI: {ref!r}"
                    )
                candidate = _resolve_in_repo_file(str(ref), repo_root)
                if candidate is None or not candidate.is_file():
                    raise FileNotFoundError(
                        f"Cannot hash missing in-repo native_binary ref: {ref!r}"
                    )
                digest = compute_file_digest(candidate)
                runtime.pop("runner_spec_digest", None)
                runtime["sha256"] = digest
                backend["runtime_image_digest"] = digest
            elif kind == "oci":
                match = OCI_PINNED_RE.match(str(ref))
                if not match:
                    raise ValueError(
                        f"OCI ref must be pinned by @sha256:<64hex>: {ref!r}"
                    )
                digest = f"sha256:{match.group(1)}"
                runtime.pop("runner_spec_digest", None)
                runtime["sha256"] = digest
                backend["runtime_image_digest"] = digest

        manifest["workload_digest"] = compute_workload_digest(manifest)

    updated["catalog_digest"] = compute_catalog_digest(updated["manifests"])
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG_PATH,
        help="Path to compute-manifests.json",
    )
    parser.add_argument(
        "--recipes",
        type=Path,
        default=DEFAULT_RECIPES_PATH,
        help="Path to repo root recipes.json",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Fail-closed validation and digest verification",
    )
    mode.add_argument(
        "--write-digests",
        action="store_true",
        help="Recompute deterministic digests in-place and validate",
    )
    args = parser.parse_args(argv)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    recipes_index = load_recipes_index(args.recipes)

    if args.write_digests:
        updated = recompute_all_digests(catalog, repo_root=REPO_ROOT)
        errors = validate_catalog(
            updated, repo_root=REPO_ROOT, known_recipes=recipes_index, verify_digests=True
        )
        if errors:
            print("VALIDATION FAILED AFTER DIGEST COMPUTATION:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        args.catalog.write_text(
            json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"WROTE {args.catalog} ({len(updated['manifests'])} manifests, "
            f"catalog_digest={updated['catalog_digest']})"
        )
        return 0

    errors = validate_catalog(
        catalog, repo_root=REPO_ROOT, known_recipes=recipes_index, verify_digests=True
    )
    if errors:
        print(
            f"COMPUTE MANIFEST VALIDATION FAILED ({len(errors)} errors):",
            file=sys.stderr,
        )
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"OK {args.catalog} verified ({len(catalog['manifests'])} manifests, "
        f"schema={catalog['schema_version']}, catalog_digest={catalog['catalog_digest']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
