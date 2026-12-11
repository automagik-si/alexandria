#!/usr/bin/env python3
"""Unit tests for Alexandria Compute Manifests (`arca-compute-manifest-v1`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import unittest

CATALOG_DIR = Path(__file__).resolve().parent
if str(CATALOG_DIR) not in sys.path:
    sys.path.insert(0, str(CATALOG_DIR))

import validate_compute_manifests as vcm  # noqa: E402


class ComputeManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = json.loads(
            vcm.DEFAULT_CATALOG_PATH.read_text(encoding="utf-8")
        )
        cls.recipes_index = vcm.load_recipes_index(vcm.DEFAULT_RECIPES_PATH)

    def _manifest_by_id(self, manifest_id: str) -> dict:
        for entry in self.catalog["manifests"]:
            if entry["id"] == manifest_id:
                return copy.deepcopy(entry)
        raise KeyError(manifest_id)

    def test_live_catalog_passes_full_validation_and_digests(self) -> None:
        errors = vcm.validate_catalog(
            self.catalog,
            repo_root=vcm.REPO_ROOT,
            known_recipes=self.recipes_index,
            verify_digests=True,
        )
        self.assertEqual(errors, [])
        ids = {m["id"] for m in self.catalog["manifests"]}
        self.assertEqual(
            ids,
            {
                "qwen4-35b-a3b-nvfp4",
                "qwen3-embedding-0.6b",
                "arca-cpu-microvm-standard",
                "qwen4-35b-a3b-rlvr-train",
            },
        )
        qwen4 = self._manifest_by_id("qwen4-35b-a3b-nvfp4")
        sm120 = next(
            b for b in qwen4["backends"] if b["variant_id"] == "cuda-sm120-sglang-nvfp4"
        )
        self.assertEqual(sm120["env_defaults"]["QWEN4_EXPERT_TOP_K"], "16")
        self.assertEqual(sm120["env_defaults"]["W1_NORM_MODE"], "token_alpha")
        self.assertEqual(sm120["env_defaults"]["W1_K_TRAIN"], "8")
        # 32GB RTX 5090 variant runs the verified NVFP4 SGLang recipe (not GGUF Strata)
        rtx5090 = next(
            b
            for b in qwen4["backends"]
            if b["variant_id"] == "cuda-sm120-sglang-nvfp4-32gb"
        )
        self.assertEqual(
            rtx5090["recipe_id"], "qwen4-35b-a3b/rtx-5090-32gb/sglang-nvfp4-s64"
        )
        self.assertEqual(rtx5090["runtime"]["kind"], "native_binary")

    def test_rejects_unpinned_hf_revisions(self) -> None:
        bad_revisions = [
            "main",
            "master",
            "HEAD",
            "v1.0.0",
            "b5e5f103d041",
            "B5E5F103D0413640B83981AF5B9CB932FD0E6D53",
        ]
        for rev in bad_revisions:
            with self.subTest(revision=rev):
                manifest = self._manifest_by_id("qwen4-35b-a3b-nvfp4")
                manifest["model_source"]["revision"] = rev
                errors = vcm.validate_manifest(
                    manifest, known_recipes=self.recipes_index, verify_digests=False
                )
                self.assertTrue(
                    any("pinned 40-hex commit SHA" in err for err in errors),
                    f"expected rejection for revision={rev!r}, got {errors}",
                )

    def test_rejects_mutable_oci_tag_tagged_digest_and_mismatched_oci_digest(
        self,
    ) -> None:
        manifest = self._manifest_by_id("qwen4-35b-a3b-nvfp4")
        backend = manifest["backends"][0]
        good_digest = "sha256:" + "a" * 64

        # Mutable tag must fail closed
        backend["runtime"] = {
            "kind": "oci",
            "ref": "ghcr.io/example/img:latest",
            "sha256": good_digest,
        }
        backend["runtime_image_digest"] = good_digest
        errors = vcm.validate_manifest(
            manifest, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("mutable tags forbidden" in err for err in errors), errors
        )

        # Tagged + digest (:v1@sha256:...) must fail closed
        backend["runtime"] = {
            "kind": "oci",
            "ref": f"ghcr.io/example/img:v1@{good_digest}",
            "sha256": good_digest,
        }
        backend["runtime_image_digest"] = good_digest
        errors = vcm.validate_manifest(
            manifest, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("mutable tags forbidden" in err for err in errors), errors
        )

        # Pinned @sha256 with mismatched runtime.sha256 must fail closed
        backend["runtime"] = {
            "kind": "oci",
            "ref": f"ghcr.io/example/img@{good_digest}",
            "sha256": "sha256:" + "b" * 64,
        }
        backend["runtime_image_digest"] = "sha256:" + "b" * 64
        errors = vcm.validate_manifest(
            manifest, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("OCI digest mismatch" in err for err in errors), errors
        )

        # Properly pinned digest-only ref (and registry:port/repo@sha256:...) passes
        for valid_ref in (
            f"ghcr.io/example/img@{good_digest}",
            f"registry.example.com:5000/org/img@{good_digest}",
        ):
            with self.subTest(ref=valid_ref):
                backend["runtime"] = {
                    "kind": "oci",
                    "ref": valid_ref,
                    "sha256": good_digest,
                }
                backend["runtime_image_digest"] = good_digest
                errors = vcm.validate_manifest(
                    manifest, known_recipes=self.recipes_index, verify_digests=False
                )
                self.assertEqual(errors, [])

    def test_runner_spec_fail_closed_invariants(self) -> None:
        # Unknown runner:// URI rejected
        manifest = self._manifest_by_id("qwen3-embedding-0.6b")
        manifest["backends"][0]["runtime"]["ref"] = "runner://arca/unknown/spec-v99"
        errors = vcm.validate_manifest(
            manifest, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("not in KNOWN_RUNNER_SPECS" in err for err in errors), errors
        )

        # Non-null sha256 or runtime_image_digest rejected on runner_spec
        m_hash = self._manifest_by_id("qwen3-embedding-0.6b")
        fake_digest = "sha256:" + "d" * 64
        m_hash["backends"][0]["runtime"]["sha256"] = fake_digest
        m_hash["backends"][0]["runtime_image_digest"] = fake_digest
        errors = vcm.validate_manifest(
            m_hash, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("runtime.sha256: MUST be null for unpinned runner_spec" in e for e in errors),
            errors,
        )
        self.assertTrue(
            any("runtime_image_digest: MUST be null for unpinned runner_spec" in e for e in errors),
            errors,
        )

        # runner:// URI disguised as native_binary rejected
        m_disguised = self._manifest_by_id("qwen3-embedding-0.6b")
        m_disguised["backends"][0]["runtime"] = {
            "kind": "native_binary",
            "ref": "runner://arca/cuda-embedding-server/qwen3-0.6b-v1",
            "sha256": fake_digest,
        }
        m_disguised["backends"][0]["runtime_image_digest"] = fake_digest
        errors = vcm.validate_manifest(
            m_disguised, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("native_binary must be an in-repo file path" in e for e in errors),
            errors,
        )

        # Tampered runner_spec_digest rejected
        m_rsd = self._manifest_by_id("qwen3-embedding-0.6b")
        m_rsd["backends"][0]["runtime"]["runner_spec_digest"] = fake_digest
        errors = vcm.validate_manifest(
            m_rsd, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("runner_spec_digest: canonical spec digest mismatch" in e for e in errors),
            errors,
        )

    def test_rejects_secret_env_keys_and_secret_env_values(self) -> None:
        forbidden_keys = [
            "API_KEY",
            "HF_TOKEN",
            "DB_SECRET",
            "DATABASE_URL",
            "AUTH_PASSWORD",
            "SENTRY_DSN",
            "CLOUD_CREDENTIAL",
            "TLS_PRIVATE_PATH",
            "AUTH_BEARER",
            "SESSION_COOKIE",
            "custom_api_key",
        ]
        for key in forbidden_keys:
            with self.subTest(env_key=key):
                manifest = self._manifest_by_id("qwen3-embedding-0.6b")
                manifest["backends"][0]["env_defaults"][key] = "redacted"
                errors = vcm.validate_manifest(
                    manifest, known_recipes=self.recipes_index, verify_digests=False
                )
                self.assertTrue(
                    any("secret-like env key forbidden" in err for err in errors),
                    f"expected rejection for {key}, got {errors}",
                )

        # Construct synthetic secret-shaped values dynamically to avoid triggering static scanners
        forbidden_values = [
            "sk-" + "synthetic0123456789",
            "hf_" + "synthetic0123456789",
            "ghp_" + "synthetic0123456789",
            "gho_" + "synthetic0123456789",
            "github_pat_" + "synthetic012345",
            "AKIA" + "0123456789ABCDEF",
            "-----BEGIN " + "RSA PRIVATE KEY-----",
            "Bearer " + "synth.jwt.value",
            "postgresql://svc_user:" + "synthpass@example.com/app",
            "redis://default:" + "synthpass@example.com:6379/0",
        ]
        for idx, value in enumerate(forbidden_values):
            with self.subTest(value_case=idx):
                manifest = self._manifest_by_id("qwen3-embedding-0.6b")
                manifest["backends"][0]["env_defaults"]["SAFE_CONFIG_VAR"] = value
                errors = vcm.validate_manifest(
                    manifest, known_recipes=self.recipes_index, verify_digests=False
                )
                self.assertTrue(
                    any("secret-like env value forbidden" in err for err in errors),
                    f"expected secret-value rejection for case {idx}, got {errors}",
                )

    def test_rejects_ssrf_smoke_probe_control_chars_and_completion_max_tokens(
        self,
    ) -> None:
        bad_endpoints = [
            "http://169.254.169.254/latest",
            "//evil/x",
            "/v1/../secret",
            "/v1/health check",
            "/v1/health?debug=1",
            "/v1/health#frag",
            "/v1/health\x00",
            "/v1/health\x1f",
            "/v1/health\x7f",
        ]
        for endpoint in bad_endpoints:
            with self.subTest(endpoint=endpoint):
                manifest = self._manifest_by_id("arca-cpu-microvm-standard")
                manifest["smoke_probe"]["endpoint"] = endpoint
                errors = vcm.validate_manifest(
                    manifest, known_recipes=self.recipes_index, verify_digests=False
                )
                self.assertTrue(
                    any("smoke_probe.endpoint" in err for err in errors),
                    f"expected path rejection for {endpoint!r}, got {errors}",
                )

        manifest_timeout = self._manifest_by_id("arca-cpu-microvm-standard")
        manifest_timeout["smoke_probe"]["timeout_secs"] = 61
        errors = vcm.validate_manifest(
            manifest_timeout, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("smoke_probe.timeout_secs" in err for err in errors), errors
        )

        manifest_method = self._manifest_by_id("arca-cpu-microvm-standard")
        manifest_method["smoke_probe"]["method"] = "DELETE"
        errors = vcm.validate_manifest(
            manifest_method, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("smoke_probe.method" in err for err in errors), errors
        )

        # POST completions probe requires integer max_tokens in 1..=64
        for bad_max_tokens in (None, 0, 65, True, "8"):
            with self.subTest(max_tokens=bad_max_tokens):
                m_chat = self._manifest_by_id("qwen4-35b-a3b-nvfp4")
                if bad_max_tokens is None:
                    m_chat["smoke_probe"]["request_body"].pop("max_tokens", None)
                else:
                    m_chat["smoke_probe"]["request_body"]["max_tokens"] = bad_max_tokens
                errors = vcm.validate_manifest(
                    m_chat, known_recipes=self.recipes_index, verify_digests=False
                )
                self.assertTrue(
                    any("smoke_probe.request_body.max_tokens" in err for err in errors),
                    f"expected max_tokens rejection for {bad_max_tokens!r}, got {errors}",
                )

    def test_rejects_model_digest_and_gpu_count_mismatches(self) -> None:
        # Missing model_digest on gpu_inference
        gpu_manifest = self._manifest_by_id("qwen3-embedding-0.6b")
        gpu_manifest["model_digest"] = None
        errors = vcm.validate_manifest(
            gpu_manifest, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(any("model_digest" in err for err in errors), errors)

        # Non-null model_digest on cpu_microvm
        cpu_manifest = self._manifest_by_id("arca-cpu-microvm-standard")
        cpu_manifest["model_digest"] = "sha256:" + "c" * 64
        errors = vcm.validate_manifest(
            cpu_manifest, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("MUST be null for cpu_microvm" in err for err in errors), errors
        )

        # gpu_count > 0 on cpu_microvm
        cpu_gpu = self._manifest_by_id("arca-cpu-microvm-standard")
        cpu_gpu["backends"][0]["context_profiles"][0]["gpu_count"] = 1
        errors = vcm.validate_manifest(
            cpu_gpu, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("cpu_microvm requires gpu_count == 0" in err for err in errors),
            errors,
        )

        # gpu_count == 0 on gpu_inference
        gpu_zero = self._manifest_by_id("qwen3-embedding-0.6b")
        gpu_zero["backends"][0]["context_profiles"][0]["gpu_count"] = 0
        errors = vcm.validate_manifest(
            gpu_zero, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("gpu_inference requires gpu_count >= 1" in err for err in errors),
            errors,
        )

    def test_rejects_policy_disk_context_floor_and_backend_violations(self) -> None:
        # Invalid default_data_tier
        m_tier = self._manifest_by_id("qwen3-embedding-0.6b")
        m_tier["default_data_tier"] = "PublicUnrestricted"
        errors = vcm.validate_manifest(
            m_tier, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(any("default_data_tier" in err for err in errors), errors)

        # Non-commercial SPDX license
        m_lic = self._manifest_by_id("qwen3-embedding-0.6b")
        m_lic["license_spdx"] = "CC-BY-NC-4.0"
        errors = vcm.validate_manifest(
            m_lic, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(any("license_spdx" in err for err in errors), errors)

        # min_disk_bytes < disk_footprint_bytes
        m_disk = self._manifest_by_id("qwen3-embedding-0.6b")
        m_disk["backends"][0]["min_disk_bytes"] = (
            m_disk["backends"][0]["disk_footprint_bytes"] - 1
        )
        errors = vcm.validate_manifest(
            m_disk, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any(
                "min_disk_bytes: must be >= disk_footprint_bytes" in err
                for err in errors
            ),
            errors,
        )

        # context_profiles[i].min_host_ram_bytes < backend.min_system_ram_bytes
        m_ram = self._manifest_by_id("qwen3-embedding-0.6b")
        m_ram["backends"][0]["context_profiles"][0]["min_host_ram_bytes"] = (
            m_ram["backends"][0]["min_system_ram_bytes"] - 1
        )
        errors = vcm.validate_manifest(
            m_ram, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any(
                "min_host_ram_bytes: must be >= backend.min_system_ram_bytes" in err
                for err in errors
            ),
            errors,
        )

        # context_profiles[i].min_vcpus < backend.min_vcpu
        m_vcpu = self._manifest_by_id("qwen3-embedding-0.6b")
        m_vcpu["backends"][0]["context_profiles"][0]["min_vcpus"] = (
            m_vcpu["backends"][0]["min_vcpu"] - 1
        )
        errors = vcm.validate_manifest(
            m_vcpu, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("min_vcpus: must be >= backend.min_vcpu" in err for err in errors),
            errors,
        )

        # Decreasing working memory as context_length rises
        m_mono = self._manifest_by_id("qwen3-embedding-0.6b")
        m_mono["backends"][0]["context_profiles"][1][
            "min_working_memory_bytes_per_device"
        ] = (
            m_mono["backends"][0]["context_profiles"][0][
                "min_working_memory_bytes_per_device"
            ]
            - 1
        )
        errors = vcm.validate_manifest(
            m_mono, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("non-decreasing as context_length rises" in err for err in errors),
            errors,
        )

        # Missing min_compute_capability on cuda_nvml
        m_cuda = self._manifest_by_id("qwen4-35b-a3b-nvfp4")
        del m_cuda["backends"][0]["min_compute_capability"]
        errors = vcm.validate_manifest(
            m_cuda, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("min_compute_capability" in err for err in errors), errors
        )

        # Missing rocm_gfx_targets on rocm_hip
        m_rocm = self._manifest_by_id("qwen4-35b-a3b-nvfp4")
        rocm_backend = next(
            b for b in m_rocm["backends"] if b["backend"] == "rocm_hip"
        )
        del rocm_backend["rocm_gfx_targets"]
        errors = vcm.validate_manifest(
            m_rocm, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(any("rocm_gfx_targets" in err for err in errors), errors)

        # Missing requires_kvm on cpu_microvm
        m_kvm = self._manifest_by_id("arca-cpu-microvm-standard")
        del m_kvm["backends"][0]["requires_kvm"]
        errors = vcm.validate_manifest(
            m_kvm, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(any("requires_kvm" in err for err in errors), errors)

    def test_rejects_unknown_recipe_weight_mismatch_and_tampered_digests(
        self,
    ) -> None:
        m_rec = self._manifest_by_id("qwen4-35b-a3b-nvfp4")
        m_rec["backends"][0]["recipe_id"] = "qwen4-35b-a3b/nonexistent/recipe"
        errors = vcm.validate_manifest(
            m_rec, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("not found in repo root recipes.json" in err for err in errors),
            errors,
        )

        # Cross-recipe weight identity mismatch (GGUF recipe inside NVFP4 manifest)
        m_gguf = self._manifest_by_id("qwen4-35b-a3b-nvfp4")
        m_gguf["backends"][2]["recipe_id"] = (
            "qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k"
        )
        errors = vcm.validate_manifest(
            m_gguf, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("uses weights_repo" in err for err in errors),
            errors,
        )

        m_ctx = self._manifest_by_id("qwen3-embedding-0.6b")
        m_ctx["default_context_length"] = 4096
        errors = vcm.validate_manifest(
            m_ctx, known_recipes=self.recipes_index, verify_digests=False
        )
        self.assertTrue(
            any("must contain default_context_length=4096" in err for err in errors),
            errors,
        )

        tampered = copy.deepcopy(self.catalog)
        tampered["manifests"][0]["summary"] = "Tampered summary"
        errors = vcm.validate_catalog(
            tampered,
            repo_root=vcm.REPO_ROOT,
            known_recipes=self.recipes_index,
            verify_digests=True,
        )
        self.assertTrue(
            any("workload_digest: canonical digest mismatch" in e for e in errors),
            errors,
        )
        self.assertTrue(
            any("catalog_digest: canonical digest mismatch" in e for e in errors),
            errors,
        )

    def test_fail_closed_default_helpers(self) -> None:
        self.assertEqual(vcm.resolve_artifact_class({}), "proprietary_weights")
        self.assertEqual(
            vcm.resolve_artifact_class({"artifact_class": None}),
            "proprietary_weights",
        )
        self.assertEqual(
            vcm.resolve_artifact_class({"artifact_class": "open_weights"}),
            "open_weights",
        )
        with self.assertRaises(ValueError):
            vcm.resolve_artifact_class({"artifact_class": "unverified"})

        self.assertEqual(vcm.resolve_default_data_tier({}), "LocalPrivate")
        self.assertEqual(
            vcm.resolve_default_data_tier({"default_data_tier": None}),
            "LocalPrivate",
        )
        self.assertEqual(
            vcm.resolve_default_data_tier({"default_data_tier": "EnterpriseDPA"}),
            "EnterpriseDPA",
        )
        with self.assertRaises(ValueError):
            vcm.resolve_default_data_tier({"default_data_tier": "Public"})


if __name__ == "__main__":
    unittest.main()
