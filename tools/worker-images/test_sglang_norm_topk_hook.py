# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the Watch Your Norms SGLang worker integration."""

import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from sglang_norm_topk_hook import install_w1_topk_hook

IMAGE_DIR = Path(__file__).resolve().parent
W1_ENV = ("QWEN4_EXPERT_TOP_K", "W1_NORM_MODE", "W1_K_TRAIN", "W1_GLOBAL_ALPHA")


class Tensor:
    """Row-major tensor stub with a writable column-slice view."""

    dtype = float
    ndim = 2

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def float(self):
        return self

    def to(self, dtype):
        return self

    def topk(self, k, dim=-1):
        assert dim == -1
        return SimpleNamespace(values=Tensor([sorted(row, reverse=True)[:k] for row in self.rows]))

    def sum(self, dim, keepdim):
        assert dim == -1 and keepdim
        return Tensor([[sum(row)] for row in self.rows])

    def clamp_min(self, minimum):
        return Tensor([[max(row[0], minimum)] for row in self.rows])

    def __truediv__(self, other):
        return Tensor([[row[0] / divisor[0]] for row, divisor in zip(self.rows, other.rows, strict=True)])

    def __getitem__(self, index):
        rows, columns = index
        assert rows == slice(None) and columns.start is None and columns.step is None
        return SimpleNamespace(mul_=lambda scale: self.mul_columns(columns.stop, scale))

    def mul_columns(self, stop, scale):
        for i, row in enumerate(self.rows):
            multiplier = scale.rows[i][0] if isinstance(scale, Tensor) else scale
            for j in range(stop):
                row[j] *= multiplier


def softmax(tensor, dim):
    assert dim == -1
    rows = []
    for row in tensor.rows:
        exponentials = [math.exp(value - max(row)) for value in row]
        total = sum(exponentials)
        rows.append([value / total for value in exponentials])
    return Tensor(rows)


class HookTests(unittest.TestCase):
    def setUp(self):
        env_patch = patch.dict(os.environ)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        for key in W1_ENV:
            os.environ.pop(key, None)

        class TopK:
            def __init__(self, routed, shared=0, *, appended_shared=0, shared_attr=None):
                num_shared = shared if shared_attr is None else shared_attr
                self.topk_config = SimpleNamespace(top_k=routed + max(0, shared))
                if num_shared is not False:
                    self.topk_config.num_shared_topk_slots = num_shared
                total_shared = max(0, shared) + appended_shared
                self.out = SimpleNamespace(
                    topk_weights=Tensor([[0.25] * routed + [0.625] * total_shared, [0.5] * routed + [-0.5] * total_shared]),
                )

            def forward_cuda(self, hidden_states, router_logits, *, num_token_non_padded=None):
                self.forwarded_argument = num_token_non_padded
                return self.out

            def forward_native(self, hidden_states, router_logits, *, num_token_non_padded=None):
                self.forwarded_argument = num_token_non_padded
                return self.out

        self.topk = TopK
        self.logits = Tensor([[math.log(n) for n in range(1, 17)], [0.0] * 16])
        torch = ModuleType("torch")
        torch.softmax = Mock(side_effect=softmax)
        self.softmax = torch.softmax
        stubs = {"torch": torch}
        for name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.moe"):
            stubs[name] = ModuleType(name)
            stubs[name].__path__ = []
        topk_module = stubs["sglang.srt.layers.moe.topk"] = ModuleType("sglang.srt.layers.moe.topk")
        topk_module.TopK = TopK
        modules_patch = patch.dict(sys.modules, stubs)
        modules_patch.start()
        self.addCleanup(modules_patch.stop)

    def assert_scaled(self, routed, alphas, *, shared=0, appended_shared=0, shared_attr=None, method="forward_cuda"):
        router = self.topk(routed, shared, appended_shared=appended_shared, shared_attr=shared_attr)
        weights = router.out.topk_weights
        total_shared = max(0, shared) + appended_shared
        out = getattr(router, method)(None, self.logits, num_token_non_padded=2)
        self.assertIs(out, router.out)
        self.assertIs(out.topk_weights, weights)
        self.assertEqual(router.forwarded_argument, 2)
        self.assertEqual(weights.shape, (2, routed + total_shared))
        for row, baseline, alpha in zip(weights.rows, (0.25, 0.5), alphas, strict=True):
            for weight in row[:routed]:
                self.assertAlmostEqual(weight, baseline * alpha, places=14)
        self.assertEqual([row[routed:] for row in weights.rows], [[0.625] * total_shared, [-0.5] * total_shared])

    def test_token_alpha_reduction(self):
        os.environ["W1_NORM_MODE"] = "token_alpha"
        self.assertTrue(install_w1_topk_hook())
        self.assert_scaled(4, (58 / 100, 4 / 8))

    def test_token_alpha_identity_skips_tensor_work(self):
        os.environ["W1_NORM_MODE"] = "token_alpha"
        self.assertTrue(install_w1_topk_hook())
        router = self.topk(8, shared=1)
        self.assertEqual(router.topk_config.top_k, 9)
        self.assertEqual(router.topk_config.num_shared_topk_slots, 1)
        weights = router.out.topk_weights
        before = [row.copy() for row in weights.rows]
        with patch.object(weights, "mul_columns", wraps=weights.mul_columns) as scale:
            self.assertIs(router.forward_cuda(None, self.logits).topk_weights, weights)
        scale.assert_not_called()
        self.assertEqual(weights.shape, (2, 9))
        self.assertEqual(weights.rows, before)
        self.softmax.assert_not_called()

    def test_token_alpha_expansion(self):
        os.environ["W1_NORM_MODE"] = "token_alpha"
        self.assertTrue(install_w1_topk_hook())
        self.assert_scaled(16, (136 / 100, 16 / 8), method="forward_native")

    def test_token_alpha_keeps_fused_shared_experts(self):
        os.environ["W1_NORM_MODE"] = "token_alpha"
        self.assertTrue(install_w1_topk_hook())
        router = self.topk(16, shared=1)
        self.assertEqual(router.topk_config.top_k, 17)
        self.assertEqual(router.topk_config.num_shared_topk_slots, 1)
        out = router.forward_cuda(None, self.logits, num_token_non_padded=2)
        weights = out.topk_weights
        self.assertEqual(weights.shape, (2, 17))
        for row, baseline, alpha in zip(weights.rows, (0.25, 0.5), (136 / 100, 16 / 8), strict=True):
            for weight in row[:16]:
                self.assertAlmostEqual(weight, baseline * alpha, places=14)
        self.assertEqual([row[16:] for row in weights.rows], [[0.625], [-0.5]])

    def test_token_alpha_keeps_appended_shared_and_guards_shared_slots(self):
        os.environ["W1_NORM_MODE"] = "token_alpha"
        self.assertTrue(install_w1_topk_hook())
        self.assert_scaled(16, (136 / 100, 16 / 8), shared=0, appended_shared=1)
        self.assert_scaled(16, (136 / 100, 16 / 8), shared=0, appended_shared=1, shared_attr=-2)
        self.assert_scaled(16, (136 / 100, 16 / 8), shared=0, appended_shared=1, shared_attr=False)

    def test_global_alpha_keeps_fused_shared_experts(self):
        os.environ.update(W1_NORM_MODE="global_alpha", W1_GLOBAL_ALPHA="1.25")
        self.assertTrue(install_w1_topk_hook())
        self.assert_scaled(8, (1.25, 1.25), shared=2, method="forward_native")
        self.softmax.assert_not_called()

    def test_inactive_modes_leave_topk_unpatched(self):
        original = self.topk.forward_cuda, self.topk.forward_native
        for mode in (None, "off", "standard"):
            with self.subTest(mode=mode):
                if mode is not None:
                    os.environ["W1_NORM_MODE"] = mode
                self.assertFalse(install_w1_topk_hook())
                self.assertEqual((self.topk.forward_cuda, self.topk.forward_native), original)

    def test_double_install_is_idempotent(self):
        os.environ["W1_NORM_MODE"] = "token_alpha"
        with patch("builtins.print") as startup_log:
            self.assertTrue(install_w1_topk_hook())
            wrapped = self.topk.forward_cuda, self.topk.forward_native
            self.assertTrue(install_w1_topk_hook())
        startup_log.assert_called_once_with(
            "[W1-Hook] Installed Watch Your Norms TopK hook (mode=token_alpha, k_train=8, global_alpha=1.0)",
            flush=True,
        )
        self.assertEqual((self.topk.forward_cuda, self.topk.forward_native), wrapped)
        self.assert_scaled(4, (58 / 100, 4 / 8))

    def test_sitecustomize_installs_only_for_active_modes(self):
        sitecustomize = IMAGE_DIR / "w1_sitecustomize" / "sitecustomize.py"
        for mode in (None, "off", "standard", "invalid", "token_alpha", "global_alpha"):
            with self.subTest(mode=mode), patch("sglang_norm_topk_hook.install_w1_topk_hook") as install:
                if mode is not None:
                    os.environ["W1_NORM_MODE"] = mode
                runpy.run_path(str(sitecustomize))
                if mode in ("token_alpha", "global_alpha"):
                    install.assert_called_once_with()
                else:
                    install.assert_not_called()


class EntrypointTests(unittest.TestCase):
    RECIPES = (
        "cmp-170hx-64gb/sglang-sm80-bf16kv",
        "rtx-pro-6000-maxq-96gb/sglang-nvfp4-s128",
        "rtx-pro-5000-48gb/sglang-nvfp4-s64",
        "rtx-5090-32gb/sglang-nvfp4-s64",
        "rtx-5090-32gb/sglang-voice-8k-bf16kv",
        "rtx-pro-6000-maxq-96gb/sglang-voice-16k-bf16kv",
    )

    def setUp(self):
        self.entrypoint = str(IMAGE_DIR / "entrypoint.sh")
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "config.json").write_text("{}", encoding="utf-8")
        launcher = root / "python3"
        launcher.write_text(
            f"#!{sys.executable} -S\n"
            "import json, os, sys\n"
            "if sys.argv[1:] == ['-']:\n"
            "    sys.stdin.read()\n"
            "else:\n"
            "    print(json.dumps({'argv': sys.argv[1:], 'path': os.environ.get('PYTHONPATH'),\n"
            "                      'mode': os.environ.get('W1_NORM_MODE'),\n"
            "                      'k_train': os.environ.get('W1_K_TRAIN'),\n"
            "                      'global_alpha': os.environ.get('W1_GLOBAL_ALPHA')}))\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        self.base_pythonpath = str(root / "existing-pythonpath")
        self.env = {
            "PATH": f"{root}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": self.base_pythonpath,
            "DATA_DIR": str(root),
            "MODEL_DIR": str(root),
            "TORCHINDUCTOR_CACHE_DIR": str(root / "inductor"),
            "TRITON_CACHE_DIR": str(root / "triton"),
        }

    def launch(self, recipe, **settings):
        return subprocess.run(
            ["bash", self.entrypoint],
            env={**self.env, "RECIPE_ID": f"qwen4-35b-a3b/{recipe}", **settings},
            capture_output=True,
            text=True,
            timeout=5,
        )

    def assert_launch(self, proc, *, top_k, mode, hook_active):
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        launch = json.loads(proc.stdout.splitlines()[-1])
        args = launch["argv"]
        self.assertEqual(args[:2], ["-m", "sglang.launch_server"])
        self.assertEqual(args.count("--json-model-override-args"), 1)
        override = json.loads(args[args.index("--json-model-override-args") + 1])
        self.assertEqual(override, {"text_config": {"num_experts_per_tok": top_k}})
        self.assertEqual(launch["mode"], mode)
        self.assertEqual(launch["k_train"], "8")
        self.assertEqual(launch["global_alpha"], "1.0")
        path = launch["path"].split(os.pathsep)
        if hook_active:
            hook_root = Path(path[1])
            self.assertIn(hook_root, (Path("/opt/arca"), IMAGE_DIR))
            self.assertEqual(Path(path[0]), hook_root / "w1_sitecustomize")
            self.assertEqual(path[2:], [self.base_pythonpath])
        else:
            self.assertEqual(path, [self.base_pythonpath])
        return args

    def test_entrypoint_syntax(self):
        subprocess.run(["bash", "-n", self.entrypoint], check=True)

    def test_all_qwen4_sglang_recipes_pass_top_k_and_hook(self):
        for recipe in self.RECIPES:
            with self.subTest(recipe=recipe):
                args = self.assert_launch(self.launch(recipe), top_k=16, mode="token_alpha", hook_active=True)
                self.assertFalse(any(arg.startswith("--speculative-") for arg in args), args)

    def test_opt_out_keeps_top_k_override_without_startup_hook(self):
        for mode in ("off", "standard"):
            with self.subTest(mode=mode):
                proc = self.launch(self.RECIPES[0], QWEN4_EXPERT_TOP_K="8", W1_NORM_MODE=mode)
                self.assert_launch(proc, top_k=8, mode=mode, hook_active=False)

    def test_speculative_disabled_values_omit_flags(self):
        for value in ("", "off", "OFF", "none", "NONE"):
            with self.subTest(algorithm=value):
                proc = self.launch(self.RECIPES[0], QWEN4_SPECULATIVE_ALGORITHM=value)
                args = self.assert_launch(proc, top_k=16, mode="token_alpha", hook_active=True)
                self.assertFalse(any(arg.startswith("--speculative-") for arg in args), args)

    def test_speculative_nextn_defaults_and_draft_model_path(self):
        proc = self.launch(self.RECIPES[0], QWEN4_SPECULATIVE_ALGORITHM="NEXTN")
        args = self.assert_launch(proc, top_k=16, mode="token_alpha", hook_active=True)
        self.assertEqual(
            args[-8:],
            [
                "--speculative-algorithm",
                "NEXTN",
                "--speculative-num-steps",
                "3",
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                "4",
            ],
        )
        self.assertNotIn("--speculative-draft-model-path", args)

        proc_custom = self.launch(
            self.RECIPES[1],
            QWEN4_SPECULATIVE_ALGORITHM="eagle3",
            QWEN4_SPECULATIVE_NUM_STEPS="5",
            QWEN4_SPECULATIVE_EAGLE_TOPK="2",
            QWEN4_SPECULATIVE_NUM_DRAFT_TOKENS="6",
            QWEN4_SPECULATIVE_DRAFT_MODEL_PATH="/data/draft-model",
        )
        args_custom = self.assert_launch(proc_custom, top_k=16, mode="token_alpha", hook_active=True)
        self.assertEqual(
            args_custom[-10:],
            [
                "--speculative-algorithm",
                "EAGLE3",
                "--speculative-num-steps",
                "5",
                "--speculative-eagle-topk",
                "2",
                "--speculative-num-draft-tokens",
                "6",
                "--speculative-draft-model-path",
                "/data/draft-model",
            ],
        )

    def test_invalid_settings_fail_before_cuda_check(self):
        invalid_settings = (
            ("QWEN4_EXPERT_TOP_K", {"QWEN4_EXPERT_TOP_K": ""}),
            ("QWEN4_EXPERT_TOP_K", {"QWEN4_EXPERT_TOP_K": "0"}),
            ("QWEN4_EXPERT_TOP_K", {"QWEN4_EXPERT_TOP_K": "1.5"}),
            ("W1_NORM_MODE", {"W1_NORM_MODE": ""}),
            ("W1_NORM_MODE", {"W1_NORM_MODE": "typo"}),
            ("QWEN4_SPECULATIVE_ALGORITHM", {"QWEN4_SPECULATIVE_ALGORITHM": "MTP"}),
            ("QWEN4_SPECULATIVE_ALGORITHM", {"QWEN4_SPECULATIVE_ALGORITHM": "eagle2"}),
            (
                "QWEN4_SPECULATIVE_NUM_STEPS",
                {"QWEN4_SPECULATIVE_ALGORITHM": "NEXTN", "QWEN4_SPECULATIVE_NUM_STEPS": "0"},
            ),
            (
                "QWEN4_SPECULATIVE_NUM_STEPS",
                {"QWEN4_SPECULATIVE_ALGORITHM": "NEXTN", "QWEN4_SPECULATIVE_NUM_STEPS": "1.5"},
            ),
            (
                "QWEN4_SPECULATIVE_EAGLE_TOPK",
                {"QWEN4_SPECULATIVE_ALGORITHM": "EAGLE3", "QWEN4_SPECULATIVE_EAGLE_TOPK": "-1"},
            ),
            (
                "QWEN4_SPECULATIVE_NUM_DRAFT_TOKENS",
                {"QWEN4_SPECULATIVE_ALGORITHM": "EAGLE", "QWEN4_SPECULATIVE_NUM_DRAFT_TOKENS": "abc"},
            ),
        )
        for name, overrides in invalid_settings:
            with self.subTest(setting=name, overrides=overrides):
                proc = self.launch(self.RECIPES[0], **overrides)
                self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
                self.assertIn(name, proc.stderr)
                self.assertNotIn("Running fail-fast", proc.stdout)


if __name__ == "__main__":
    unittest.main()
