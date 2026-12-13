# VoxCPM2 LoRA for voice.train

Fine-tune one consented voice against [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2/tree/7936080b41163874f38610f46f438e2c0757f9fd)
(Apache-2.0), pinned at `7936080b41163874f38610f46f438e2c0757f9fd`.
Resample training audio to **16 kHz** at the AudioVAE encoder. The decoder
synthesizes native **48 kHz** audio. Use 48000 for playback, evaluation audio
and the approved Git identity. Never upsample a 16 kHz preview as proof of
native output.

The [recipe](voxcpm2_lora_recipe.yaml) follows OpenBMB/VoxCPM
[`conf/voxcpm_v2/voxcpm_finetune_lora.yaml`](https://github.com/OpenBMB/VoxCPM/blob/300e4260b509066151d623dc9c0aa922cf82232b/conf/voxcpm_v2/voxcpm_finetune_lora.yaml).
The upstream reference uses 1000/100/500/500 for steps, warmup, validation
and checkpoint intervals. This recipe defaults to the **Proof #3 winner**.
Both `num_iters` and `max_steps` are 500, with 50 warmup steps and validation
and checkpoint intervals of 250 steps. On the measured speaker this gave
0.8715 validation loss in 19.3 min of training, with $0.284 billed (rounded).
To measure validation loss, set `val_manifest` to a separate held-out JSONL
manifest in the rendered config. The template leaves it null.

Each device accumulates eight batches of two examples per update at a
learning rate of 0.0001.
Apply LoRA to the language model and DiT, leaving projections off. Rank and
alpha are both 32 with zero dropout.

## Offline checks

Run from this directory with Python 3.10 or newer. Tests use PyYAML and
jsonschema with format validation. Dry-run and mock modes use only the
standard library and never contact Verda.

```sh
python3 -m pip install PyYAML 'jsonschema[format]>=4.18'
python3 -m unittest discover -s tests -v
python3 scripts/verda_voxcpm2_lora_runner.py --dry-run
python3 scripts/verda_voxcpm2_lora_runner.py --mock-lifecycle
```

The mock simulates a VM deletion that leaves its OS disk detached. The
returned digest and receipt are synthetic. Never register mock artifacts.

## Prepare the GPU worker

Use an isolated worker with the dependencies for
[OpenBMB/VoxCPM at the recipe revision](https://github.com/OpenBMB/VoxCPM/tree/300e4260b509066151d623dc9c0aa922cf82232b),
the Hugging Face CLI, and safetensors. Start with a fresh private `/work`
directory per run to avoid resuming another job's checkpoint. Stage the
approved audio and the upstream JSONL training manifest at `/work/train.jsonl`.
Keep audition prompts held out. Check the [consent and retention contract](contracts/VOICE-TRAIN-AND-HOTLOAD-CONTRACT.md)
before transferring data.

With this recipe directory mounted at `/recipe`, run the following from the
pinned upstream checkout. The renderer checks the base pin, resolves the
snapshot directory and maps `lr` to the trainer's `learning_rate`. It enables
upstream distribution mode so the saved LoRA configuration names the public
model repository. Pass only the rendered YAML to the trainer.

```sh
set -eu
revision=7936080b41163874f38610f46f438e2c0757f9fd
hf download openbmb/VoxCPM2 --revision "$revision" --local-dir "/work/$revision"
python3 /recipe/scripts/verda_voxcpm2_lora_runner.py --render-config > /work/train.yaml
python3 scripts/train_voxcpm_finetune.py --config_path /work/train.yaml
```

Confirm the final step and evaluate held-out synthesis. Package only
`lora_config.json` and `lora_weights.safetensors` from the final checkpoint.
Encrypt, upload and verify the artifact before reporting success. The
controller deletes worker storage immediately on exit.

## Verda Spot controller

**Mandatory automatic teardown applies to every run.** Completion, worker
failure, SIGINT, SIGTERM, cancellation and heartbeat loss all trigger VM
and OS volume deletion. There is no hard dollar ceiling or elapsed-training
limit. Record actual spend separately. A healthy run continues as long as
worker heartbeats advance.

Run the controller **outside the VM**. Live mode needs `requests`, a Verda
GPU image, a registered startup script implementing the worker steps above,
and an authenticated job service relaying worker status. These are deployment
inputs. The runner provisions and monitors the VM, while the service handles
dataset authorization, the heartbeat relay and encrypted artifact storage.

1. Supply `VERDA_CLIENT_ID` and `VERDA_CLIENT_SECRET` through the controller's
   secret store. Set `VERDA_LOCATION`, `VERDA_INSTANCE_TYPE`, `VERDA_IMAGE`,
   `VERDA_SSH_KEY_ID` and `VERDA_STARTUP_SCRIPT_ID`. Keep credentials off the VM.
2. Set `RUN_DIR` to a new job-specific directory under `/alex/runtime/jobs/`.
   The controller creates it privately and journals the random resource name
   in `spot.json` before provisioning. Bind worker callbacks to that run using
   authenticated service identity. A resource name alone grants no access.
3. Start the controller only once the relay is ready. Live mode incurs charges.

```sh
python3 scripts/verda_voxcpm2_lora_runner.py --live --run-dir "$RUN_DIR"
```

The relay atomically replaces `$RUN_DIR/status.json` with a fresh sequence
number on every real worker heartbeat, for example
`{"seq":1,"state":"running"}`. Use strictly increasing nonnegative integers.
A final event sets `state` to `failed`, `cancelled` or `succeeded`. Success
also requires `adapter_sha256` as 64 hex characters with an optional
`sha256:` prefix. Missing or replayed heartbeats expire after 600 seconds
by default, including startup.
Set `--heartbeat-timeout` in seconds to accommodate a measured boot interval.

The runner emits a private update with `status`, a redacted `error` on failure
and `metadata.teardown_receipt`. Only success adds `metadata.artifact_digest`.
Reconciliation emits just the nested receipt. Merge these fields into the
existing [AlexJob](contracts/VOICE-TRAIN-AND-HOTLOAD-CONTRACT.md), preserving
the authorized inputs and last heartbeat. The service supplies the job ID,
title, progress and timestamps.

The runner enables [permanent OS disk deletion on Spot eviction](https://docs.verda.com/release-notes/verda-api-changes/),
requests permanent deletion with the VM and checks for a detached OS disk
belonging to the run. [Shutdown alone keeps resources billable](https://docs.verda.com/instances/shutdown-and-delete/).
Two consecutive clear inventory checks confirm cleanup. Any unconfirmed
cleanup suppresses the digest and fails the run. Keep the private journal
until confirmation. Configure the job supervisor to retry reconciliation
after an unconfirmed result, controller loss or restart, and alert on
persistent failure. Reconcile only when the original controller has stopped.

```sh
python3 scripts/verda_voxcpm2_lora_runner.py --reconcile --run-dir "$RUN_DIR"
```

## Early Risk Proof #3 — Verda Spot RTX 6000 Ada 48 GB

**The 500-step schedule gave the lowest held-out loss on this speaker.**
The [measured receipt](receipts/early_risk_proof3_rtx6000ada_spot.json)
records two runs on Verda Spot in FIN-01 with NVIDIA driver 580.196.07.
Both used one PT-BR speaker from [ylacombe/cml-tts](https://huggingface.co/datasets/ylacombe/cml-tts)
(CC-BY-4.0), with 60 training clips and 10 validation clips totaling
12.59 minutes of audio at a median SNR of 40.57 dB.

| Cosine schedule | Validation loss at step 0 | Midpoint | Final validation | Actual Verda Spot bill |
| --- | ---: | ---: | ---: | ---: |
| 500 steps, 50 warmup | 0.9765 | 0.8794 at step 250 | 0.8715 at step 499 | $0.28433 (≈ $0.284) |
| 1,000 steps, 100 warmup | 0.9765 | 0.9227 at step 500 | 0.9360 at step 999 | $0.88882 |

The shorter run reached step 250 in **9.7 min**. Training took **19.3 min**,
the full job took **23.7 min** and the VM lived for **25.2 min**.

- **Training GPU usage.** We sampled `nvidia-smi` every 150 ms. VRAM use
  peaked at 18,417 MiB with a minimum of 30,095 MiB free. Power averaged
  176.1 W and peaked at 204.2 W.
- **Audio.** AudioVAE V2 encoded 16 kHz input and decoded at its native
  48 kHz rate. Header checks confirmed 48 kHz `PCM_16` for all 17 evaluation
  WAVs across the base model and both LoRA checkpoints. All 15 held-out
  clips with clipping measurements showed 0% clipping.
- **Final adapter.** The weights occupied 69.04 MiB (72,397,184 B).
  Peak inference VRAM rose from 5,863.9 MiB for the base to 5,899.0 MiB
  with the adapter (+35.1 MiB). The step-500 `adapter_sha256` was
  `27b0c692aa5be150cde8e84a37aa7c3f9e0ca943e6839fefdecc1acfc9da854d`.

### Ubuntu 24.04.cuda12.9 bootstrap and teardown

Install `uv` standalone on the worker. Install `python3.12-dev` before
optimized evaluation, or set `optimize=False`. The 1,000-step run finished
training but failed during evaluation because `optimize=True` needed the
missing `Python.h` header.

Mandatory automatic teardown deleted the VM and OS volume after both the
evaluation failure and the successful 500-step job. Live checks confirmed
**0 remaining VMs and 0 remaining volumes** after each run. Use non-interactive
Verda CLI deletion (`--agent`) and keep polling the volume inventory after
the VM disappears. OS volume deletion completes asynchronously.
