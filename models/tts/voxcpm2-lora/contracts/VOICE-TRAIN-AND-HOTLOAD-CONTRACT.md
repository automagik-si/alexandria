# voice.train and VoxCPM2 hot-load v1

Use the owner-authenticated alex-jobs routes from alex#120
(`655f653f6f41418f91ae5351b3f036012cb8473d`). Validate the appropriate
branch of [voice-train-job.schema.json](voice-train-job.schema.json)
with JSON Schema 2020-12 and date-time format checking. Reject unknown
fields and duplicate JSON keys. The examples below use synthetic references.

## Submit and follow a job

Before submission, verify the speaker and record explicit consent privately.
Calibrate with five seconds of room silence. Collect 50–70 short prompts,
targeting 10–15 clean minutes. Require SNR ≥ 25 dB, clipping < 0.1%, matching
transcripts and one speaker. Retake failed clips. Reserve separate audition
prompts. Only the service may mint opaque references from random 128-bit
values. References convey no authorization.

Send a `CreateJobRequest` to `POST /_alex/jobs`. Only `kind`, `title`,
`stage`, `external_job_id`, `terminal_id` and `metadata` are recognized.
The title is limited to 160 characters. Stage (up to 96 characters) and
the two IDs may be omitted or null. The generic Rust request makes
metadata optional. This voice.train recipe requires all four inputs below.
Resolve both references within the authenticated owner's scope and verify
current consent and the recipe's pinned revision before allocating compute.
Keep the default voice available throughout training.

```json
{
  "kind": "voice.train",
  "title": "Train voice",
  "metadata": {
    "dataset_ref": "dataset_22222222222222222222222222222222",
    "consent_ref": "consent_cccccccccccccccccccccccccccccccc",
    "base_model_sha": "7936080b41163874f38610f46f438e2c0757f9fd",
    "sample_rate_hz": 48000
  }
}
```

Creation returns **201** with a `JobResponse` containing one `AlexJob`.
Optional Rust fields can be null. All `*_ms` timestamps are unsigned Unix
milliseconds. Keep titles, stage labels and errors (up to 512 characters)
free of private data.

```json
{
  "job": {
    "id": "job-1",
    "kind": "voice.train",
    "status": "queued",
    "title": "Train voice",
    "stage": null,
    "progress_pct": null,
    "external_job_id": null,
    "terminal_id": null,
    "error": null,
    "metadata": {
      "dataset_ref": "dataset_22222222222222222222222222222222",
      "consent_ref": "consent_cccccccccccccccccccccccccccccccc",
      "base_model_sha": "7936080b41163874f38610f46f438e2c0757f9fd",
      "sample_rate_hz": 48000
    },
    "created_at_ms": 1767225600000,
    "updated_at_ms": 1767225600000,
    "finished_at_ms": null
  }
}
```

Read owner-scoped jobs from `GET /_alex/jobs` and match by `id`. Each SSE
data record from `GET /_alex/jobs/events` is a `JobEvent` containing the job.
Refresh the list on reconnect. The event label below is illustrative.

```json
{
  "seq": 2,
  "event": "updated",
  "ts_utc_ms": 1767225660000,
  "job": {
    "id": "job-1",
    "kind": "voice.train",
    "status": "succeeded",
    "title": "Train voice",
    "stage": "complete",
    "progress_pct": 100,
    "external_job_id": null,
    "terminal_id": null,
    "error": null,
    "metadata": {
      "dataset_ref": "dataset_22222222222222222222222222222222",
      "consent_ref": "consent_cccccccccccccccccccccccccccccccc",
      "base_model_sha": "7936080b41163874f38610f46f438e2c0757f9fd",
      "sample_rate_hz": 48000,
      "heartbeat_at": "2026-01-01T00:01:00Z",
      "teardown_receipt": {"vm_absent": true, "os_volume_absent": true},
      "artifact_digest": {
        "adapter_sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
      }
    },
    "created_at_ms": 1767225600000,
    "updated_at_ms": 1767225660000,
    "finished_at_ms": 1767225660000
  }
}
```

## Progress and cleanup

`status` is one of `queued`, `running`, `succeeded`, `failed` or `cancelled`.
Report measured `progress_pct` from 0 through 100 when available. Use
`stage` for steps such as training, evaluating and teardown. The service
merges worker results into `metadata`, preserving the initial inputs.
Check the serialized size of metadata on creation and after each merge.
Reject more than **8192 bytes** of compact UTF-8 JSON. JSON Schema counts
characters, so the schema also bounds each field and rejects extra keys.

Use UTC to whole seconds for `metadata.heartbeat_at`. During training it records
the last fresh worker heartbeat. A polling loop or replayed sequence must
never extend the lease. Use monotonic time for expiry. Timeout fails the job.
On completion, error, cancellation or timeout, automatically delete the
Verda Spot VM and its OS volume, including a disk left detached. No spend
threshold terminates healthy work. Never include provider IDs or raw errors
in public records.

`metadata.teardown_receipt` has exactly two booleans, `vm_absent` and
`os_volume_absent`. True means confirmed absent or never provisioned.
False includes unknown. If either is false, fail the job, retain the private
run record and retry cleanup until confirmed. Reconcile interrupted jobs on
startup before scheduling replacements. Never reissue an ambiguous create.

## Cancel and retrieve the digest

Send `POST /_alex/jobs/:id/cancel` with an **empty body**. The route supplies
the ID. If a client requires JSON, the `cancel` branch accepts only this body.

```json
{}
```

Verify ownership, persist cancellation and signal the controller. Return
`{"job": AlexJob}`. Serialize cancellation against completion so a cancellation
accepted before success discards even a late upload. On failure or cancellation
withhold the digest. After a successful run with confirmed cleanup, read
`job.metadata.artifact_digest.adapter_sha256` from the response or event.
It identifies the exact encrypted object stored by the artifact service.

## Approval and digest-addressed hot-load

The owner auditions held-out prompts privately. Apply the same verification
rules to previews as to production loads. Only explicit approval with active
consent may commit [this five-field VoiceConfig](voice-identity-v1.schema.json)
to `/alex/repo/voice/voice.json`. Derive it from the authorized submission
and verified output. For the default base voice set both `adapter_sha256`
and `consent_ref` to null. An adapter requires a nonblank opaque consent ID
of 1–128 characters without `/`, `\` or `..`. The base revision is a 40- or
64-hex SHA. For adapter comparisons, strip an optional `sha256:` prefix
and decode the 64 hex digits to bytes.

```json
{
  "provider": "openbmb/VoxCPM2",
  "base_model_sha": "7936080b41163874f38610f46f438e2c0757f9fd",
  "adapter_sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
  "consent_ref": "consent_cccccccccccccccccccccccccccccccc",
  "sample_rate_hz": 48000
}
```

1. Package only the LoRA configuration and safetensors weights. Bind the
   owner, consent reference and pinned base revision to the authenticated
   encrypted envelope. Compute SHA-256 over **all stored envelope bytes**
   including encryption metadata. Verify the stored bytes before publishing
   the digest. Keep the decryption key and the digest-to-object mapping private.
2. Send the validated identity to `voice.automagik.si` over authenticated
   HTTPS. Check owner authorization, consent, approval for normal playback,
   and the loaded base revision on every request, including cache hits.
   Resolve by digest inside the authorized namespace. Reject caller URLs,
   paths, mutable aliases and incompatible bases.
3. On a miss, fetch into bounded private staging. Hash the complete bytes
   and compare with `adapter_sha256` **before decryption or load**. Authenticate
   and decrypt that same immutable buffer. Check envelope bindings, LoRA
   configuration, tensor names, shapes and size against the pinned model.
   Reject executable checkpoint formats. Admit only verified bytes to the
   loader. A mismatch or missing consent discards staging and leaves the
   authorized current voice or the default active. Zero unverified loads.
4. Cache verified adapters by owner, base SHA and adapter digest. Coalesce
   concurrent misses for the same key. Bound memory and evict the least
   recently used (LRU) idle adapter first. Pin active utterances until
   completion. Defer admission if all entries are busy. Isolate concurrent
   speakers and switch atomically at the next utterance boundary.
5. Revoke access immediately on consent withdrawal. Invalidate cached
   entries, stop serving the adapter, retire its key and remove stored copies.
   A Git revert or replayed event cannot restore revoked rights.

## Retention boundary

Keep raw recordings, transcripts and temporary consent evidence under
`/alex/runtime/voice-raw/` in a private directory per job. Use directory mode
0700 and file mode 0600. After approval or cancellation, delete that job's
entire raw directory and all remote staging copies. Apply the same cleanup
on failure, rejection and audition expiry. Never delete another job's files.
Remove unapproved artifacts and retry failed deletions durably. Keep only the
private consent service's minimum revocation record and the approved encrypted
artifact for authorized use. Keep recordings, evidence, personal data,
credentials, weights, logs and storage locations out of Git and public events.
