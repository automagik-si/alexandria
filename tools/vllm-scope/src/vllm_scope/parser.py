"""Pure-Python Prometheus / OpenMetrics text parser with histogram quantile & delta math."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_LINE_RE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)'
    r'(?:\{([^}]*)\})?'
    r'\s+([+-]?(?:[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?|[Nn]a[Nn]|[Ii]nf))'
    r'(?:\s+[0-9]+)?$'
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


@dataclass(slots=True)
class Sample:
    name: str
    labels: Dict[str, str]
    value: float

    def label_key(self) -> Tuple[Tuple[str, str], ...]:
        return tuple(sorted(self.labels.items()))

    def labels_text(self) -> str:
        if not self.labels:
            return ""
        parts = [f"{k}={v}" for k, v in sorted(self.labels.items()) if k != "engine"]
        return ", ".join(parts)


@dataclass(slots=True)
class MetricFamily:
    name: str
    help: str = ""
    mtype: str = "untyped"
    samples: List[Sample] = field(default_factory=list)


@dataclass(slots=True)
class ScrapeSnapshot:
    timestamp: float
    families: Dict[str, MetricFamily]
    flat: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float]
    model_name: str = ""

    def sum_metric(self, name: str, label_filter: Optional[Dict[str, str]] = None) -> float:
        fam = self.families.get(name)
        if not fam:
            return 0.0
        total = 0.0
        for s in fam.samples:
            if label_filter and any(s.labels.get(k) != v for k, v in label_filter.items()):
                continue
            if not math.isnan(s.value):
                total += s.value
        return total

    def samples_of(self, name: str) -> List[Sample]:
        fam = self.families.get(name)
        return list(fam.samples) if fam else []

    def histogram_buckets(self, base_name: str) -> Tuple[List[Tuple[float, float]], float, float]:
        """Return ([(le, cumulative_count), ...], sum_val, count_val) for a histogram family."""
        fam = self.families.get(base_name)
        if not fam:
            return [], 0.0, 0.0
        buckets_map: Dict[float, float] = {}
        total_sum = 0.0
        total_count = 0.0
        for s in fam.samples:
            if s.name.endswith("_bucket"):
                le_raw = s.labels.get("le", "")
                if not le_raw:
                    continue
                le = math.inf if le_raw in ("+Inf", "Inf", "+inf", "inf") else float(le_raw)
                buckets_map[le] = buckets_map.get(le, 0.0) + s.value
            elif s.name.endswith("_sum"):
                total_sum += s.value
            elif s.name.endswith("_count"):
                total_count += s.value
        buckets = sorted(buckets_map.items(), key=lambda kv: kv[0])
        return buckets, total_sum, total_count


def _unescape_label(val: str) -> str:
    return val.replace(r'\"', '"').replace(r"\n", "\n").replace(r"\\", "\\")


def _parse_strata_json(text: str, timestamp: float) -> Optional[ScrapeSnapshot]:
    """Parse Strata's native JSON /metrics payload into vllm:* compatible families."""
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        data = json.loads(stripped)
    except Exception:
        return None
    if not isinstance(data, dict) or ("engine" not in data and "live" not in data):
        return None

    families: Dict[str, MetricFamily] = {}
    flat: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = {}

    def put(name: str, val: float, mtype: str = "gauge", labels: Optional[Dict[str, str]] = None) -> None:
        lbls = labels or {}
        s = Sample(name=name, labels=lbls, value=float(val))
        families[name] = MetricFamily(name=name, mtype=mtype, samples=[s])
        flat[(name, s.label_key())] = float(val)

    eng = data.get("engine") or {}
    live = data.get("live") or {}
    hist = data.get("history") or {}
    reqs = data.get("requests") or []
    model_name = str(eng.get("model") or "")

    slots = live.get("slots") or []
    active_slots = sum(1 for sl in slots if sl.get("state") not in (None, "idle"))
    if active_slots == 0 and live.get("state") not in (None, "idle"):
        active_slots = 1
    waiting = int(live.get("waiting") or live.get("queued") or 0)

    batch_slots = int(eng.get("batch_slots") or live.get("parallel") or max(1, len(slots)))
    ctx_per_slot = int(eng.get("max_context") or eng.get("context") or 0)
    total_kv_cap = batch_slots * ctx_per_slot
    used_kv_tokens = sum(
        int(sl.get("prompt_tokens") or 0) + int(sl.get("generated") or 0)
        for sl in slots
    )
    kv_ratio = (used_kv_tokens / total_kv_cap) if total_kv_cap > 0 else 0.0

    # Live aggregate decode & prefill speeds from Strata history / slots
    tok_hist = hist.get("tok_s") or []
    live_decode_tps = float(tok_hist[-1]) if tok_hist else sum(float(sl.get("tok_s") or 0.0) for sl in slots)
    pre_hist = hist.get("prefill_tok_s_mean") or []
    live_prefill_tps = float(pre_hist[-1]) if pre_hist and live.get("state") == "reading" else 0.0

    # Cumulative completed + in-flight token counts & prefix reuse
    comp_gen = sum(float(r.get("output_tokens") or 0) for r in reqs) + sum(float(sl.get("generated") or 0) for sl in slots)
    comp_prompt = sum(float(r.get("prompt_tokens") or 0) for r in reqs)
    comp_reused = sum(float(r.get("reused") or 0) for r in reqs)

    put("vllm:num_requests_running", active_slots)
    put("vllm:num_requests_waiting", waiting)
    put("vllm:kv_cache_usage_perc", min(1.0, max(0.0, kv_ratio)))
    put("vllm:generation_tokens_total", comp_gen, "counter")
    put("vllm:prompt_tokens_total", comp_prompt, "counter")
    put("vllm:prefix_cache_hits_total", comp_reused, "counter")
    put("vllm:prefix_cache_queries_total", comp_prompt, "counter")
    put("strata:live_decode_tps", live_decode_tps)
    put("strata:live_prefill_tps", live_prefill_tps)
    put("strata:used_kv_tokens", used_kv_tokens)
    put("strata:active_slots", active_slots)
    put("strata:total_slots", batch_slots)

    if total_kv_cap > 0:
        put(
            "vllm:cache_config_info",
            1.0,
            "gauge",
            {
                "kv_cache_size_tokens": str(total_kv_cap),
                "cache_dtype": f"strata-{eng.get('kv', 'int8')}",
            },
        )

    return ScrapeSnapshot(
        timestamp=timestamp,
        families=families,
        flat=flat,
        model_name=model_name,
    )


def parse_prometheus_text(text: str, timestamp: float) -> ScrapeSnapshot:
    strata_snap = _parse_strata_json(text, timestamp)
    if strata_snap is not None:
        return strata_snap

    families: Dict[str, MetricFamily] = {}
    flat: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float] = {}
    model_name = ""

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("# HELP "):
            rest = line[7:].split(" ", 1)
            name = rest[0]
            doc = rest[1] if len(rest) > 1 else ""
            fam = families.setdefault(name, MetricFamily(name=name))
            fam.help = doc
            continue
        if line.startswith("# TYPE "):
            rest = line[7:].split(" ", 1)
            name = rest[0]
            mtype = rest[1].strip() if len(rest) > 1 else "untyped"
            fam = families.setdefault(name, MetricFamily(name=name))
            fam.mtype = mtype
            continue
        if line.startswith("#"):
            continue

        m = _LINE_RE.match(line)
        if not m:
            continue
        sample_name, labels_raw, val_raw = m.group(1), m.group(2), m.group(3)
        try:
            val = float(val_raw)
        except ValueError:
            continue
        labels: Dict[str, str] = {}
        if labels_raw:
            for lm in _LABEL_RE.finditer(labels_raw):
                labels[lm.group(1)] = _unescape_label(lm.group(2))
        if not model_name and "model_name" in labels:
            model_name = labels["model_name"]

        # Map histogram sub-series (_bucket, _sum, _count) back to their base family.
        fam_name = sample_name
        for suffix in ("_bucket", "_sum", "_count"):
            if sample_name.endswith(suffix):
                cand = sample_name[: -len(suffix)]
                if cand in families and families[cand].mtype == "histogram":
                    fam_name = cand
                    break

        fam = families.setdefault(fam_name, MetricFamily(name=fam_name))
        sample = Sample(name=sample_name, labels=labels, value=val)
        fam.samples.append(sample)
        flat[(sample_name, sample.label_key())] = val

    _inject_engine_aliases(families, flat)

    return ScrapeSnapshot(
        timestamp=timestamp,
        families=families,
        flat=flat,
        model_name=model_name,
    )


def _clone_family(
    families: Dict[str, MetricFamily],
    flat: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float],
    src_name: str,
    dst_name: str,
    tp_rank_zero_only: bool = False,
) -> None:
    if dst_name in families or src_name not in families:
        return
    src = families[src_name]
    dst = MetricFamily(name=dst_name, help=src.help, mtype=src.mtype)
    for s in src.samples:
        if tp_rank_zero_only and s.labels.get("tp_rank") not in (None, "0"):
            continue
        suffix = s.name[len(src_name) :] if s.name.startswith(src_name) else ""
        new_name = dst_name + suffix
        ns = Sample(name=new_name, labels=dict(s.labels), value=s.value)
        dst.samples.append(ns)
        flat[(new_name, ns.label_key())] = ns.value
    if dst.samples:
        families[dst_name] = dst


def _inject_engine_aliases(
    families: Dict[str, MetricFamily],
    flat: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], float],
) -> None:
    """Normalize SGLang (sglang:*) and llama.cpp/Strata (llamacpp:*) metrics into vllm:* aliases
    when no native vllm:* metrics are present, while preserving original families for Explorer."""
    if any(k.startswith("vllm:") for k in families):
        return

    if any(k.startswith("sglang:") for k in families):
        sglang_map = [
            ("sglang:num_running_reqs", "vllm:num_requests_running", True),
            ("sglang:num_queue_reqs", "vllm:num_requests_waiting", True),
            ("sglang:full_token_usage", "vllm:kv_cache_usage_perc", True),
            ("sglang:token_usage", "vllm:kv_cache_usage_perc", True),
            ("sglang:num_retracted_reqs", "vllm:num_preemptions_total", True),
            ("sglang:time_to_first_token_seconds", "vllm:time_to_first_token_seconds", False),
            ("sglang:inter_token_latency_seconds", "vllm:inter_token_latency_seconds", False),
            ("sglang:request_time_per_output_token_seconds", "vllm:request_time_per_output_token_seconds", False),
            ("sglang:queue_time_seconds", "vllm:request_queue_time_seconds", False),
            ("sglang:e2e_request_latency_seconds", "vllm:e2e_request_latency_seconds", False),
            ("sglang:prompt_tokens_histogram", "vllm:request_prompt_tokens", False),
            ("sglang:generation_tokens_histogram", "vllm:request_generation_tokens", False),
        ]
        for src_name, dst_name, tp0 in sglang_map:
            _clone_family(families, flat, src_name, dst_name, tp_rank_zero_only=tp0)

        # Prefer sglang:realtime_tokens_total (updates every decode/prefill step, unlike
        # generation_tokens_total which only updates when a request finishes).
        rt_fam = families.get("sglang:realtime_tokens_total")
        if rt_fam:
            dec_val = sum(
                s.value for s in rt_fam.samples
                if s.labels.get("mode") == "decode" and s.labels.get("tp_rank") in (None, "0")
            )
            pre_comp = sum(
                s.value for s in rt_fam.samples
                if s.labels.get("mode") == "prefill_compute" and s.labels.get("tp_rank") in (None, "0")
            )
            pre_cache = sum(
                s.value for s in rt_fam.samples
                if s.labels.get("mode") == "prefill_cache" and s.labels.get("tp_rank") in (None, "0")
            )
            for dst_name, val in [
                ("vllm:generation_tokens_total", dec_val),
                ("vllm:prompt_tokens_total", pre_comp),
                ("vllm:prefix_cache_hits_total", pre_cache),
                ("vllm:prefix_cache_queries_total", pre_comp + pre_cache),
            ]:
                s = Sample(name=dst_name, labels={}, value=val)
                families[dst_name] = MetricFamily(name=dst_name, mtype="counter", samples=[s])
                flat[(dst_name, s.label_key())] = val
        else:
            for src_name, dst_name in [
                ("sglang:generation_tokens_total", "vllm:generation_tokens_total"),
                ("sglang:prompt_tokens_total", "vllm:prompt_tokens_total"),
                ("sglang:cached_tokens_total", "vllm:prefix_cache_hits_total"),
                ("sglang:prompt_tokens_total", "vllm:prefix_cache_queries_total"),
            ]:
                _clone_family(families, flat, src_name, dst_name, tp_rank_zero_only=False)

        # Synthesize vllm:cache_config_info so KV capacity card displays total KV tokens & memory.
        max_tok_fam = families.get("sglang:max_total_num_tokens")
        kv_gb_fam = families.get("sglang:kv_cache_memory_usage_gb")
        if max_tok_fam and "vllm:cache_config_info" not in families:
            tp0_tok = [s for s in max_tok_fam.samples if s.labels.get("tp_rank") in (None, "0")]
            tok_val = int(round(tp0_tok[0].value)) if tp0_tok else 0
            mem_bytes = 0
            if kv_gb_fam and kv_gb_fam.samples:
                mem_bytes = int(round(sum(s.value for s in kv_gb_fam.samples) * 1e9))
            lbls = {
                "kv_cache_size_tokens": str(tok_val),
                "kv_cache_memory_bytes": str(mem_bytes),
                "cache_dtype": "sglang",
            }
            s = Sample(name="vllm:cache_config_info", labels=lbls, value=1.0)
            families["vllm:cache_config_info"] = MetricFamily(
                name="vllm:cache_config_info", mtype="gauge", samples=[s]
            )
            flat[("vllm:cache_config_info", s.label_key())] = 1.0
        return

    if any(k.startswith("llamacpp:") for k in families):
        llama_map = [
            ("llamacpp:requests_processing", "vllm:num_requests_running", False),
            ("llamacpp:requests_deferred", "vllm:num_requests_waiting", False),
            ("llamacpp:kv_cache_usage_ratio", "vllm:kv_cache_usage_perc", False),
            ("llamacpp:tokens_predicted_total", "vllm:generation_tokens_total", False),
            ("llamacpp:prompt_tokens_total", "vllm:prompt_tokens_total", False),
        ]
        for src_name, dst_name, tp0 in llama_map:
            _clone_family(families, flat, src_name, dst_name, tp_rank_zero_only=tp0)


def histogram_quantile(buckets: List[Tuple[float, float]], q: float) -> Optional[float]:
    """Prometheus-compatible linear interpolation across cumulative histogram buckets."""
    if not buckets:
        return None
    total = buckets[-1][1]
    if total <= 0:
        return None
    rank = q * total
    prev_le = 0.0
    prev_count = 0.0
    for le, count in buckets:
        if count >= rank:
            if math.isinf(le):
                return prev_le
            delta = count - prev_count
            if delta <= 0:
                return le
            frac = (rank - prev_count) / delta
            return prev_le + frac * (le - prev_le)
        if not math.isinf(le):
            prev_le = le
        prev_count = count
    return prev_le


@dataclass(slots=True)
class HistogramStats:
    count: float
    mean: Optional[float]
    p50: Optional[float]
    p95: Optional[float]
    p99: Optional[float]


def compute_histogram_stats(
    curr: ScrapeSnapshot,
    base_name: str,
    prev: Optional[ScrapeSnapshot] = None,
) -> HistogramStats:
    buckets_c, sum_c, count_c = curr.histogram_buckets(base_name)
    if not buckets_c:
        return HistogramStats(0.0, None, None, None, None)

    if prev is None:
        mean = (sum_c / count_c) if count_c > 0 else None
        return HistogramStats(
            count=count_c,
            mean=mean,
            p50=histogram_quantile(buckets_c, 0.50),
            p95=histogram_quantile(buckets_c, 0.95),
            p99=histogram_quantile(buckets_c, 0.99),
        )

    buckets_p, sum_p, count_p = prev.histogram_buckets(base_name)
    p_map = dict(buckets_p)
    d_count = max(0.0, count_c - count_p)
    d_sum = max(0.0, sum_c - sum_p)
    if d_count <= 0:
        return HistogramStats(0.0, None, None, None, None)
    d_buckets = [(le, max(0.0, c - p_map.get(le, 0.0))) for le, c in buckets_c]
    return HistogramStats(
        count=d_count,
        mean=(d_sum / d_count) if d_count > 0 else None,
        p50=histogram_quantile(d_buckets, 0.50),
        p95=histogram_quantile(d_buckets, 0.95),
        p99=histogram_quantile(d_buckets, 0.99),
    )


def rate_between(
    curr: ScrapeSnapshot,
    prev: Optional[ScrapeSnapshot],
    metric_name: str,
    label_filter: Optional[Dict[str, str]] = None,
) -> float:
    if prev is None:
        return 0.0
    dt = curr.timestamp - prev.timestamp
    if dt <= 0.05:
        return 0.0
    delta = curr.sum_metric(metric_name, label_filter) - prev.sum_metric(metric_name, label_filter)
    return max(0.0, delta / dt)
