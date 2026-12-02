"""Pure-Python Prometheus / OpenMetrics text parser with histogram quantile & delta math."""

from __future__ import annotations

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


def parse_prometheus_text(text: str, timestamp: float) -> ScrapeSnapshot:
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

    return ScrapeSnapshot(
        timestamp=timestamp,
        families=families,
        flat=flat,
        model_name=model_name,
    )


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
