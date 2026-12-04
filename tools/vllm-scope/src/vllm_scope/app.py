"""vllm-scope: Interactive Textual TUI for live vLLM /metrics exploration."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import httpx
from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Grid, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Footer,
    Input,
    Label,
    Sparkline,
    Static,
    TabbedContent,
    TabPane,
)

from .glossary import build_diagnostics, guide_for
from .parser import (
    ScrapeSnapshot,
    compute_histogram_stats,
    parse_prometheus_text,
    rate_between,
)


def normalize_urls(raw_url: str) -> Tuple[str, str]:
    """Return (metrics_url, models_url) for any base URL or explicit /metrics URL."""
    u = raw_url.strip()
    if not u:
        u = "http://127.0.0.1:8000"
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    u = u.rstrip("/")
    if u.endswith("/metrics"):
        base = u[: -len("/metrics")]
        return u, f"{base}/v1/models"
    if u.endswith("/v1"):
        base = u[: -len("/v1")]
        return f"{base}/metrics", f"{u}/models"
    return f"{u}/metrics", f"{u}/v1/models"


def fmt_num(v: float) -> str:
    av = abs(v)
    if av >= 1_000_000_000:
        return f"{v / 1_000_000_000:.2f}B"
    if av >= 1_000_000:
        return f"{v / 1_000_000:.2f}M"
    if av >= 10_000:
        return f"{v / 1_000:.1f}k"
    if av >= 100 or v == int(v):
        return f"{v:,.0f}"
    if av >= 1:
        return f"{v:.2f}"
    if av == 0:
        return "0"
    return f"{v:.4f}"


def fmt_sec(v: Optional[float], ms_mode: bool = False) -> str:
    if v is None:
        return "—"
    if ms_mode:
        return f"{v * 1000.0:.1f} ms"
    if v < 0.001:
        return f"{v * 1_000_000.0:.0f} µs"
    if v < 1.0:
        return f"{v * 1000.0:.1f} ms"
    if v < 60.0:
        return f"{v:.2f} s"
    return f"{v / 60.0:.1f} m"


def fmt_tok(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return fmt_num(v)


def bar_gauge(pct: float, width: int = 24) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    return "█" * filled + "░" * (width - filled)


class EndpointModal(ModalScreen[Optional[Tuple[str, str]]]):
    """Modal dialog to switch the target vLLM server URL on the fly."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    CSS = """
    EndpointModal {
        align: center middle;
        background: $background 70%;
    }
    #modal-box {
        width: 72;
        height: auto;
        border: round #f59e0b;
        background: #0f172a;
        padding: 1 2;
    }
    #modal-title {
        text-style: bold;
        color: #f59e0b;
        margin-bottom: 1;
    }
    .modal-label {
        color: #94a3b8;
        margin-top: 1;
    }
    #modal-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    #modal-buttons Button {
        margin-left: 1;
    }
    """

    def __init__(self, current_url: str, current_token: str) -> None:
        super().__init__()
        self._url = current_url
        self._token = current_token

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-box"):
            yield Static("Connect to vLLM Server", id="modal-title")
            yield Label("Server URL (base URL or /metrics endpoint):", classes="modal-label")
            yield Input(value=self._url, placeholder="https://host:8000", id="url-input")
            yield Label("Bearer token (optional, leave blank if none):", classes="modal-label")
            yield Input(value=self._token, password=True, placeholder="optional", id="token-input")
            with Horizontal(id="modal-buttons"):
                yield Button("Cancel", variant="default", id="btn-cancel")
                yield Button("Connect", variant="warning", id="btn-connect")

    def on_mount(self) -> None:
        self.query_one("#url-input", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#btn-connect")
    def _connect(self) -> None:
        url = self.query_one("#url-input", Input).value.strip()
        tok = self.query_one("#token-input", Input).value.strip()
        self.dismiss((url, tok) if url else None)

    @on(Input.Submitted)
    def _submit(self) -> None:
        self._connect()


@dataclass
class ExplorerRow:
    key: str
    category: str
    name: str
    mtype: str
    value: float
    rate: Optional[float]
    labels_text: str
    help_text: str


class VLLMScopeApp(App[None]):
    """Interactive Textual TUI for live vLLM /metrics inspection."""

    TITLE = "vllm-scope"
    BINDINGS = [
        Binding("1", "tab('tab-overview')", "Overview", show=True),
        Binding("2", "tab('tab-latency')", "Latency", show=True),
        Binding("3", "tab('tab-spec')", "Spec Decode", show=True),
        Binding("4", "tab('tab-kv')", "KV & Cache", show=True),
        Binding("5", "tab('tab-explorer')", "Explorer", show=True),
        Binding("/", "focus_filter", "Filter", show=True),
        Binding("escape", "unfocus_filter", "Exit Filter", show=False),
        Binding("u", "switch_url", "Server URL", show=True),
        Binding("p", "toggle_pause", "Pause", show=True),
        Binding("plus,equal", "faster", "Faster", show=False),
        Binding("minus", "slower", "Slower", show=False),
        Binding("r", "reset_history", "Reset", show=True),
        Binding("q", "quit", "Quit", show=True),
    ]

    CSS = """
    Screen {
        background: #090d16;
        color: #e2e8f0;
    }

    #topbar {
        height: 3;
        background: #0f172a;
        border-bottom: solid #1e293b;
        padding: 0 2;
        layout: horizontal;
        align-vertical: middle;
    }
    #brand {
        width: auto;
        color: #090d16;
        background: #f59e0b;
        text-style: bold;
        padding: 0 1;
        margin-right: 2;
    }
    #top-meta {
        width: 1fr;
        color: #cbd5e1;
    }
    #top-status {
        width: auto;
        text-style: bold;
        padding: 0 1;
    }

    TabbedContent {
        height: 1fr;
    }
    ContentSwitcher {
        height: 1fr;
    }
    TabPane {
        padding: 1 2;
        height: 1fr;
    }
    Tabs {
        background: #0f172a;
    }
    Tab.-active {
        color: #f59e0b;
        text-style: bold;
    }

    .kpi-grid {
        grid-size: 3 2;
        grid-gutter: 1 2;
        height: auto;
        margin-bottom: 1;
    }
    .kpi-card {
        border: round #1e293b;
        background: #0f172a;
        padding: 0 2;
        height: 6;
    }
    .kpi-card-highlight {
        border: round #f59e0b;
        background: #0f172a;
        padding: 0 2;
        height: 6;
    }
    .kpi-label {
        color: #94a3b8;
        text-style: bold;
    }
    .kpi-val {
        color: #f8fafc;
        text-style: bold;
        margin-top: 0;
    }
    .kpi-sub {
        color: #64748b;
    }

    .spark-grid {
        grid-size: 2 2;
        grid-gutter: 1 2;
        height: auto;
        margin-bottom: 1;
    }
    .spark-card {
        border: round #1e293b;
        background: #0f172a;
        padding: 0 2;
        height: 6;
    }
    .spark-title {
        color: #94a3b8;
        text-style: bold;
    }
    Sparkline {
        height: 3;
    }
    #spark-decode > .sparkline--max-color { color: #f59e0b; }
    #spark-decode > .sparkline--min-color { color: #451a03; }
    #spark-prefill > .sparkline--max-color { color: #38bdf8; }
    #spark-prefill > .sparkline--min-color { color: #082f49; }
    #spark-kv > .sparkline--max-color { color: #4ade80; }
    #spark-kv > .sparkline--min-color { color: #052e16; }
    #spark-streams > .sparkline--max-color { color: #c084fc; }
    #spark-streams > .sparkline--min-color { color: #3b0764; }

    .panel {
        border: round #1e293b;
        background: #0f172a;
        padding: 1 2;
        height: auto;
        margin-bottom: 1;
    }
    .panel-title {
        color: #f59e0b;
        text-style: bold;
        margin-bottom: 1;
    }

    .spec-kpi-grid {
        grid-size: 4 1;
        grid-gutter: 1 2;
        height: auto;
        margin-bottom: 1;
    }

    DataTable {
        background: #0f172a;
        border: round #1e293b;
        height: 1fr;
    }
    #latency-table {
        height: 14;
        margin-bottom: 1;
    }
    #explorer-filter {
        margin-bottom: 1;
        background: #0f172a;
        border: round #334155;
    }
    #explorer-table {
        height: 1fr;
        min-height: 10;
    }
    #explorer-inspector {
        height: 8;
        border: round #f59e0b;
        background: #0f172a;
        padding: 0 2;
        margin-top: 1;
    }
    """

    def __init__(
        self,
        url: str,
        token: str = "",
        interval: float = 1.0,
        insecure: bool = False,
    ) -> None:
        super().__init__()
        self.raw_url = url
        self.metrics_url, self.models_url = normalize_urls(url)
        self.token = token
        self.interval = max(0.5, min(10.0, interval))
        self.insecure = insecure
        self.paused = False

        self.client: Optional[httpx.AsyncClient] = None
        self.poll_timer = None

        self.snapshots: Deque[ScrapeSnapshot] = deque(maxlen=120)
        self.decode_hist: Deque[float] = deque(maxlen=90)
        self.prefill_hist: Deque[float] = deque(maxlen=90)
        self.kv_hist: Deque[float] = deque(maxlen=90)
        self.streams_hist: Deque[float] = deque(maxlen=90)
        self.peak_decode_tps: float = 0.0

        self.model_info_fetched: bool = False
        self.max_model_len: Optional[int] = None
        self.served_model_id: str = ""
        self.last_error: str = ""

        self.explorer_rows: Dict[str, ExplorerRow] = {}
        self.selected_explorer_key: Optional[str] = None

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static("VLLM-SCOPE", id="brand")
            yield Static(f"Connecting to {self.metrics_url} …", id="top-meta")
            yield Static("CONNECTING", id="top-status")

        with TabbedContent(initial="tab-overview", id="tabs"):
            with TabPane("1 · Overview", id="tab-overview"):
                with VerticalScroll():
                    with Grid(classes="kpi-grid"):
                        with Vertical(classes="kpi-card-highlight"):
                            yield Static("STREAMS", classes="kpi-label")
                            yield Static("—", id="kpi-streams-val", classes="kpi-val")
                            yield Static("waiting / preemptions", id="kpi-streams-sub", classes="kpi-sub")
                        with Vertical(classes="kpi-card"):
                            yield Static("DECODE THROUGHPUT", classes="kpi-label")
                            yield Static("—", id="kpi-decode-val", classes="kpi-val")
                            yield Static("peak / per-stream", id="kpi-decode-sub", classes="kpi-sub")
                        with Vertical(classes="kpi-card"):
                            yield Static("PREFILL THROUGHPUT", classes="kpi-label")
                            yield Static("—", id="kpi-prefill-val", classes="kpi-val")
                            yield Static("session prompt total", id="kpi-prefill-sub", classes="kpi-sub")
                        with Vertical(classes="kpi-card"):
                            yield Static("KV CACHE", classes="kpi-label")
                            yield Static("—", id="kpi-kv-val", classes="kpi-val")
                            yield Static("blocks & capacity", id="kpi-kv-sub", classes="kpi-sub")
                        with Vertical(classes="kpi-card"):
                            yield Static("PREFIX CACHE HIT", classes="kpi-label")
                            yield Static("—", id="kpi-prefix-val", classes="kpi-val")
                            yield Static("window / cumulative", id="kpi-prefix-sub", classes="kpi-sub")
                        with Vertical(classes="kpi-card"):
                            yield Static("SPEC DECODE & GPU EST.", classes="kpi-label")
                            yield Static("—", id="kpi-spec-val", classes="kpi-val")
                            yield Static("VRAM read GB/s · TFLOP/s", id="kpi-spec-sub", classes="kpi-sub")

                    with Grid(classes="spark-grid"):
                        with Vertical(classes="spark-card"):
                            yield Static("Decode tok/s (live)", id="spark-decode-lbl", classes="spark-title")
                            yield Sparkline([], id="spark-decode")
                        with Vertical(classes="spark-card"):
                            yield Static("Prefill tok/s (live)", id="spark-prefill-lbl", classes="spark-title")
                            yield Sparkline([], id="spark-prefill")
                        with Vertical(classes="spark-card"):
                            yield Static("KV Cache % (live)", id="spark-kv-lbl", classes="spark-title")
                            yield Sparkline([], id="spark-kv")
                        with Vertical(classes="spark-card"):
                            yield Static("Active + Waiting Streams", id="spark-streams-lbl", classes="spark-title")
                            yield Sparkline([], id="spark-streams")

                    with Vertical(classes="panel"):
                        yield Static("LIVE DIAGNOSTIC ADVISOR", classes="panel-title")
                        yield Static("Waiting for first scrape…", id="diagnostics-body")

            with TabPane("2 · Latency", id="tab-latency"):
                with VerticalScroll():
                    yield DataTable(id="latency-table", cursor_type="row")
                    with Vertical(classes="panel"):
                        yield Static("HOW TO READ LATENCY METRICS", classes="panel-title")
                        yield Static(
                            "[bold #f59e0b]TTFT[/] (Time To First Token): queue wait + uncached prefill. High prefix cache keeps TTFT low.\n"
                            "[bold #38bdf8]ITL[/] (Inter-Token Latency): gap between streamed tokens. [bold]1000 / ITL(ms) ≈ per-stream tok/s[/] (e.g. 12 ms ≈ 83 tok/s).\n"
                            "[bold #4ade80]Queue Time[/]: time waiting before prefill starts. Should stay near 0 unless concurrency or KV cache is full.\n"
                            "[bold #c084fc]Recent (~60s)[/] shows current server behavior using histogram bucket deltas; [bold]Cumulative[/] is since server boot.",
                            id="latency-guide",
                        )

            with TabPane("3 · Spec Decode", id="tab-spec"):
                with VerticalScroll():
                    with Grid(classes="spec-kpi-grid"):
                        with Vertical(classes="kpi-card-highlight"):
                            yield Static("ACCEPTANCE RATE", classes="kpi-label")
                            yield Static("—", id="spec-acc-val", classes="kpi-val")
                            yield Static("recent / cumulative", id="spec-acc-sub", classes="kpi-sub")
                        with Vertical(classes="kpi-card"):
                            yield Static("MEAN TOKENS / STEP", classes="kpi-label")
                            yield Static("—", id="spec-len-val", classes="kpi-val")
                            yield Static("1 + accepted / drafts", id="spec-len-sub", classes="kpi-sub")
                        with Vertical(classes="kpi-card"):
                            yield Static("DRAFT ROUNDS", classes="kpi-label")
                            yield Static("—", id="spec-drafts-val", classes="kpi-val")
                            yield Static("drafts/s live", id="spec-drafts-sub", classes="kpi-sub")
                        with Vertical(classes="kpi-card"):
                            yield Static("TOKENS ACCEPTED", classes="kpi-label")
                            yield Static("—", id="spec-toks-val", classes="kpi-val")
                            yield Static("of total draft tokens", id="spec-toks-sub", classes="kpi-sub")

                    with Vertical(classes="panel"):
                        yield Static("ACCEPTANCE BY DRAFT POSITION (DECAY CURVE)", classes="panel-title")
                        yield Static("Waiting for spec-decode metrics…", id="spec-per-pos")

            with TabPane("4 · KV & Cache", id="tab-kv"):
                with VerticalScroll():
                    with Vertical(classes="panel"):
                        yield Static("KV CACHE & PREFIX CACHE STATUS", classes="panel-title")
                        yield Static("Waiting for KV cache metrics…", id="kv-summary")
                    with Vertical(classes="panel"):
                        yield Static("ENGINE KV CONFIGURATION (cache_config_info)", classes="panel-title")
                        yield Static("—", id="kv-config")
                    with Vertical(classes="panel"):
                        yield Static("FINISHED REQUESTS & PROMPT SOURCES", classes="panel-title")
                        yield Static("—", id="kv-requests")

            with TabPane("5 · Explorer", id="tab-explorer"):
                yield Input(placeholder="Filter metrics by name, category, or label (press / to focus, Esc to clear)…", id="explorer-filter")
                yield DataTable(id="explorer-table", cursor_type="row")
                with VerticalScroll(id="explorer-inspector"):
                    yield Static("Select any metric row to inspect its meaning and live rate.", id="inspector-body")

        yield Footer()

    async def on_mount(self) -> None:
        self._init_tables()
        self._rebuild_http_client()
        self.poll_timer = self.set_interval(self.interval, self._poll_once)
        self.run_worker(self._poll_once(), exclusive=False)

    async def on_unmount(self) -> None:
        if self.client is not None:
            await self.client.aclose()

    def _rebuild_http_client(self) -> None:
        headers = {"Accept": "text/plain"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self.client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(4.0, connect=3.0),
            verify=not self.insecure,
            follow_redirects=True,
        )

    def _init_tables(self) -> None:
        lt = self.query_one("#latency-table", DataTable)
        lt.add_columns(
            "Metric",
            "Recent P50",
            "Recent P95",
            "Recent Mean",
            "All P50",
            "All P95",
            "All P99",
            "Count",
        )
        et = self.query_one("#explorer-table", DataTable)
        et.add_columns("Category", "Metric", "Type", "Value", "Rate /s", "Labels")

    def action_tab(self, tab_id: str) -> None:
        self.query_one("#tabs", TabbedContent).active = tab_id

    def action_focus_filter(self) -> None:
        self.query_one("#tabs", TabbedContent).active = "tab-explorer"
        self.query_one("#explorer-filter", Input).focus()

    def action_unfocus_filter(self) -> None:
        flt = self.query_one("#explorer-filter", Input)
        if flt.has_focus:
            self.query_one("#explorer-table", DataTable).focus()

    def action_toggle_pause(self) -> None:
        self.paused = not self.paused
        self._update_status_badge()

    def action_faster(self) -> None:
        self.interval = max(0.5, round(self.interval - 0.5, 1))
        self._reset_timer()

    def action_slower(self) -> None:
        self.interval = min(10.0, round(self.interval + 0.5, 1))
        self._reset_timer()

    def _reset_timer(self) -> None:
        if self.poll_timer is not None:
            self.poll_timer.stop()
        self.poll_timer = self.set_interval(self.interval, self._poll_once)
        self._update_status_badge()

    def action_reset_history(self) -> None:
        self.snapshots.clear()
        self.decode_hist.clear()
        self.prefill_hist.clear()
        self.kv_hist.clear()
        self.streams_hist.clear()
        self.peak_decode_tps = 0.0
        self.run_worker(self._poll_once(), exclusive=False)

    def action_switch_url(self) -> None:
        def _on_dismiss(result: Optional[Tuple[str, str]]) -> None:
            if not result:
                return
            new_url, new_token = result
            self.raw_url = new_url
            self.token = new_token
            self.metrics_url, self.models_url = normalize_urls(new_url)
            self.model_info_fetched = False
            self.max_model_len = None
            self.served_model_id = ""
            self.last_error = ""
            self.snapshots.clear()
            self.decode_hist.clear()
            self.prefill_hist.clear()
            self.kv_hist.clear()
            self.streams_hist.clear()
            self.peak_decode_tps = 0.0
            old = self.client
            self._rebuild_http_client()
            if old is not None:
                self.run_worker(old.aclose(), exclusive=False)
            self.run_worker(self._poll_once(), exclusive=False)

        self.push_screen(EndpointModal(self.raw_url, self.token), _on_dismiss)

    @on(Input.Changed, "#explorer-filter")
    def _on_filter_changed(self) -> None:
        if self.snapshots:
            curr = self.snapshots[-1]
            prev = self.snapshots[-2] if len(self.snapshots) >= 2 else None
            self._render_explorer(curr, prev)

    @on(DataTable.RowHighlighted, "#explorer-table")
    def _on_explorer_row(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None or event.row_key.value is None:
            return
        self.selected_explorer_key = str(event.row_key.value)
        self._render_inspector()

    def _update_status_badge(self) -> None:
        badge = self.query_one("#top-status", Static)
        if self.paused:
            badge.update(Text(f" PAUSED ({self.interval:.1f}s) ", style="bold #090d16 on #94a3b8"))
        elif self.last_error:
            badge.update(Text(" DISCONNECTED ", style="bold #fff on #dc2626"))
        else:
            badge.update(Text(f" LIVE · {self.interval:.1f}s ", style="bold #052e16 on #4ade80"))

    async def _fetch_model_info_once(self) -> None:
        if self.model_info_fetched or self.client is None:
            return
        self.model_info_fetched = True
        try:
            resp = await self.client.get(self.models_url)
            if resp.status_code == 200:
                payload = resp.json()
                data = payload.get("data") or []
                if data and isinstance(data[0], dict):
                    self.served_model_id = str(data[0].get("id") or "")
                    mml = data[0].get("max_model_len")
                    if isinstance(mml, int):
                        self.max_model_len = mml
        except Exception:
            pass

    async def _poll_once(self) -> None:
        if self.paused or self.client is None:
            return
        try:
            t0 = time.monotonic()
            resp = await self.client.get(self.metrics_url)
            resp.raise_for_status()
            snap = parse_prometheus_text(resp.text, timestamp=time.monotonic())
            scrape_ms = (time.monotonic() - t0) * 1000.0
            self.last_error = ""
            self.snapshots.append(snap)
            if not self.model_info_fetched:
                self.run_worker(self._fetch_model_info_once(), exclusive=False)
            self._render_all(scrape_ms)
        except Exception as exc:
            self.last_error = str(exc)
            self._update_status_badge()
            self.query_one("#top-meta", Static).update(
                f"[bold #f87171]{self.metrics_url}[/]  ·  {self.last_error[:90]}  [dim](press u to change URL)[/]"
            )

    def _window_prev(self, seconds: float = 60.0) -> Optional[ScrapeSnapshot]:
        if len(self.snapshots) < 2:
            return None
        now = self.snapshots[-1].timestamp
        chosen = self.snapshots[0]
        for s in self.snapshots:
            if now - s.timestamp <= seconds:
                return s
            chosen = s
        return chosen

    def _render_all(self, scrape_ms: float) -> None:
        curr = self.snapshots[-1]
        prev = self.snapshots[-2] if len(self.snapshots) >= 2 else None
        win_prev = self._window_prev(60.0)

        # Header
        model_label = curr.model_name or self.served_model_id or "unknown model"
        ctx_str = f" · ctx {self.max_model_len:,}" if self.max_model_len else ""
        self.query_one("#top-meta", Static).update(
            f"[bold #f8fafc]{model_label}[/][#94a3b8]{ctx_str}  │  {self.metrics_url}  │  scrape {scrape_ms:.0f} ms[/]"
        )
        self._update_status_badge()

        # Core live metrics
        running = int(round(curr.sum_metric("vllm:num_requests_running")))
        waiting = int(round(curr.sum_metric("vllm:num_requests_waiting")))
        wait_cap = int(round(curr.sum_metric("vllm:num_requests_waiting_by_reason", {"reason": "capacity"})))
        wait_def = int(round(curr.sum_metric("vllm:num_requests_waiting_by_reason", {"reason": "deferred"})))
        kv_pct = curr.sum_metric("vllm:kv_cache_usage_perc") * 100.0
        preempt_tot = int(round(curr.sum_metric("vllm:num_preemptions_total")))
        preempt_recent = (
            int(round(max(0.0, curr.sum_metric("vllm:num_preemptions_total") - win_prev.sum_metric("vllm:num_preemptions_total"))))
            if win_prev
            else 0
        )

        decode_tps = rate_between(curr, prev, "vllm:generation_tokens_total")
        prefill_tps = rate_between(curr, prev, "vllm:prompt_tokens_total")
        if "strata:live_decode_tps" in curr.families:
            decode_tps = curr.sum_metric("strata:live_decode_tps")
            prefill_tps = curr.sum_metric("strata:live_prefill_tps")

        # Estimate active chunked prefill speed from KV cache growth (vLLM V1 buffers prompt_tokens_total until prefill ends)
        cfg_samples = curr.samples_of("vllm:cache_config_info")
        kv_cap_tokens = 0.0
        if cfg_samples:
            lbls = cfg_samples[0].labels
            sz = lbls.get("kv_cache_size_tokens")
            if sz and sz.isdigit():
                kv_cap_tokens = float(int(sz))
            else:
                try:
                    kv_cap_tokens = float(int(lbls.get("block_size", "0")) * int(lbls.get("num_gpu_blocks", "0")))
                except ValueError:
                    kv_cap_tokens = 0.0
        est_chunk_prefill_tps = 0.0
        if prev is not None and kv_cap_tokens > 0 and running > 0:
            dt = curr.timestamp - prev.timestamp
            dkv = curr.sum_metric("vllm:kv_cache_usage_perc") - prev.sum_metric("vllm:kv_cache_usage_perc")
            if dt > 0.05 and dkv > 0:
                kv_growth_tps = (dkv * kv_cap_tokens) / dt
                if kv_growth_tps > decode_tps + 100.0:
                    est_chunk_prefill_tps = kv_growth_tps - decode_tps

        if decode_tps > self.peak_decode_tps:
            self.peak_decode_tps = decode_tps

        self.decode_hist.append(decode_tps)
        self.prefill_hist.append(prefill_tps if prefill_tps > 0 else est_chunk_prefill_tps)
        self.kv_hist.append(kv_pct)
        self.streams_hist.append(float(running + waiting))

        # Prefix cache (cumulative + 60s window)
        p_hits = curr.sum_metric("vllm:prefix_cache_hits_total")
        p_queries = curr.sum_metric("vllm:prefix_cache_queries_total")
        p_hit_pct = (p_hits / p_queries * 100.0) if p_queries > 0 else 0.0
        win_hit_pct = p_hit_pct
        recent_p_hit: Optional[float] = None
        recent_p_queries = 0.0
        if win_prev is not None:
            dw_q = p_queries - win_prev.sum_metric("vllm:prefix_cache_queries_total")
            dw_h = p_hits - win_prev.sum_metric("vllm:prefix_cache_hits_total")
            if dw_q > 0:
                recent_p_queries = dw_q
                win_hit_pct = max(0.0, min(100.0, dw_h / dw_q * 100.0))
                recent_p_hit = win_hit_pct

        # Spec decode & estimated hardware
        drafts = curr.sum_metric("vllm:spec_decode_num_drafts_total")
        draft_toks = curr.sum_metric("vllm:spec_decode_num_draft_tokens_total")
        acc_toks = curr.sum_metric("vllm:spec_decode_num_accepted_tokens_total")
        spec_acc_pct = (acc_toks / draft_toks * 100.0) if draft_toks > 0 else None
        mean_acc_len = (1.0 + acc_toks / drafts) if drafts > 0 else None

        read_gb_s = rate_between(curr, prev, "vllm:estimated_read_bytes_per_gpu_total") / 1e9
        tflops_s = rate_between(curr, prev, "vllm:estimated_flops_per_gpu_total") / 1e12

        # Overview KPI Cards
        wait_color = "#f59e0b" if waiting > 0 else "#4ade80"
        self.query_one("#kpi-streams-val", Static).update(
            f"[bold #4ade80]{running}[/] running  ·  [bold {wait_color}]{waiting}[/] waiting"
        )
        self.query_one("#kpi-streams-sub", Static).update(
            f"cap={wait_cap} def={wait_def}  ·  preemptions: {preempt_tot}"
        )

        per_stream = decode_tps / running if running > 0 else 0.0
        self.query_one("#kpi-decode-val", Static).update(f"[bold #f59e0b]{decode_tps:.1f} tok/s[/]")
        self.query_one("#kpi-decode-sub", Static).update(
            f"peak {self.peak_decode_tps:.1f} · ~{per_stream:.1f}/stream · total {fmt_num(curr.sum_metric('vllm:generation_tokens_total'))}"
        )

        if prefill_tps > 0:
            self.query_one("#kpi-prefill-val", Static).update(f"[bold #38bdf8]{prefill_tps:.1f} tok/s[/]")
        elif est_chunk_prefill_tps >= 150.0:
            self.query_one("#kpi-prefill-val", Static).update(f"[bold #f59e0b]~{est_chunk_prefill_tps:,.0f} tok/s[/] [dim](chunking)[/]")
        else:
            self.query_one("#kpi-prefill-val", Static).update("[bold #38bdf8]0.0 tok/s[/]")
        self.query_one("#kpi-prefill-sub", Static).update(
            f"session total: {fmt_num(curr.sum_metric('vllm:prompt_tokens_total'))} prompt tokens"
        )

        kv_color = "#f87171" if kv_pct >= 88 else ("#f59e0b" if kv_pct >= 70 else "#4ade80")
        self.query_one("#kpi-kv-val", Static).update(f"[bold {kv_color}]{kv_pct:.1f}%[/]  [{kv_color}]{bar_gauge(kv_pct, 14)}[/]")
        kv_sub = "GPU KV blocks"
        if cfg_samples:
            lbls = cfg_samples[0].labels
            sz = lbls.get("kv_cache_size_tokens")
            mem = lbls.get("kv_cache_memory_bytes")
            dt_str = lbls.get("cache_dtype", "auto")
            if sz and sz.isdigit():
                mem_gb = f" · {int(mem) / 1e9:.2f} GB" if mem and mem.isdigit() else ""
                kv_sub = f"{int(sz):,} KV tok{mem_gb} · dtype={dt_str}"
            else:
                bs = lbls.get("block_size", "?")
                nb = lbls.get("num_gpu_blocks", "?")
                kv_sub = f"block={bs} × {nb} blocks · dtype={dt_str}"
        self.query_one("#kpi-kv-sub", Static).update(kv_sub)

        self.query_one("#kpi-prefix-val", Static).update(f"[bold #38bdf8]{p_hit_pct:.1f}%[/]  [dim](60s: {win_hit_pct:.1f}%)[/]")
        self.query_one("#kpi-prefix-sub", Static).update(
            f"{fmt_num(p_hits)} hits / {fmt_num(p_queries)} queried"
        )

        if spec_acc_pct is not None and mean_acc_len is not None:
            self.query_one("#kpi-spec-val", Static).update(
                f"[bold #c084fc]{spec_acc_pct:.1f}%[/]  ({mean_acc_len:.2f} tok/step)"
            )
        else:
            self.query_one("#kpi-spec-val", Static).update("[dim]Spec decode off[/]")
        self.query_one("#kpi-spec-sub", Static).update(
            f"est. {read_gb_s:.0f} GB/s/GPU · {tflops_s:.1f} TFLOP/s/GPU"
        )

        # Sparklines
        self.query_one("#spark-decode-lbl", Static).update(f"Decode tok/s  [bold #f59e0b]{decode_tps:.1f}[/]")
        self.query_one("#spark-decode", Sparkline).data = list(self.decode_hist)
        prefill_disp = f"[bold #38bdf8]{prefill_tps:.1f}[/]" if prefill_tps > 0 else (f"[bold #f59e0b]~{est_chunk_prefill_tps:,.0f} (chunking)[/]" if est_chunk_prefill_tps >= 150.0 else "[bold #38bdf8]0.0[/]")
        self.query_one("#spark-prefill-lbl", Static).update(f"Prefill tok/s  {prefill_disp}")
        self.query_one("#spark-prefill", Sparkline).data = list(self.prefill_hist)
        self.query_one("#spark-kv-lbl", Static).update(f"KV Cache %  [bold {kv_color}]{kv_pct:.1f}%[/]")
        self.query_one("#spark-kv", Sparkline).data = list(self.kv_hist)
        self.query_one("#spark-streams-lbl", Static).update(f"Streams (run+wait)  [bold #c084fc]{running}+{waiting}[/]")
        self.query_one("#spark-streams", Sparkline).data = list(self.streams_hist)

        # Diagnostics Advisor
        notes = build_diagnostics(
            running=running,
            waiting=waiting,
            waiting_capacity=wait_cap,
            waiting_deferred=wait_def,
            kv_pct=kv_pct,
            preemptions_total=preempt_tot,
            preemptions_recent=preempt_recent,
            decode_tps=decode_tps,
            prefill_tps=prefill_tps,
            est_chunk_prefill_tps=est_chunk_prefill_tps,
            prefix_hit_pct=p_hit_pct,
            recent_prefix_hit_pct=recent_p_hit,
            recent_prefix_queries=recent_p_queries,
            prefix_queries=p_queries,
            spec_acc_pct=spec_acc_pct,
            mean_accept_len=mean_acc_len,
        )
        sev_style = {
            "ok": "[bold #052e16 on #4ade80] OK [/]",
            "info": "[bold #082f49 on #38bdf8] INFO [/]",
            "warn": "[bold #451a03 on #f59e0b] WARN [/]",
            "crit": "[bold #fff on #dc2626] CRIT [/]",
        }
        diag_lines = [f"{sev_style.get(sev, '[INFO]')}  {msg}" for sev, msg in notes]
        self.query_one("#diagnostics-body", Static).update("\n".join(diag_lines))

        # Other tabs
        self._render_latency(curr, win_prev)
        self._render_spec(curr, prev, win_prev)
        self._render_kv(curr, win_prev)
        self._render_explorer(curr, prev)

    def _render_latency(self, curr: ScrapeSnapshot, win_prev: Optional[ScrapeSnapshot]) -> None:
        lt = self.query_one("#latency-table", DataTable)
        lt.clear()
        rows_spec = [
            ("TTFT (Time To First Token)", "vllm:time_to_first_token_seconds", "sec"),
            ("ITL (Inter-Token Latency)", "vllm:inter_token_latency_seconds", "ms"),
            ("TPOT (Time Per Output Token)", "vllm:request_time_per_output_token_seconds", "ms"),
            ("Queue Wait Time", "vllm:request_queue_time_seconds", "sec"),
            ("Prefill Time", "vllm:request_prefill_time_seconds", "sec"),
            ("Decode Time", "vllm:request_decode_time_seconds", "sec"),
            ("E2E Request Latency", "vllm:e2e_request_latency_seconds", "sec"),
            ("Prompt Tokens / Request", "vllm:request_prompt_tokens", "tok"),
            ("Output Tokens / Request", "vllm:request_generation_tokens", "tok"),
            ("Tokens / Iteration Batch", "vllm:iteration_tokens_total", "tok"),
        ]
        for title, metric, unit in rows_spec:
            all_st = compute_histogram_stats(curr, metric, None)
            rec_st = compute_histogram_stats(curr, metric, win_prev) if win_prev else all_st
            if unit == "tok":
                f = fmt_tok
            elif unit == "ms":
                f = lambda v: fmt_sec(v, ms_mode=True)
            else:
                f = lambda v: fmt_sec(v, ms_mode=False)
            lt.add_row(
                title,
                f(rec_st.p50),
                f(rec_st.p95),
                f(rec_st.mean),
                f(all_st.p50),
                f(all_st.p95),
                f(all_st.p99),
                fmt_num(all_st.count),
            )

    def _render_spec(
        self,
        curr: ScrapeSnapshot,
        prev: Optional[ScrapeSnapshot],
        win_prev: Optional[ScrapeSnapshot],
    ) -> None:
        drafts = curr.sum_metric("vllm:spec_decode_num_drafts_total")
        draft_toks = curr.sum_metric("vllm:spec_decode_num_draft_tokens_total")
        acc_toks = curr.sum_metric("vllm:spec_decode_num_accepted_tokens_total")
        ver_toks = curr.sum_metric("vllm:spec_decode_num_verified_tokens_total") or draft_toks
        drafts_rate = rate_between(curr, prev, "vllm:spec_decode_num_drafts_total")

        if draft_toks <= 0:
            self.query_one("#spec-acc-val", Static).update("[dim]Disabled[/]")
            self.query_one("#spec-len-val", Static).update("—")
            self.query_one("#spec-drafts-val", Static).update("0")
            self.query_one("#spec-toks-val", Static).update("0")
            self.query_one("#spec-per-pos", Static).update(
                "[dim]No speculative decoding metrics reported by this server.[/]"
            )
            return

        acc_pct = acc_toks / draft_toks * 100.0
        rec_acc_pct = acc_pct
        if win_prev is not None:
            dw_d = draft_toks - win_prev.sum_metric("vllm:spec_decode_num_draft_tokens_total")
            dw_a = acc_toks - win_prev.sum_metric("vllm:spec_decode_num_accepted_tokens_total")
            if dw_d > 0:
                rec_acc_pct = max(0.0, min(100.0, dw_a / dw_d * 100.0))

        mean_len = 1.0 + (acc_toks / drafts if drafts > 0 else 0.0)
        self.query_one("#spec-acc-val", Static).update(f"[bold #c084fc]{acc_pct:.1f}%[/]")
        self.query_one("#spec-acc-sub", Static).update(f"recent 60s: {rec_acc_pct:.1f}%")
        self.query_one("#spec-len-val", Static).update(f"[bold #f59e0b]{mean_len:.2f} tok/step[/]")
        self.query_one("#spec-len-sub", Static).update(f"avg depth: {draft_toks / max(1.0, drafts):.2f} draft tok/round")
        self.query_one("#spec-drafts-val", Static).update(f"[bold #f8fafc]{fmt_num(drafts)}[/]")
        self.query_one("#spec-drafts-sub", Static).update(f"{drafts_rate:.1f} rounds/s live")
        self.query_one("#spec-toks-val", Static).update(f"[bold #4ade80]{fmt_num(acc_toks)}[/]")
        self.query_one("#spec-toks-sub", Static).update(f"of {fmt_num(ver_toks)} verified draft tokens")

        # Per-position acceptance decay bars
        acc_by_pos: Dict[int, float] = {}
        ver_by_pos: Dict[int, float] = {}
        for s in curr.samples_of("vllm:spec_decode_num_accepted_tokens_per_pos_total"):
            pos = s.labels.get("position")
            if pos is not None and pos.isdigit():
                acc_by_pos[int(pos)] = acc_by_pos.get(int(pos), 0.0) + s.value
        for s in curr.samples_of("vllm:spec_decode_num_verified_tokens_per_pos_total"):
            pos = s.labels.get("position")
            if pos is not None and pos.isdigit():
                ver_by_pos[int(pos)] = ver_by_pos.get(int(pos), 0.0) + s.value

        positions = sorted(set(acc_by_pos) | set(ver_by_pos))
        if not positions:
            self.query_one("#spec-per-pos", Static).update("[dim]Per-position breakdown not exposed on this vLLM build.[/]")
            return

        lines: List[str] = []
        for pos in positions:
            a = acc_by_pos.get(pos, 0.0)
            v = ver_by_pos.get(pos, 0.0) or drafts
            pct = (a / v * 100.0) if v > 0 else 0.0
            color = "#4ade80" if pct >= 55 else ("#f59e0b" if pct >= 30 else "#f87171")
            lines.append(
                f"  pos {pos:<2d}  [{color}]{bar_gauge(pct, 34)}[/]  [bold {color}]{pct:5.1f}%[/]   [dim]({fmt_num(a)} / {fmt_num(v)})[/]"
            )
        self.query_one("#spec-per-pos", Static).update("\n".join(lines))

    def _render_kv(self, curr: ScrapeSnapshot, win_prev: Optional[ScrapeSnapshot]) -> None:
        kv_pct = curr.sum_metric("vllm:kv_cache_usage_perc") * 100.0
        p_hits = curr.sum_metric("vllm:prefix_cache_hits_total")
        p_queries = curr.sum_metric("vllm:prefix_cache_queries_total")
        p_hit_pct = (p_hits / p_queries * 100.0) if p_queries > 0 else 0.0
        preempt = int(round(curr.sum_metric("vllm:num_preemptions_total")))
        ext_hits = curr.sum_metric("vllm:external_prefix_cache_hits_total")
        ext_q = curr.sum_metric("vllm:external_prefix_cache_queries_total")
        mm_hits = curr.sum_metric("vllm:mm_cache_hits_total")
        mm_q = curr.sum_metric("vllm:mm_cache_queries_total")

        kv_color = "#f87171" if kv_pct >= 88 else ("#f59e0b" if kv_pct >= 70 else "#4ade80")
        summary = [
            f"  KV Cache Usage:      [{kv_color}]{bar_gauge(kv_pct, 32)}[/]  [bold {kv_color}]{kv_pct:.2f}%[/]",
            f"  Prefix Cache Hits:   [bold #38bdf8]{p_hit_pct:.2f}%[/]  ({fmt_num(p_hits)} hits / {fmt_num(p_queries)} queried tokens)",
            f"  Preemptions Total:   [bold {'#f87171' if preempt > 0 else '#4ade80'}]{preempt}[/]",
        ]
        if ext_q > 0:
            summary.append(f"  External KV Cache:   {ext_hits / ext_q * 100.0:.1f}% ({fmt_num(ext_hits)} / {fmt_num(ext_q)})")
        if mm_q > 0:
            summary.append(f"  Multimodal Cache:    {mm_hits / mm_q * 100.0:.1f}% ({fmt_num(mm_hits)} / {fmt_num(mm_q)})")
        self.query_one("#kv-summary", Static).update("\n".join(summary))

        # cache_config_info labels
        cfg_samples = curr.samples_of("vllm:cache_config_info")
        if cfg_samples:
            lbls = cfg_samples[0].labels
            cfg_lines = []
            try:
                bs = int(lbls.get("block_size", "0"))
                nb = int(lbls.get("num_gpu_blocks", "0"))
                if bs > 0 and nb > 0:
                    cfg_lines.append(f"  [bold #f59e0b]Total GPU KV Capacity:[/]  [bold #f8fafc]{bs * nb:,} tokens[/]  ({nb:,} blocks × {bs} tok/block)")
            except ValueError:
                pass
            for k in sorted(lbls):
                if k in ("engine", "model_name"):
                    continue
                cfg_lines.append(f"  [dim]{k:<28}[/] {lbls[k]}")
            self.query_one("#kv-config", Static).update("\n".join(cfg_lines))
        else:
            self.query_one("#kv-config", Static).update("[dim]cache_config_info not exposed.[/]")

        # Finished requests & prompt sources
        req_lines = []
        fin = curr.samples_of("vllm:request_success_total")
        if fin:
            parts = [f"[bold]{s.labels.get('finished_reason', '?')}[/]={fmt_num(s.value)}" for s in fin]
            req_lines.append("  Finished requests:   " + "  ·  ".join(parts))
        srcs = curr.samples_of("vllm:prompt_tokens_by_source_total")
        if srcs:
            parts = [f"[bold]{s.labels.get('source', '?')}[/]={fmt_num(s.value)}" for s in srcs]
            req_lines.append("  Prompt by source:    " + "  ·  ".join(parts))
        cached_srcs = curr.samples_of("vllm:prompt_tokens_cached_by_source_total")
        if cached_srcs:
            parts = [f"[bold]{s.labels.get('source', '?')}[/]={fmt_num(s.value)}" for s in cached_srcs]
            req_lines.append("  Cached by source:    " + "  ·  ".join(parts))
        tools = curr.sum_metric("vllm:tool_call_parser_invocations_total")
        if tools > 0:
            req_lines.append(f"  Tool call parses:    {fmt_num(tools)}")
        self.query_one("#kv-requests", Static).update("\n".join(req_lines) if req_lines else "[dim]No completed requests yet.[/]")

    def _render_explorer(self, curr: ScrapeSnapshot, prev: Optional[ScrapeSnapshot]) -> None:
        query = self.query_one("#explorer-filter", Input).value.strip().lower()
        dt = (curr.timestamp - prev.timestamp) if prev else 0.0
        et = self.query_one("#explorer-table", DataTable)

        rows: List[ExplorerRow] = []
        for fam_name in sorted(curr.families):
            fam = curr.families[fam_name]
            if fam_name.endswith("_created"):
                continue
            guide = guide_for(fam_name, fam.help)
            # Collapse histogram buckets in the explorer to _count and _sum so the table stays scannable.
            for s in fam.samples:
                if fam.mtype == "histogram" and s.name.endswith("_bucket"):
                    continue
                lbl_txt = s.labels_text()
                hay = f"{guide.category} {s.name} {fam.mtype} {lbl_txt} {fam.help}".lower()
                if query and query not in hay:
                    continue
                rate_val: Optional[float] = None
                if prev is not None and dt > 0.05 and (fam.mtype == "counter" or s.name.endswith("_sum") or s.name.endswith("_count")):
                    prev_v = prev.flat.get((s.name, s.label_key()))
                    if prev_v is not None:
                        rate_val = max(0.0, (s.value - prev_v) / dt)
                rkey = f"{s.name}|{lbl_txt}"
                rows.append(
                    ExplorerRow(
                        key=rkey,
                        category=guide.category,
                        name=s.name,
                        mtype=fam.mtype,
                        value=s.value,
                        rate=rate_val,
                        labels_text=lbl_txt,
                        help_text=fam.help,
                    )
                )

        self.explorer_rows = {r.key: r for r in rows}

        # Preserve scroll/cursor row index smoothly across polls
        prev_cursor = et.cursor_row
        et.clear()
        for r in rows:
            rate_str = f"{fmt_num(r.rate)}/s" if r.rate is not None else "—"
            et.add_row(
                r.category,
                r.name.removeprefix("vllm:"),
                r.mtype,
                fmt_num(r.value),
                rate_str,
                r.labels_text[:48],
                key=r.key,
            )
        if rows:
            target = min(max(0, prev_cursor), len(rows) - 1)
            et.move_cursor(row=target, animate=False)
            if self.selected_explorer_key not in self.explorer_rows:
                self.selected_explorer_key = rows[target].key
            self._render_inspector()

    def _render_inspector(self) -> None:
        body = self.query_one("#inspector-body", Static)
        if not self.selected_explorer_key or self.selected_explorer_key not in self.explorer_rows:
            body.update("[dim]Select any metric row to inspect its meaning and live rate.[/]")
            return
        r = self.explorer_rows[self.selected_explorer_key]
        g = guide_for(r.name, r.help_text)
        rate_str = f"  ·  rate: [bold #38bdf8]{fmt_num(r.rate)}/s[/]" if r.rate is not None else ""
        lines = [
            f"[bold #f59e0b]{g.title}[/]  [dim]({r.name} · {r.mtype})[/]   value: [bold #f8fafc]{fmt_num(r.value)}[/]{rate_str}",
            f"[bold #cbd5e1]Meaning:[/] {g.plain}",
            f"[bold #4ade80]Watch:[/]   {g.watch}",
        ]
        if r.labels_text:
            lines.append(f"[dim]Labels:  {r.labels_text}[/]")
        body.update("\n".join(lines))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="vllm-scope",
        description="Interactive Textual TUI for live vLLM /metrics (local or remote, no Prometheus/Grafana needed).",
    )
    p.add_argument(
        "url",
        nargs="?",
        default=os.environ.get("VLLM_SCOPE_URL", "http://127.0.0.1:8000"),
        help="vLLM base URL or /metrics URL (e.g. https://my-server:8000 or http://127.0.0.1:8000/metrics)",
    )
    p.add_argument("--token", default=os.environ.get("VLLM_SCOPE_TOKEN", ""), help="Optional Bearer token")
    p.add_argument("--interval", type=float, default=1.0, help="Refresh interval in seconds (default: 1.0)")
    p.add_argument("-k", "--insecure", action="store_true", help="Skip TLS certificate verification")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    app = VLLMScopeApp(
        url=args.url,
        token=args.token,
        interval=args.interval,
        insecure=args.insecure,
    )
    try:
        app.run()
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
