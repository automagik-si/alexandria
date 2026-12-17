import React, { useEffect, useMemo, useState } from "react";
import "./model-cards.css";

export interface ModelCardOrigin {
  type: "inherited_open_weights" | "alexandria_open_weights";
  label: string;
  published_openly_on_huggingface: boolean;
  future_own_weights_commitment: string;
}

export interface ModelCardChallenger {
  name: string;
  huggingface_url: string | null;
  license: string | null;
  released: string | null;
  note: string;
}

export interface ModelCardLiveReceipt {
  measured_at_utc: string | null;
  endpoint: string | null;
  attestation_kind?: string | null;
  quality_pass_rate: number | null;
  quality_pass_rate_pct?: number | null;
  prompts_passed: number | null;
  prompts_total: number | null;
  mean_decode_tps?: number | null;
  median_decode_tps: number | null;
  mean_ttft_ms?: number | null;
  max_ttft_ms?: number | null;
  p95_ttft_ms: number | null;
  latency_scope?: string | null;
  live_p50_ms?: number | null;
  isolated_p50_ms?: number | null;
  isolated_p95_ms?: number | null;
  verdict: string | null;
  receipt_path: string;
  receipt_sha256?: string | null;
}

export interface AlexModelCard {
  model_id: string;
  display_name: string;
  lane: string;
  lane_label: string;
  class: string;
  modality: string;
  stage: string;
  immutable_version: boolean;
  access: string;
  consent_default?: string | null;
  router_pool: string | null;
  current_open_choice: {
    repo: string;
    huggingface_url: string;
    license: string;
    active_params_b: number | null;
    total_params_b: number | null;
    origin: ModelCardOrigin;
  };
  speed_sla: Record<string, unknown>;
  limits: Record<string, unknown>;
  economics: {
    billing_mode: string;
    input_usd_per_1m: number;
    cache_read_usd_per_1m: number;
    output_usd_per_1m: number;
    dedicated_usd_per_gpu_hr: number | null;
    wh_per_1m_out: number;
    gco2e_per_1m_out: number;
    carbon_2x_usd_per_1m_out: number;
    carbon_status: string;
  };
  evolution: {
    held_out_eval: string | null;
    promotion_rule: string;
    challengers: ModelCardChallenger[];
    will_publish_own_weights_to_hf: boolean;
  };
  live_receipt: ModelCardLiveReceipt | null;
  links: {
    huggingface_weights: string;
    catalog_json: string;
    self_host_recipes: string;
    api_endpoint: string;
  };
}

export interface ModelCardsDocument {
  schema_version: string;
  updated_at: string;
  initiative: string;
  movement: string;
  price_version: string;
  effective_tax_rate: number;
  grid_region: string;
  carbon_credits_status: string;
  open_intelligence_pledge: string;
  lanes: Array<{ id: string; label: string }>;
  total_public_models: number;
  cards: AlexModelCard[];
}

export const DEFAULT_MODEL_CARDS_URL =
  "https://raw.githubusercontent.com/automagik-si/alexandria/dev/web/model-cards/model-cards.json";

function fmtUsd(v: number): string {
  if (v === 0) return "$0.00";
  if (v < 0.01) return `$${v.toFixed(4)}`;
  return `$${v.toFixed(4)}`;
}

export interface AlexModelCardsProps {
  /** Preloaded ModelCardsDocument or remote URL (defaults to canonical Alexandria GitHub raw feed). */
  data?: ModelCardsDocument;
  feedUrl?: string;
}

export function AlexModelCards({ data, feedUrl = DEFAULT_MODEL_CARDS_URL }: AlexModelCardsProps) {
  const [doc, setDoc] = useState<ModelCardsDocument | null>(data || null);
  const [error, setError] = useState<string | null>(null);
  const [activeLane, setActiveLane] = useState<string>("all");
  const [query, setQuery] = useState<string>("");

  useEffect(() => {
    if (data) {
      setDoc(data);
      return;
    }
    let cancelled = false;
    fetch(feedUrl)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((json: ModelCardsDocument) => {
        if (!cancelled) setDoc(json);
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      });
    return () => {
      cancelled = true;
    };
  }, [data, feedUrl]);

  const filtered = useMemo(() => {
    if (!doc) return [];
    const q = query.trim().toLowerCase();
    return doc.cards.filter((c) => {
      if (activeLane !== "all" && c.lane !== activeLane) return false;
      if (!q) return true;
      return (
        c.model_id.toLowerCase().includes(q) ||
        c.display_name.toLowerCase().includes(q) ||
        c.current_open_choice.repo.toLowerCase().includes(q) ||
        c.current_open_choice.license.toLowerCase().includes(q)
      );
    });
  }, [doc, activeLane, query]);

  if (error) {
    return (
      <section className="alex-cards-shell">
        <p>Could not load Alexandria Open Intelligence model cards: {error}</p>
      </section>
    );
  }
  if (!doc) {
    return (
      <section className="alex-cards-shell">
        <p>Loading Alexandria Open Intelligence model cards…</p>
      </section>
    );
  }

  return (
    <section className="alex-cards-shell" aria-label="Alexandria Open Intelligence Model Cards">
      <header className="alex-cards-header">
        <h2>Open Intelligence Model Cards</h2>
        <p>
          Every <code>alex-*</code> role names a capability and shows the active open-weight model
          behind it — exact Hugging Face weights, license, measured receipt when available, and
          energy cost — including when we train our own models and publish them openly back to
          Hugging Face.
        </p>
      </header>

      <div className="alex-pledge-banner">
        <strong>Our Open Intelligence Pledge:</strong> {doc.open_intelligence_pledge}
        <div className="alex-pledge-meta">
          <span>Models: {doc.total_public_models} public open-weight roles</span>
          <span>Price Version: {doc.price_version}</span>
          <span>Tax: {(doc.effective_tax_rate * 100).toFixed(0)}% por dentro</span>
          <span>Carbon 2x Removal: Proposal (until first public receipt)</span>
        </div>
      </div>

      <div className="alex-controls">
        <div className="alex-lane-tabs" role="tablist">
          <button
            type="button"
            className={`alex-lane-btn ${activeLane === "all" ? "active" : ""}`}
            onClick={() => setActiveLane("all")}
          >
            All ({doc.total_public_models})
          </button>
          {doc.lanes.map((lane) => (
            <button
              key={lane.id}
              type="button"
              className={`alex-lane-btn ${activeLane === lane.id ? "active" : ""}`}
              onClick={() => setActiveLane(lane.id)}
            >
              {lane.label}
            </button>
          ))}
        </div>

        <input
          type="search"
          className="alex-search-input"
          placeholder="Filter by role, weights, license…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
      </div>

      <div className="alex-cards-grid">
        {filtered.map((card) => {
          const isStt = card.economics.billing_mode === "per_audio_second_estimated";
          return (
            <article key={card.model_id} className="alex-card">
              <div className="alex-card-top">
                <div>
                  <h3 className="alex-model-id">{card.model_id}</h3>
                  <p className="alex-display-name">{card.display_name}</p>
                </div>
                <div className="alex-badges">
                  <span className={`alex-badge ${card.stage === "live_verified" ? "live" : ""}`}>
                    {card.stage}
                  </span>
                  <span className="alex-badge">{card.current_open_choice.license}</span>
                  {card.economics.billing_mode.includes("estimated") && (
                    <span className="alex-badge">estimated pricing</span>
                  )}
                  {card.immutable_version && <span className="alex-badge">immutable</span>}
                </div>
              </div>

              <div className="alex-choice-box">
                <p className="alex-choice-label">Current Active Open-Weight Choice</p>
                <a
                  className="alex-choice-repo"
                  href={card.current_open_choice.huggingface_url}
                  target="_blank"
                  rel="noreferrer"
                >
                  {card.current_open_choice.repo} ↗
                </a>
                <p className="alex-origin-note">
                  <strong>{card.current_open_choice.origin.label}.</strong>{" "}
                  {card.current_open_choice.origin.future_own_weights_commitment}
                </p>
              </div>

              <div className="alex-metrics-grid">
                <div className="alex-metric">
                  <span className="alex-metric-label">{isStt ? "Audio Rate" : "Input / 1M"}</span>
                  <span className="alex-metric-value">
                    {isStt ? `${fmtUsd(card.economics.output_usd_per_1m)}/hr` : fmtUsd(card.economics.input_usd_per_1m)}
                  </span>
                </div>
                <div className="alex-metric">
                  <span className="alex-metric-label">{isStt ? "Cache" : "Output / 1M"}</span>
                  <span className="alex-metric-value">
                    {isStt ? "streaming" : fmtUsd(card.economics.output_usd_per_1m)}
                  </span>
                </div>
                <div className="alex-metric">
                  <span className="alex-metric-label">Energy</span>
                  <span className="alex-metric-value">
                    {card.economics.wh_per_1m_out} Wh{isStt ? "/hr" : "/1M"}
                  </span>
                </div>
              </div>

              {card.live_receipt && (
                <div className="alex-live-strip">
                  {card.live_receipt.prompts_passed != null &&
                  card.live_receipt.prompts_total != null &&
                  (card.live_receipt.quality_pass_rate != null ||
                    card.live_receipt.quality_pass_rate_pct != null) ? (
                    <>
                      Live verified: {card.live_receipt.prompts_passed}/{card.live_receipt.prompts_total} quality ·{" "}
                    </>
                  ) : (
                    <>Hardware attestation · quality eval pending · </>
                  )}
                  {card.live_receipt.latency_scope === "co_resident_live_audit" ? (
                    <>
                      co-resident {card.live_receipt.p95_ttft_ms} ms p95
                      {card.live_receipt.isolated_p95_ms != null && (
                        <> (isolated {card.live_receipt.isolated_p95_ms} ms p95)</>
                      )}
                    </>
                  ) : card.live_receipt.latency_scope === "local_gpu_attestation" ? (
                    <>
                      {card.live_receipt.median_decode_tps} tok/s median
                      {card.live_receipt.mean_decode_tps != null && (
                        <> ({card.live_receipt.mean_decode_tps} mean)</>
                      )}{" "}
                      ·{" "}
                      {card.live_receipt.p95_ttft_ms != null
                        ? `${card.live_receipt.p95_ttft_ms} ms p95`
                        : `${card.live_receipt.mean_ttft_ms} ms mean`}{" "}
                      local GPU TTFT
                    </>
                  ) : (
                    <>
                      {card.live_receipt.median_decode_tps} tok/s · {card.live_receipt.p95_ttft_ms} ms WAN TTFT
                    </>
                  )}
                </div>
              )}

              <details className="alex-details">
                <summary>
                  Evolution, Challengers ({card.evolution.challengers.length}) &amp; Open Weights Pledge
                </summary>
                <p style={{ marginTop: 8 }}>
                  <strong>Promotion rule:</strong> {card.evolution.promotion_rule}
                </p>
                <p>
                  <strong>2x Carbon Removal:</strong>{" "}
                  <span className="alex-badge proposal">Proposal</span> ($
                  {card.economics.carbon_2x_usd_per_1m_out.toFixed(5)} pass-through, 0% margin)
                </p>
                {card.evolution.challengers.length > 0 && (
                  <ul className="alex-challenger-list">
                    {card.evolution.challengers.map((ch, idx) => (
                      <li key={idx}>
                        {ch.huggingface_url ? (
                          <a href={ch.huggingface_url} target="_blank" rel="noreferrer">
                            {ch.name} ↗
                          </a>
                        ) : (
                          <span>{ch.name}</span>
                        )}
                        {ch.license ? ` (${ch.license})` : ""}
                        {ch.note && ch.note !== ch.name ? ` — ${ch.note}` : ""}
                      </li>
                    ))}
                  </ul>
                )}
              </details>

              <footer className="alex-card-footer">
                <a href={card.links.huggingface_weights} target="_blank" rel="noreferrer">
                  Weights on HF ↗
                </a>
                <a href={card.links.self_host_recipes} target="_blank" rel="noreferrer">
                  Self-host recipe ↗
                </a>
                <a href={card.links.catalog_json} target="_blank" rel="noreferrer">
                  Raw JSON ↗
                </a>
              </footer>
            </article>
          );
        })}
      </div>
    </section>
  );
}

export default AlexModelCards;
