import React, { useState } from "react";
import { Sparkles } from "lucide-react";
import type { ClusterConfig, ModelPreset, PlanCandidate, PlanResult } from "../types";
import { useModels, usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt, fmtCompact, fmtHours, fmtUsd } from "./ui";

interface Props {
  cluster: ClusterConfig;
  onApply: (c: PlanCandidate, model: ModelPreset) => void;
}

const layout = (c: PlanCandidate) => `DP${c.dp_size} · TP${c.tp_size} · PP${c.pp_size}`;

export const PlannerPanel: React.FC<Props> = ({ cluster, onApply }) => {
  const models = useModels();
  const [modelId, setModelId] = useState("llama3-70b");
  const [gpus, setGpus] = useState(64);
  const [batch, setBatch] = useState(512);
  const [seq, setSeq] = useState(4096);
  const [tokens, setTokens] = useState(2000);
  const model = models.find((m) => m.id === modelId);

  const { data, error, loading } = usePost<PlanResult>("/api/plan", {
    ...cluster,
    num_gpus: gpus,
    global_batch_size: batch,
    seq_len: seq,
    train_tokens_billions: tokens,
    ...(model && {
      model_params_billions: model.params_b,
      num_layers: model.layers,
      hidden_dim: model.hidden,
      num_heads: model.heads,
    }),
  });

  const best = data?.best;
  const top = best?.tokens_per_second ?? 1;

  return (
    <>
      <Card
        title={<><Sparkles size={16} color="var(--violet)" /> Auto-Parallelism Planner</>}
        subtitle="Searches DP × TP × PP layouts, sharding strategies, and checkpointing for the fastest configuration that fits in memory."
        action={data && <span className="badge badge-cyan mono">{loading ? "Searching…" : `${fmt(data.evaluated)} configs in ${fmt(data.search_ms)} ms`}</span>}
      >
        <div className="form-grid">
          <Field label="Model">
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </Field>
          <Field label="GPU Budget">
            <select value={gpus} onChange={(e) => setGpus(Number(e.target.value))}>
              {[8, 16, 32, 64, 128, 256].map((n) => <option key={n} value={n}>{n} GPUs</option>)}
            </select>
          </Field>
          <Field label="Global Batch">
            <select value={batch} onChange={(e) => setBatch(Number(e.target.value))}>
              {[128, 256, 512, 1024, 2048].map((n) => <option key={n} value={n}>{n} sequences</option>)}
            </select>
          </Field>
          <Field label="Sequence Length">
            <select value={seq} onChange={(e) => setSeq(Number(e.target.value))}>
              {[1024, 2048, 4096, 8192, 16384].map((n) => <option key={n} value={n}>{fmt(n)}</option>)}
            </select>
          </Field>
          <Field label="Training Tokens">
            <select value={tokens} onChange={(e) => setTokens(Number(e.target.value))}>
              {[100, 500, 1000, 2000, 15000].map((n) => <option key={n} value={n}>{n >= 1000 ? `${n / 1000}T` : `${n}B`}</option>)}
            </select>
          </Field>
        </div>
      </Card>

      <ErrorNote message={error} />

      {data && !best && (
        <Card title="No feasible layout">
          <p className="card-subtitle">
            The smallest configuration needs {data.min_memory_gb === null ? "more" : `${fmt(data.min_memory_gb, 1)} GB`} per GPU,
            above the {fmt(data.memory_budget_gb, 1)} GB budget. Add GPUs, shorten the sequence, or pick a larger GPU.
          </p>
        </Card>
      )}

      {data && best && data.projection && (
        <>
          <div className="hero-card">
            <div>
              <div className="kpi-label">Recommended layout on {data.num_gpus} × {data.gpu_name}</div>
              <div className="hero-title mono">{layout(best)}</div>
              <div className="card-subtitle">
                {best.strategy_label} · micro-batch {best.micro_batch_size} × {best.num_micro_batches} accumulation ·{" "}
                {best.activation_checkpointing ? "activation checkpointing on" : "no recomputation"}
              </div>
            </div>
            <button className="btn btn-primary" onClick={() => onApply(best, model!)}>
              Inspect in Simulator
            </button>
          </div>

          <div className="kpi-grid">
            <Kpi label="Throughput" value={`${fmtCompact(best.tokens_per_second)} tok/s`} sub={`${fmt(best.mfu_percent, 1)}% MFU`} color="var(--cyan)" />
            <Kpi label="Memory / GPU" value={`${fmt(best.memory_gb, 1)} GB`} sub={`budget ${fmt(data.memory_budget_gb, 1)} GB`} color="var(--emerald)" />
            <Kpi label="Training Time" value={fmtHours(data.projection.train_hours)} sub={`${fmtCompact(data.projection.gpu_hours)} GPU-hours`} />
            <Kpi label="Estimated Cost" value={fmtUsd(data.projection.cost_usd)} sub={`at $${fmt(data.usd_per_gpu_hour, 2)} / GPU-hour`} color="var(--amber)" />
          </div>

          <Card title="Ranked Configurations" subtitle={`${fmt(data.feasible)} of ${fmt(data.evaluated)} evaluated configurations fit in memory`}>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Layout</th><th>Sharding</th><th>Micro-batch</th><th>Ckpt</th>
                    <th>Memory</th><th>MFU</th><th style={{ width: "28%" }}>Throughput</th><th>$/1B tok</th>
                  </tr>
                </thead>
                <tbody>
                  {data.candidates.map((c, i) => (
                    <tr key={i} onClick={() => onApply(c, model!)} className="clickable" title="Inspect in simulator">
                      <td className="mono">{layout(c)}</td>
                      <td>{c.strategy_label}</td>
                      <td className="mono">{c.micro_batch_size}×{c.num_micro_batches}</td>
                      <td>{c.activation_checkpointing ? "on" : "off"}</td>
                      <td className="mono">{fmt(c.memory_gb, 1)} GB</td>
                      <td className="mono">{fmt(c.mfu_percent, 1)}%</td>
                      <td>
                        <div className="bar-cell">
                          <div className="bar-track"><div className="bar-fill" style={{ width: `${(c.tokens_per_second / top) * 100}%` }} /></div>
                          <span className="mono">{fmtCompact(c.tokens_per_second)}</span>
                        </div>
                      </td>
                      <td className="mono">{fmtUsd(c.usd_per_billion_tokens)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </>
  );
};
