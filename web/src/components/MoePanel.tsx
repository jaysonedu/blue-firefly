import React, { useState } from "react";
import { Network } from "lucide-react";
import type { ClusterConfig, MoeResult } from "../types";
import { usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt, fmtCompact } from "./ui";

export const MoePanel: React.FC<{ cluster: ClusterConfig }> = ({ cluster }) => {
  const [experts, setExperts] = useState(8);
  const [topK, setTopK] = useState(2);
  const [ep, setEp] = useState(8);
  const [seq, setSeq] = useState(4096);
  const [capacity, setCapacity] = useState(1.25);

  const { data, error, loading } = usePost<MoeResult>("/api/moe/estimate", {
    ...cluster,
    num_experts: experts,
    top_k: topK,
    expert_parallel: ep,
    seq_len: seq,
    capacity_factor: capacity,
  }, 120);

  return (
    <>
      <Card
        title={<><Network size={16} color="var(--cyan)" /> Expert-Parallel MoE Planner</>}
        subtitle="Shards SwiGLU experts across ranks and prices the dispatch/combine AllToAll traffic against expert GEMM time."
        action={data && <span className={`badge ${data.bottleneck === "alltoall" ? "badge-warn" : "badge-ok"}`}>
          {data.bottleneck === "alltoall" ? "AllToAll bound" : "Expert GEMM bound"}
        </span>}
      >
        <div className="form-grid">
          <Field label="Experts">
            <select value={experts} onChange={(e) => setExperts(Number(e.target.value))}>
              {[8, 16, 32, 64].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </Field>
          <Field label="Top-k">
            <select value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
              {[1, 2, 4].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </Field>
          <Field label="Expert Parallel">
            <select value={ep} onChange={(e) => setEp(Number(e.target.value))}>
              {[1, 2, 4, 8, 16, 32].filter((n) => experts % n === 0).map((n) => <option key={n} value={n}>EP {n}</option>)}
            </select>
          </Field>
          <Field label="Sequence Length">
            <select value={seq} onChange={(e) => setSeq(Number(e.target.value))}>
              {[1024, 2048, 4096, 8192].map((n) => <option key={n} value={n}>{fmt(n)}</option>)}
            </select>
          </Field>
          <Field label="Capacity Factor" value={capacity.toFixed(2)}>
            <input type="range" min={1} max={2} step={0.05} value={capacity} onChange={(e) => setCapacity(Number(e.target.value))} />
          </Field>
        </div>
        <ErrorNote message={error} />
        {loading && !data && <p className="card-subtitle">Estimating expert placement…</p>}
      </Card>

      {data && (
        <>
          <div className="kpi-grid">
            <Kpi label="Expert Weights / GPU" value={`${fmt(data.expert_weights_gb, 1)} GB`} sub={`${data.experts_per_rank} experts · ${data.fits_in_vram ? "fits VRAM" : "exceeds VRAM"}`} color={data.fits_in_vram ? "var(--emerald)" : "var(--rose)"} />
            <Kpi label="Active Expert Params" value={`${fmt(data.active_params_billions, 1)}B`} sub={`${fmt(data.expert_params_billions, 1)}B stored`} color="var(--cyan)" />
            <Kpi label="AllToAll Latency" value={`${fmt(data.alltoall_time_us, 1)} µs`} sub={`${fmtCompact(data.dispatch_bytes)} dispatch bytes / rank`} />
            <Kpi label="Step Comm vs Compute" value={`${fmt(data.step_comm_us / 1000, 1)} / ${fmt(data.step_compute_us / 1000, 1)} ms`} sub={`${fmt(data.tokens_per_expert, 0)} tokens / expert`} />
          </div>
        </>
      )}
    </>
  );
};
