import React, { useState } from "react";
import { Layers } from "lucide-react";
import type { ClusterConfig, ContextParallelResult } from "../types";
import { usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt, fmtCompact } from "./ui";

export const ContextParallelPanel: React.FC<{ cluster: ClusterConfig }> = ({ cluster }) => {
  const [cp, setCp] = useState(8);
  const [algo, setAlgo] = useState<"ring" | "ulysses">("ring");
  const [seq, setSeq] = useState(32768);
  const [batch, setBatch] = useState(1);

  const { data, error, loading } = usePost<ContextParallelResult>("/api/context-parallel/estimate", {
    ...cluster,
    context_parallel: cp,
    algorithm: algo,
    seq_len: seq,
    micro_batch_size: batch,
  }, 120);

  return (
    <>
      <Card
        title={<><Layers size={16} color="var(--cyan)" /> Context-Parallel Planner</>}
        subtitle="Shards the sequence across ranks with ring attention or Ulysses AllToAll, then prices KV traffic against attention FLOPs."
        action={data && <span className={`badge ${data.bottleneck === "communication" ? "badge-warn" : "badge-ok"}`}>
          {data.bottleneck === "communication" ? "Communication bound" : "Attention bound"}
        </span>}
      >
        <div className="form-grid">
          <Field label="Context Parallel">
            <select value={cp} onChange={(e) => setCp(Number(e.target.value))}>
              {[1, 2, 4, 8, 16, 32].map((n) => <option key={n} value={n}>CP {n}</option>)}
            </select>
          </Field>
          <Field label="Algorithm">
            <select value={algo} onChange={(e) => setAlgo(e.target.value as typeof algo)}>
              <option value="ring">Ring attention</option>
              <option value="ulysses">Ulysses AllToAll</option>
            </select>
          </Field>
          <Field label="Sequence Length">
            <select value={seq} onChange={(e) => setSeq(Number(e.target.value))}>
              {[8192, 16384, 32768, 65536, 131072].map((n) => <option key={n} value={n}>{fmt(n)}</option>)}
            </select>
          </Field>
          <Field label="Micro-batch" value={batch}>
            <input type="range" min={1} max={8} value={batch} onChange={(e) => setBatch(Number(e.target.value))} />
          </Field>
        </div>
        <ErrorNote message={error} />
        {loading && !data && <p className="card-subtitle">Estimating context-parallel layout…</p>}
      </Card>

      {data && (
        <div className="kpi-grid">
          <Kpi label="Local Sequence" value={fmt(data.local_seq)} sub={`${fmt(data.seq_len)} tokens / CP ${data.context_parallel}`} color="var(--cyan)" />
          <Kpi
            label="Activation Memory"
            value={`${fmt(data.activation_gb, 1)} GB`}
            sub={`${fmt(data.activation_savings * 100, 0)}% below CP 1 · ${data.fits_in_vram ? "fits VRAM" : "exceeds VRAM"}`}
            color={data.fits_in_vram ? "var(--emerald)" : "var(--rose)"}
          />
          <Kpi
            label="Step Communication"
            value={`${fmt(data.step_comm_us / 1000, 2)} ms`}
            sub={data.algorithm === "ring" ? `${data.ring_hops} KV hops · ${fmtCompact(data.comm_bytes)} / hop` : `${fmtCompact(data.comm_bytes)} AllToAll payload`}
          />
          <Kpi
            label="Attention vs Comm"
            value={`${fmt(data.step_compute_us / 1000, 1)} / ${fmt(data.step_comm_us / 1000, 1)} ms`}
            sub={`${fmt(data.attn_tflops, 2)} TFLOP attention · ${fmt(data.overlap_efficiency * 100, 0)}% overlap`}
          />
        </div>
      )}
    </>
  );
};
