import React, { useState } from "react";
import { Layers } from "lucide-react";
import type { ClusterConfig, SequenceParallelResult } from "../types";
import { usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt, fmtCompact } from "./ui";

export const SequenceParallelPanel: React.FC<{ cluster: ClusterConfig }> = ({ cluster }) => {
  const [tp, setTp] = useState(8);
  const [enabled, setEnabled] = useState(true);
  const [seq, setSeq] = useState(8192);
  const [batch, setBatch] = useState(1);

  const { data, error, loading } = usePost<SequenceParallelResult>("/api/sequence-parallel/estimate", {
    ...cluster,
    tensor_parallel: tp,
    sequence_parallel: enabled,
    seq_len: seq,
    micro_batch_size: batch,
  }, 120);

  return (
    <>
      <Card
        title={<><Layers size={16} color="var(--cyan)" /> Sequence-Parallel Planner</>}
        subtitle="Shards LayerNorm, dropout, and residual activations along the sequence, replacing tensor-parallel AllReduce with AllGather and ReduceScatter."
        action={data && <span className={`badge ${data.bottleneck === "communication" ? "badge-warn" : "badge-ok"}`}>
          {data.bottleneck === "communication" ? "Communication bound" : "Compute bound"}
        </span>}
      >
        <div className="form-grid">
          <Field label="Tensor Parallel">
            <select value={tp} onChange={(e) => setTp(Number(e.target.value))}>
              {[2, 4, 8, 16].map((n) => <option key={n} value={n}>TP {n}</option>)}
            </select>
          </Field>
          <Field label="Sequence Parallel">
            <select value={enabled ? "on" : "off"} onChange={(e) => setEnabled(e.target.value === "on")}>
              <option value="on">Enabled</option>
              <option value="off">Tensor parallel only</option>
            </select>
          </Field>
          <Field label="Sequence Length">
            <select value={seq} onChange={(e) => setSeq(Number(e.target.value))}>
              {[2048, 4096, 8192, 16384, 32768].map((n) => <option key={n} value={n}>{fmt(n)}</option>)}
            </select>
          </Field>
          <Field label="Micro-batch" value={batch}>
            <input type="range" min={1} max={8} value={batch} onChange={(e) => setBatch(Number(e.target.value))} />
          </Field>
        </div>
        <ErrorNote message={error} />
        {loading && !data && <p className="card-subtitle">Estimating sequence-parallel layout…</p>}
      </Card>

      {data && (
        <div className="kpi-grid">
          <Kpi label="Local Sequence" value={fmt(data.local_seq)} sub={`${fmt(data.seq_len)} tokens · TP ${data.tensor_parallel}`} color="var(--cyan)" />
          <Kpi
            label="Activation Memory"
            value={`${fmt(data.activation_gb, 1)} GB`}
            sub={`${fmt(data.activation_savings * 100, 0)}% below TP-only · ${data.fits_in_vram ? "fits VRAM" : "exceeds VRAM"}`}
            color={data.fits_in_vram ? "var(--emerald)" : "var(--rose)"}
          />
          <Kpi
            label="Step Communication"
            value={`${fmt(data.step_comm_us / 1000, 2)} ms`}
            sub={`${data.collectives_per_layer} collectives / layer · ${fmtCompact(data.comm_bytes)}`}
          />
          <Kpi
            label="Compute vs Comm"
            value={`${fmt(data.step_compute_us / 1000, 1)} / ${fmt(data.step_comm_us / 1000, 1)} ms`}
            sub={`${fmt(data.overlap_efficiency * 100, 0)}% overlap · ${data.link_bandwidth_gbps.toFixed(0)} GB/s`}
          />
        </div>
      )}
    </>
  );
};
