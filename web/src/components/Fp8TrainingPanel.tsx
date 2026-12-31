import React, { useState } from "react";
import { Zap } from "lucide-react";
import type { ClusterConfig, Fp8TrainingResult } from "../types";
import { useModels, usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt } from "./ui";

export const Fp8TrainingPanel: React.FC<{ cluster: ClusterConfig }> = ({ cluster }) => {
  const models = useModels();
  const [modelId, setModelId] = useState("llama3-70b");
  const [world, setWorld] = useState(8);
  const [master, setMaster] = useState(true);
  const model = models.find((m) => m.id === modelId);

  const { data, error, loading } = usePost<Fp8TrainingResult>("/api/fp8-training/estimate", {
    ...cluster,
    world_size: world,
    keep_bf16_master: master,
    ...(model && {
      model_params_billions: model.params_b,
      num_layers: model.layers,
      hidden_dim: model.hidden,
      num_heads: model.heads,
    }),
  }, 120);

  return (
    <>
      <Card
        title={<><Zap size={16} color="var(--amber)" /> FP8 Training Planner</>}
        subtitle="Compares BF16 AdamW training with Transformer Engine style FP8 weights, including optional BF16 master copies."
        action={data && <span className={`badge ${data.fp8_native ? "badge-ok" : "badge-warn"}`}>
          {data.fp8_native ? "Native FP8 tensor cores" : "No native FP8 speedup"}
        </span>}
      >
        <div className="form-grid">
          <Field label="Model">
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </Field>
          <Field label="World Size" value={world}>
            <input type="range" min={1} max={64} value={world} onChange={(e) => setWorld(Number(e.target.value))} />
          </Field>
          <Field label="BF16 Master Weights">
            <select value={master ? "keep" : "drop"} onChange={(e) => setMaster(e.target.value === "keep")}>
              <option value="keep">Keep master copy</option>
              <option value="drop">Omit master copy</option>
            </select>
          </Field>
        </div>
        <ErrorNote message={error} />
        {loading && !data && <p className="card-subtitle">Estimating FP8 training…</p>}
      </Card>

      {data && (
        <div className="kpi-grid">
          <Kpi
            label="FP8 Memory"
            value={`${fmt(data.fp8_memory_gb, 1)} GB`}
            sub={`BF16 ${fmt(data.bf16_memory_gb, 1)} GB · ${fmt(data.memory_savings * 100, 0)}% saved`}
            color={data.fits_in_vram ? "var(--emerald)" : "var(--rose)"}
          />
          <Kpi label="Throughput Speedup" value={`${fmt(data.throughput_speedup, 2)}×`} sub={`${fmt(data.fp8_tokens_per_s, 0)} tok/s`} color="var(--cyan)" />
          <Kpi label="Step Time" value={`${fmt(data.fp8_step_ms, 1)} ms`} sub={`BF16 ${fmt(data.bf16_step_ms, 1)} ms`} />
          <Kpi label="Weight Savings" value={`${fmt(data.weight_bytes_saved_gb, 1)} GB`} sub={data.keep_bf16_master ? "master weights kept" : "no master copy"} />
        </div>
      )}
    </>
  );
};
