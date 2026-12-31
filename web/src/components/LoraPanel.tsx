import React, { useState } from "react";
import { Layers } from "lucide-react";
import type { ClusterConfig, LoraResult } from "../types";
import { useModels, usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt } from "./ui";

export const LoraPanel: React.FC<{ cluster: ClusterConfig }> = ({ cluster }) => {
  const models = useModels();
  const [modelId, setModelId] = useState("llama3-70b");
  const [rank, setRank] = useState(16);
  const [dtype, setDtype] = useState<"bf16" | "fp32" | "nf4">("nf4");
  const [world, setWorld] = useState(1);
  const [shard, setShard] = useState(false);
  const model = models.find((m) => m.id === modelId);

  const { data, error, loading } = usePost<LoraResult>("/api/lora/estimate", {
    ...cluster,
    rank,
    base_dtype: dtype,
    world_size: world,
    shard_frozen: shard,
    ...(model && {
      model_params_billions: model.params_b,
      num_layers: model.layers,
      hidden_dim: model.hidden,
      num_heads: model.heads,
      num_kv_heads: model.kv_heads,
    }),
  }, 120);

  return (
    <>
      <Card
        title={<><Layers size={16} color="var(--amber)" /> LoRA / QLoRA Memory Planner</>}
        subtitle="Freezes the base model, trains low-rank adapters, and compares the footprint with a full AdamW fine-tune."
        action={data && <span className={`badge ${data.fits_in_vram ? "badge-ok" : "badge-danger"}`}>
          {data.fits_in_vram ? "Fits VRAM" : "Exceeds VRAM"}
        </span>}
      >
        <div className="form-grid">
          <Field label="Model">
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </Field>
          <Field label="LoRA Rank">
            <select value={rank} onChange={(e) => setRank(Number(e.target.value))}>
              {[8, 16, 32, 64, 128].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </Field>
          <Field label="Base Weights">
            <select value={dtype} onChange={(e) => setDtype(e.target.value as typeof dtype)}>
              <option value="nf4">NF4 QLoRA</option>
              <option value="bf16">BF16 LoRA</option>
              <option value="fp32">FP32 LoRA</option>
            </select>
          </Field>
          <Field label="World Size">
            <select value={world} onChange={(e) => setWorld(Number(e.target.value))}>
              {[1, 2, 4, 8, 16, 32].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </Field>
          <Field label="Frozen Weights">
            <select value={shard ? "shard" : "replica"} onChange={(e) => setShard(e.target.value === "shard")}>
              <option value="replica">Replicated on every rank</option>
              <option value="shard">Sharded across ranks</option>
            </select>
          </Field>
        </div>
        <ErrorNote message={error} />
        {loading && !data && <p className="card-subtitle">Estimating adapter memory…</p>}
      </Card>

      {data && (
        <div className="kpi-grid">
          <Kpi label="Trainable Adapters" value={`${fmt(data.adapter_params_millions, 1)}M`} sub={`${fmt(data.trainable_fraction * 100, 2)}% of base params`} color="var(--cyan)" />
          <Kpi
            label="Training Footprint"
            value={`${fmt(data.total_gb, 1)} GB`}
            sub={`${fmt(data.frozen_gb, 1)} GB frozen · ${fmt(data.adapter_optimizer_gb, 1)} GB adapter state`}
            color={data.fits_in_vram ? "var(--emerald)" : "var(--rose)"}
          />
          <Kpi
            label="Full Fine-tune"
            value={`${fmt(data.full_finetune_gb, 1)} GB`}
            sub={data.full_finetune_fits ? "would fit" : "does not fit this GPU"}
            color={data.full_finetune_fits ? "var(--emerald)" : "var(--rose)"}
          />
          <Kpi label="Adapter Checkpoint" value={`${fmt(data.checkpoint_gb, 2)} GB`} sub={`${fmt(data.memory_savings * 100, 0)}% below full fine-tune`} />
        </div>
      )}
    </>
  );
};
