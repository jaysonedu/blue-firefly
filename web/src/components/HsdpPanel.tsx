import React, { useState } from "react";
import { Layers } from "lucide-react";
import type { ClusterConfig, HsdpResult } from "../types";
import { useModels, usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt } from "./ui";

export const HsdpPanel: React.FC<{ cluster: ClusterConfig }> = ({ cluster }) => {
  const models = useModels();
  const [modelId, setModelId] = useState("llama3-70b");
  const [world, setWorld] = useState(64);
  const [shard, setShard] = useState(8);
  const model = models.find((m) => m.id === modelId);

  const { data, error, loading } = usePost<HsdpResult>("/api/hsdp/estimate", {
    ...cluster,
    world_size: world,
    shard_group_size: shard,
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
        title={<><Layers size={16} color="var(--cyan)" /> Hybrid Sharded Data Parallel</>}
        subtitle="Shards parameters inside a replica group, then AllReduces the sharded gradients across replica groups."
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
          <Field label="World Size" value={world}>
            <input type="range" min={8} max={128} step={8} value={world} onChange={(e) => setWorld(Number(e.target.value))} />
          </Field>
          <Field label="Shard Group">
            <select value={shard} onChange={(e) => setShard(Number(e.target.value))}>
              {[1, 2, 4, 8, 16].map((n) => <option key={n} value={n}>{n} GPUs</option>)}
            </select>
          </Field>
        </div>
        <ErrorNote message={error} />
        {loading && !data && <p className="card-subtitle">Estimating HSDP layout…</p>}
      </Card>

      {data && (
        <div className="kpi-grid">
          <Kpi
            label="GPU Memory"
            value={`${fmt(data.gpu_memory_gb, 1)} GB`}
            sub={`FSDP ${fmt(data.fsdp_gpu_memory_gb, 1)} GB · DDP ${fmt(data.ddp_gpu_memory_gb, 1)} GB`}
            color={data.fits_in_vram ? "var(--emerald)" : "var(--rose)"}
          />
          <Kpi label="Replica Groups" value={fmt(data.replica_groups)} sub={`shard group ${data.shard_group_size}`} color="var(--cyan)" />
          <Kpi
            label="Communication"
            value={`${fmt(data.comm_ms, 1)} ms`}
            sub={`${fmt(data.fsdp_comm_ms, 1)} ms shard · ${fmt(data.replica_comm_ms, 1)} ms replica`}
          />
          <Kpi label="Step Time" value={`${fmt(data.step_ms, 1)} ms`} sub={`${data.bottleneck} · ${fmt(data.compute_ms, 1)} ms compute`} />
        </div>
      )}
    </>
  );
};
