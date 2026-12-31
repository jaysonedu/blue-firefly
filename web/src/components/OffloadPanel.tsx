import React, { useState } from "react";
import { Layers } from "lucide-react";
import type { ClusterConfig, OffloadResult } from "../types";
import { useModels, usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt } from "./ui";

export const OffloadPanel: React.FC<{ cluster: ClusterConfig }> = ({ cluster }) => {
  const models = useModels();
  const [modelId, setModelId] = useState("llama3-70b");
  const [target, setTarget] = useState<"none" | "cpu" | "nvme">("cpu");
  const [world, setWorld] = useState(8);
  const model = models.find((m) => m.id === modelId);

  const { data, error, loading } = usePost<OffloadResult>("/api/offload/estimate", {
    ...cluster,
    target,
    world_size: world,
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
        title={<><Layers size={16} color="var(--amber)" /> CPU / NVMe Offload Planner</>}
        subtitle="Moves optimizer state to host DRAM or NVMe and prices the PCIe or storage transfer against the compute step."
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
          <Field label="Offload Target">
            <select value={target} onChange={(e) => setTarget(e.target.value as typeof target)}>
              <option value="none">GPU only</option>
              <option value="cpu">CPU optimizer</option>
              <option value="nvme">NVMe parameters</option>
            </select>
          </Field>
          <Field label="World Size" value={world}>
            <input type="range" min={1} max={64} value={world} onChange={(e) => setWorld(Number(e.target.value))} />
          </Field>
        </div>
        <ErrorNote message={error} />
        {loading && !data && <p className="card-subtitle">Estimating offload footprint…</p>}
      </Card>

      {data && (
        <div className="kpi-grid">
          <Kpi
            label="GPU Memory"
            value={`${fmt(data.gpu_memory_gb, 1)} GB`}
            sub={`${fmt(data.gpu_savings * 100, 0)}% below GPU-only · ${fmt(data.vram_gb, 0)} GB device`}
            color={data.fits_in_vram ? "var(--emerald)" : "var(--rose)"}
          />
          <Kpi label="Host / NVMe" value={`${fmt(data.host_memory_gb, 1)} / ${fmt(data.nvme_memory_gb, 1)} GB`} sub={data.target} />
          <Kpi
            label="Offload Transfer"
            value={`${fmt(data.transfer_ms, 1)} ms`}
            sub={`${fmt(data.transfer_bandwidth_gbps, 1)} GB/s · ${data.bottleneck}`}
          />
          <Kpi label="Step Time" value={`${fmt(data.step_ms, 1)} ms`} sub={`${fmt(data.compute_step_ms, 1)} ms compute`} color="var(--cyan)" />
        </div>
      )}
    </>
  );
};
