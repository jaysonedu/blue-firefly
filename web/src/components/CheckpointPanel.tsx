import React, { useState } from "react";
import { HardDrive } from "lucide-react";
import type { CheckpointResult } from "../types";
import { usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt } from "./ui";

export const CheckpointPanel: React.FC = () => {
  const [params, setParams] = useState(70.6);
  const [world, setWorld] = useState(64);
  const [storage, setStorage] = useState(25);
  const [every, setEvery] = useState(100);
  const [sharded, setSharded] = useState(true);
  const [asyncWrite, setAsyncWrite] = useState(true);

  const { data, error } = usePost<CheckpointResult>("/api/checkpoint/estimate", {
    model_params_billions: params,
    world_size: world,
    storage_gbps: storage,
    checkpoint_every_steps: every,
    sharded,
    async_write: asyncWrite,
  }, 120);

  return (
    <>
      <Card
        title={<><HardDrive size={16} color="var(--amber)" /> Checkpoint I/O Planner</>}
        subtitle="Sizes AdamW checkpoints and estimates save time against storage bandwidth, sharding, and async writes."
      >
        <div className="form-grid">
          <Field label="Parameters (B)" value={params}>
            <input type="range" min={7} max={405} step={1} value={params} onChange={(e) => setParams(Number(e.target.value))} />
          </Field>
          <Field label="World Size">
            <select value={world} onChange={(e) => setWorld(Number(e.target.value))}>
              {[8, 16, 32, 64, 128, 256].map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </Field>
          <Field label="Storage GB/s" value={storage}>
            <input type="range" min={2} max={200} value={storage} onChange={(e) => setStorage(Number(e.target.value))} />
          </Field>
          <Field label="Checkpoint Every" value={`${every} steps`}>
            <input type="range" min={10} max={1000} step={10} value={every} onChange={(e) => setEvery(Number(e.target.value))} />
          </Field>
          <Field label="Layout">
            <select value={sharded ? "sharded" : "replicated"} onChange={(e) => setSharded(e.target.value === "sharded")}>
              <option value="sharded">Sharded</option>
              <option value="replicated">Replicated</option>
            </select>
          </Field>
          <Field label="Write Mode">
            <select value={asyncWrite ? "async" : "sync"} onChange={(e) => setAsyncWrite(e.target.value === "async")}>
              <option value="async">Async</option>
              <option value="sync">Blocking</option>
            </select>
          </Field>
        </div>
        <ErrorNote message={error} />
      </Card>
      {data && (
        <div className="kpi-grid">
          <Kpi label="Checkpoint Size" value={`${fmt(data.checkpoint_gb, 1)} GB`} sub={`${fmt(data.bytes_per_rank_gb, 1)} GB / rank`} color="var(--cyan)" />
          <Kpi label="Save Time" value={`${fmt(data.save_s, 2)} s`} sub={`${fmt(data.storage_gbps)} GB/s storage`} />
          <Kpi label="Exposed Stall" value={`${fmt(data.exposed_save_s, 2)} s`} sub={data.async_hidden ? "hidden behind the next interval" : "blocks the training step"} color={data.async_hidden ? "var(--emerald)" : "var(--amber)"} />
          <Kpi label="Step Overhead" value={`${fmt(data.overhead_fraction * 100, 2)}%`} sub={`optimizer ${fmt(data.optimizer_gb, 1)} GB`} />
        </div>
      )}
    </>
  );
};
