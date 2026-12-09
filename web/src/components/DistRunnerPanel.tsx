import React from "react";
import { Cpu, Play } from "lucide-react";
import type { DistRunResult } from "../types";
import { TimelineTrace } from "./TimelineTrace";

interface Props {
  data: DistRunResult | null;
  running: boolean;
  onRun: () => void;
  worldSize: number;
  setWorldSize: (v: number) => void;
  steps: number;
  setSteps: (v: number) => void;
  dModel: number;
  setDModel: (v: number) => void;
}

export const DistRunnerPanel: React.FC<Props> = ({
  data,
  running,
  onRun,
  worldSize,
  setWorldSize,
  steps,
  setSteps,
  dModel,
  setDModel,
}) => {
  const renderLossChart = () => {
    if (!data || data.steps.length === 0) return null;
    const W = 520;
    const H = 200;
    const pad = { l: 48, r: 16, t: 18, b: 30 };
    const losses = data.steps.map((s) => s.loss);
    const minL = Math.min(...losses) * 0.95;
    const maxL = Math.max(...losses) * 1.05;
    const span = Math.max(0.01, maxL - minL);

    const xOf = (i: number) =>
      pad.l + (i / Math.max(1, data.steps.length - 1)) * (W - pad.l - pad.r);
    const yOf = (l: number) =>
      H - pad.b - ((l - minL) / span) * (H - pad.t - pad.b);

    const path = data.steps
      .map((s, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yOf(s.loss).toFixed(1)}`)
      .join(" ");

    return (
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">PyTorch DDP Convergence Curve</h3>
            <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
              Backend: <strong className="mono">{data.backend.toUpperCase()}</strong> ·{" "}
              {data.param_count.toLocaleString()} params ·{" "}
              {(data.grad_tensor_bytes / (1024 * 1024)).toFixed(2)} MiB gradient sync/step
            </div>
          </div>
          <span className="badge badge-ok">Real OS Multi-Process DDP</span>
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
          {[0, 0.5, 1].map((f) => {
            const val = minL + f * span;
            const y = yOf(val);
            return (
              <g key={f}>
                <line x1={pad.l} y1={y} x2={W - pad.r} y2={y} stroke="#1e293b" strokeDasharray="3 3" />
                <text x={pad.l - 6} y={y + 3} fill="#64748b" fontSize={10} textAnchor="end">
                  {val.toFixed(2)}
                </text>
              </g>
            );
          })}
          <path d={path} fill="none" stroke="#10b981" strokeWidth={2.5} />
          {data.steps.map((s, i) => (
            <g key={s.step}>
              <circle cx={xOf(i)} cy={yOf(s.loss)} r={4} fill="#10b981">
                <title>{`Step ${s.step}: loss=${s.loss.toFixed(4)}, step=${s.step_ms.toFixed(1)}ms, comm=${s.comm_ms.toFixed(1)}ms`}</title>
              </circle>
              <text x={xOf(i)} y={H - 10} fill="#64748b" fontSize={10} textAnchor="middle">
                s{s.step}
              </text>
            </g>
          ))}
        </svg>
      </div>
    );
  };

  const renderStepBreakdown = () => {
    if (!data || data.steps.length === 0) return null;
    const avgFwd = data.steps.reduce((a, s) => a + s.fwd_ms, 0) / data.steps.length;
    const avgBwd = data.steps.reduce((a, s) => a + s.bwd_ms, 0) / data.steps.length;
    const avgComm = data.steps.reduce((a, s) => a + s.comm_ms, 0) / data.steps.length;
    const avgOpt = data.steps.reduce((a, s) => a + s.opt_ms, 0) / data.steps.length;
    const avgTokSec = data.steps.reduce((a, s) => a + s.tokens_per_sec, 0) / data.steps.length;

    return (
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Mean Step Latency Breakdown</h3>
          <span className="badge badge-cyan mono">{avgTokSec.toFixed(0)} tok/s</span>
        </div>
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Forward</div>
            <div className="kpi-value" style={{ color: "#38bdf8" }}>{avgFwd.toFixed(2)} ms</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Backward</div>
            <div className="kpi-value" style={{ color: "#a78bfa" }}>{avgBwd.toFixed(2)} ms</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">DDP AllReduce Hook</div>
            <div className="kpi-value" style={{ color: "#f59e0b" }}>{avgComm.toFixed(2)} ms</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">AdamW Step</div>
            <div className="kpi-value" style={{ color: "#34d399" }}>{avgOpt.toFixed(2)} ms</div>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div className="card">
        <div className="card-header">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Cpu size={16} color="var(--amber)" />
            <div>
              <h3 className="card-title">Live Multi-Process PyTorch DDP Micro-Transformer Benchmark</h3>
              <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
                Spawns real worker processes via <code>torch.multiprocessing.spawn</code> (Gloo on CPU / NCCL on CUDA GPUs) with instrumented <code>GradBucket</code> AllReduce comm hooks.
              </div>
            </div>
          </div>

          <button className="btn btn-amber" onClick={onRun} disabled={running}>
            <Play size={13} />
            {running ? "Training Ranks..." : "Launch Multi-Process DDP Run"}
          </button>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: 12 }}>
          <div className="field-group">
            <label className="field-label">
              <span>Worker Ranks</span>
              <span className="mono">{worldSize}</span>
            </label>
            <input
              type="range"
              min={2}
              max={4}
              value={worldSize}
              onChange={(e) => setWorldSize(Number(e.target.value))}
            />
          </div>
          <div className="field-group">
            <label className="field-label">
              <span>Training Steps</span>
              <span className="mono">{steps}</span>
            </label>
            <input
              type="range"
              min={3}
              max={16}
              value={steps}
              onChange={(e) => setSteps(Number(e.target.value))}
            />
          </div>
          <div className="field-group">
            <label className="field-label">
              <span>Transformer d_model</span>
              <span className="mono">{dModel}</span>
            </label>
            <select value={dModel} onChange={(e) => setDModel(Number(e.target.value))}>
              <option value={64}>64 (Fast Smoke)</option>
              <option value={128}>128 (Balanced)</option>
              <option value={256}>256 (Heavy Gradient Sync)</option>
            </select>
          </div>
        </div>
      </div>

      {data && (
        <>
          <div className="grid-2">
            {renderLossChart()}
            {renderStepBreakdown()}
          </div>
          <TimelineTrace
            events={data.trace_events}
            title="Live PyTorch DDP Execution Timeline"
            subtitle={`Captured across ${data.world_size} OS worker processes (${data.backend.toUpperCase()})`}
          />
        </>
      )}
    </div>
  );
};
