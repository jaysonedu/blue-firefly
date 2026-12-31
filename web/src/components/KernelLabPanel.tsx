import React, { useState } from "react";
import { CheckCircle2, FlaskConical, Play, XCircle } from "lucide-react";
import { postJson } from "../api";
import type { KernelResult, KernelSuiteResult } from "../types";
import { Card, ErrorNote, Field, Kpi, fmt } from "./ui";

const Bars: React.FC<{ rows: KernelResult[]; value: (r: KernelResult) => number; unit: string; color: string }> = ({ rows, value, unit, color }) => {
  const max = Math.max(...rows.map(value), 1e-9);
  return (
    <div className="bars">
      {rows.map((r) => (
        <div key={r.id} className="bars-row">
          <span>{r.name}</span>
          <div className="bar-track"><div className="bar-fill" style={{ width: `${(value(r) / max) * 100}%`, background: color }} /></div>
          <span className="mono">{fmt(value(r), 1)} {unit}</span>
        </div>
      ))}
    </div>
  );
};

export const KernelLabPanel: React.FC = () => {
  const [dim, setDim] = useState(1024);
  const [data, setData] = useState<KernelSuiteResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setRunning(true);
    setError(null);
    try {
      setData(await postJson<KernelSuiteResult>("/api/kernels/run", { gemm_dim: dim }));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const gemms = data?.results.filter((r) => r.id.startsWith("gemm")) ?? [];
  const others = data?.results.filter((r) => !r.id.startsWith("gemm")) ?? [];
  const naive = gemms.find((r) => r.id === "gemm_naive");
  const fastest = gemms.reduce<KernelResult | undefined>((a, r) => (!a || r.gflops > a.gflops ? r : a), undefined);
  const peakBw = Math.max(0, ...others.map((r) => r.bandwidth_gbps));
  const passed = data?.results.filter((r) => r.verified).length ?? 0;

  return (
    <>
      <Card
        title={<><FlaskConical size={16} color="var(--cyan)" /> Kernel Lab</>}
        subtitle="Benchmarks GEMM variants and fused Transformer kernels, then checks every output against an FP64 reference."
        action={<button className="btn btn-primary" onClick={run} disabled={running}><Play size={13} />{running ? "Benchmarking…" : "Run Kernel Suite"}</button>}
      >
        <div className="form-grid">
          <Field label="GEMM Dimension">
            <select value={dim} onChange={(e) => setDim(Number(e.target.value))}>
              {[256, 512, 1024, 2048, 4096].map((n) => <option key={n} value={n}>{n} × {n}</option>)}
            </select>
          </Field>
        </div>
        {!data && <p className="card-subtitle" style={{ marginTop: 12 }}>Runs native CUDA kernels when a GPU is available. Otherwise it measures multithreaded CPU implementations at reduced sizes.</p>}
      </Card>

      <ErrorNote message={error} />

      {data && fastest && naive && (
        <>
          <div className="kpi-grid">
            <Kpi label="Device" value={data.device === "cuda" ? "CUDA" : "CPU"} sub={data.device_name} color="var(--cyan)" />
            <Kpi label="Peak GEMM" value={`${fmt(fastest.gflops)} GFLOP/s`} sub={fastest.name} color="var(--violet)" />
            <Kpi label="Speedup over Naive" value={`${fmt(naive.time_ms / fastest.time_ms, 1)}×`} sub={`shape ${fastest.shape}`} color="var(--amber)" />
            <Kpi label="Verified" value={`${passed} / ${data.results.length}`} sub={`peak ${fmt(peakBw, 1)} GB/s`} color={passed === data.results.length ? "var(--emerald)" : "var(--rose)"} />
          </div>
          <div className="grid-2">
            <Card title="GEMM Optimization Ladder" subtitle="Achieved FP32 throughput"><Bars rows={gemms} value={(r) => r.gflops} unit="GF/s" color="linear-gradient(90deg,#7c3aed,#c084fc)" /></Card>
            <Card title="Memory-Bound Kernels" subtitle="Effective memory bandwidth"><Bars rows={others} value={(r) => r.bandwidth_gbps} unit="GB/s" color="linear-gradient(90deg,#0891b2,#22d3ee)" /></Card>
          </div>
          <Card title="All Results">
            <div className="table-wrap">
              <table className="data-table">
                <thead><tr><th>Kernel</th><th>Technique</th><th>Shape</th><th>Time</th><th>FLOP/B</th><th>Max error</th><th /></tr></thead>
                <tbody>
                  {data.results.map((r) => (
                    <tr key={r.id}>
                      <td>{r.name}</td>
                      <td className="muted">{r.technique}</td>
                      <td className="mono">{r.shape}</td>
                      <td className="mono">{fmt(r.time_ms, 2)} ms</td>
                      <td className="mono">{fmt(r.arithmetic_intensity, 2)}</td>
                      <td className="mono">{r.max_abs_error.toExponential(1)}</td>
                      <td>{r.verified ? <CheckCircle2 size={14} color="var(--emerald)" /> : <XCircle size={14} color="var(--rose)" />}</td>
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
