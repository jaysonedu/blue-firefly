import React, { useState } from "react";
import { Gauge } from "lucide-react";
import type { ClusterConfig, InferencePoint, InferenceResult } from "../types";
import { useModels, usePost } from "../useApi";
import { Card, ErrorNote, Field, Kpi, fmt, fmtCompact, fmtUsd } from "./ui";

const BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256];

const TradeoffChart: React.FC<{ points: InferencePoint[]; current: InferencePoint; slo: number }> = ({ points, current, slo }) => {
  const W = 560, H = 260, pad = { l: 56, r: 52, t: 16, b: 36 };
  const maxX = Math.max(2, ...points.map((p) => p.batch_size));
  const maxTps = Math.max(...points.map((p) => p.tokens_per_second)) * 1.1;
  const maxLat = Math.max(slo, ...points.map((p) => p.tpot_ms)) * 1.1;
  const x = (b: number) => pad.l + (Math.log2(b) / Math.log2(maxX)) * (W - pad.l - pad.r);
  const yT = (v: number) => H - pad.b - (v / maxTps) * (H - pad.t - pad.b);
  const yL = (v: number) => H - pad.b - (v / maxLat) * (H - pad.t - pad.b);
  const path = (f: (p: InferencePoint) => number) => points.map((p, i) => `${i ? "L" : "M"}${x(p.batch_size)},${f(p)}`).join(" ");
  const inRange = current.batch_size <= maxX;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }} role="img" aria-label="Throughput and latency versus batch size">
      <defs>
        <linearGradient id="tpsFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.35" />
          <stop offset="100%" stopColor="#22d3ee" stopOpacity="0" />
        </linearGradient>
      </defs>
      {[0, 0.25, 0.5, 0.75, 1].map((f) => (
        <g key={f}>
          <line x1={pad.l} x2={W - pad.r} y1={yT(f * maxTps)} y2={yT(f * maxTps)} stroke="#1e293b" strokeDasharray="3 3" />
          <text x={pad.l - 6} y={yT(f * maxTps) + 3} fill="#22d3ee" fontSize={10} textAnchor="end">{fmtCompact(f * maxTps)}</text>
          <text x={W - pad.r + 6} y={yL(f * maxLat) + 3} fill="#f59e0b" fontSize={10}>{fmt(f * maxLat)}</text>
        </g>
      ))}
      <line x1={pad.l} x2={W - pad.r} y1={yL(slo)} y2={yL(slo)} stroke="#f43f5e" strokeDasharray="6 4" />
      <text x={W - pad.r - 4} y={yL(slo) - 5} fill="#fb7185" fontSize={10} textAnchor="end">SLO {slo} ms</text>
      <path d={`${path((p) => yT(p.tokens_per_second))} L${x(points[points.length - 1].batch_size)},${H - pad.b} L${pad.l},${H - pad.b} Z`} fill="url(#tpsFill)" />
      <path d={path((p) => yT(p.tokens_per_second))} fill="none" stroke="#22d3ee" strokeWidth={2.5} />
      <path d={path((p) => yL(p.tpot_ms))} fill="none" stroke="#f59e0b" strokeWidth={2.5} />
      {points.map((p) => (
        <g key={p.batch_size}>
          <circle cx={x(p.batch_size)} cy={yT(p.tokens_per_second)} r={3.5} fill="#22d3ee">
            <title>{`batch ${p.batch_size}: ${fmt(p.tokens_per_second)} tok/s, ${fmt(p.tpot_ms, 1)} ms/token`}</title>
          </circle>
          {(p.batch_size & (p.batch_size - 1)) === 0 && (
            <text x={x(p.batch_size)} y={H - pad.b + 15} fill="#64748b" fontSize={10} textAnchor="middle">{p.batch_size}</text>
          )}
        </g>
      ))}
      {inRange && (
        <g>
          <line x1={x(current.batch_size)} x2={x(current.batch_size)} y1={pad.t} y2={H - pad.b} stroke="#e2e8f0" strokeOpacity={0.4} />
          <circle cx={x(current.batch_size)} cy={yT(current.tokens_per_second)} r={6} fill="#22d3ee" stroke="#070b14" strokeWidth={2} />
          <circle cx={x(current.batch_size)} cy={yL(current.tpot_ms)} r={6} fill="#f59e0b" stroke="#070b14" strokeWidth={2} />
        </g>
      )}
      <text x={W / 2} y={H - 4} fill="#64748b" fontSize={10} textAnchor="middle">Concurrent sequences (log scale)</text>
    </svg>
  );
};

export const InferencePanel: React.FC<{ cluster: ClusterConfig }> = ({ cluster }) => {
  const models = useModels();
  const [modelId, setModelId] = useState("llama3-70b");
  const [tp, setTp] = useState(4);
  const [dtype, setDtype] = useState("bf16");
  const [kvDtype, setKvDtype] = useState("bf16");
  const [batchIdx, setBatchIdx] = useState(5);
  const [prompt, setPrompt] = useState(2048);
  const [output, setOutput] = useState(512);
  const [slo, setSlo] = useState(50);
  const [allocator, setAllocator] = useState<"contiguous" | "paged">("paged");
  const [continuous, setContinuous] = useState(true);
  const [specTokens, setSpecTokens] = useState(4);
  const [prefixHit, setPrefixHit] = useState(0);
  const [disaggregated, setDisaggregated] = useState(false);
  const [prefillGpus, setPrefillGpus] = useState(4);
  const [decodeGpus, setDecodeGpus] = useState(4);
  const model = models.find((m) => m.id === modelId);

  const { data, error } = usePost<InferenceResult>("/api/inference/estimate", {
    ...cluster,
    tp_size: tp,
    weight_dtype: dtype,
    kv_dtype: kvDtype,
    batch_size: BATCHES[batchIdx],
    prompt_tokens: prompt,
    output_tokens: output,
    tpot_slo_ms: slo,
    kv_allocator: allocator,
    continuous_batching: continuous,
    speculative_tokens: specTokens,
    prefix_cache_hit_rate: prefixHit / 100,
    disaggregated,
    prefill_gpus: prefillGpus,
    decode_gpus: decodeGpus,
    ...(model && {
      model_params_billions: model.params_b,
      num_layers: model.layers,
      hidden_dim: model.hidden,
      num_heads: model.heads,
      num_kv_heads: model.kv_heads,
    }),
  }, 120);

  const cur = data?.current;
  const segs = data && cur
    ? [
        { label: "Weights", gb: data.weights_gb_per_gpu, color: "#38bdf8" },
        { label: "Runtime", gb: data.overhead_gb_per_gpu, color: "#64748b" },
        { label: "KV cache", gb: cur.kv_cache_gb_per_gpu, color: "#a78bfa" },
      ]
    : [];
  const used = segs.reduce((s, x) => s + x.gb, 0);
  const scale = Math.max(used, data?.capacity_gb_per_gpu ?? 1);

  return (
    <>
      <Card
        title={<><Gauge size={16} color="var(--emerald)" /> Inference Capacity Planner</>}
        subtitle="Models prefill and decode on the roofline, including grouped-query KV cache and tensor-parallel communication."
        action={data && <span className={`badge ${data.decode_regime === "compute_bound" ? "badge-ok" : "badge-warn"}`}>
          Decode {data.decode_regime === "compute_bound" ? "compute-bound" : "memory-bound"}
        </span>}
      >
        <div className="form-grid">
          <Field label="Model">
            <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </Field>
          <Field label="Tensor Parallel">
            <select value={tp} onChange={(e) => setTp(Number(e.target.value))}>
              {[1, 2, 4, 8, 16].map((n) => <option key={n} value={n}>TP {n}</option>)}
            </select>
          </Field>
          <Field label="Weights">
            <select value={dtype} onChange={(e) => setDtype(e.target.value)}>
              <option value="bf16">BF16</option><option value="fp8">FP8</option><option value="int4">INT4</option>
            </select>
          </Field>
          <Field label="KV Cache">
            <select value={kvDtype} onChange={(e) => setKvDtype(e.target.value)}>
              <option value="bf16">BF16</option><option value="fp8">FP8</option>
            </select>
          </Field>
          <Field label="Batch Size" value={BATCHES[batchIdx]}>
            <input type="range" min={0} max={BATCHES.length - 1} value={batchIdx} onChange={(e) => setBatchIdx(Number(e.target.value))} />
          </Field>
          <Field label="Prompt Tokens" value={fmt(prompt)}>
            <input type="range" min={128} max={16384} step={128} value={prompt} onChange={(e) => setPrompt(Number(e.target.value))} />
          </Field>
          <Field label="Output Tokens" value={fmt(output)}>
            <input type="range" min={64} max={4096} step={64} value={output} onChange={(e) => setOutput(Number(e.target.value))} />
          </Field>
          <Field label="Latency SLO" value={`${slo} ms`}>
            <input type="range" min={10} max={200} step={5} value={slo} onChange={(e) => setSlo(Number(e.target.value))} />
          </Field>
          <Field label="KV Allocator">
            <select value={allocator} onChange={(e) => setAllocator(e.target.value as typeof allocator)}>
              <option value="contiguous">Contiguous reservation</option>
              <option value="paged">Paged blocks</option>
            </select>
          </Field>
          <Field label="Scheduler">
            <select value={continuous ? "continuous" : "static"} onChange={(e) => setContinuous(e.target.value === "continuous")}>
              <option value="static">Static batching</option>
              <option value="continuous">Continuous batching</option>
            </select>
          </Field>
          <Field label="Speculative Tokens" value={specTokens}>
            <input type="range" min={0} max={8} value={specTokens} onChange={(e) => setSpecTokens(Number(e.target.value))} />
          </Field>
          <Field label="Prefix Cache Hit Rate" value={`${prefixHit}%`}>
            <input type="range" min={0} max={95} step={5} value={prefixHit} onChange={(e) => setPrefixHit(Number(e.target.value))} />
          </Field>
          <Field label="Placement">
            <select value={disaggregated ? "split" : "colocated"} onChange={(e) => setDisaggregated(e.target.value === "split")}>
              <option value="colocated">Colocated prefill + decode</option>
              <option value="split">Disaggregated pools</option>
            </select>
          </Field>
          {disaggregated && (
            <>
              <Field label="Prefill GPUs">
                <select value={prefillGpus} onChange={(e) => setPrefillGpus(Number(e.target.value))}>
                  {[1, 2, 4, 8, 16].map((n) => <option key={n} value={n}>{n}</option>)}
                </select>
              </Field>
              <Field label="Decode GPUs">
                <select value={decodeGpus} onChange={(e) => setDecodeGpus(Number(e.target.value))}>
                  {[1, 2, 4, 8, 16].map((n) => <option key={n} value={n}>{n}</option>)}
                </select>
              </Field>
            </>
          )}
        </div>
      </Card>

      <ErrorNote message={error} />

      {data && cur && (
        <>
          <div className="kpi-grid">
            <Kpi label="Time to First Token" value={`${fmt(cur.ttft_ms)} ms`} sub={`${fmt(cur.e2e_latency_s, 1)} s end to end`} />
            <Kpi label="Time per Output Token" value={`${fmt(cur.tpot_ms, 1)} ms`} sub={`${fmt(cur.tokens_per_second_per_user)} tok/s per user`}
              color={cur.tpot_ms <= slo ? "var(--emerald)" : "var(--rose)"} />
            <Kpi label="Output Throughput" value={`${fmtCompact(cur.tokens_per_second)} tok/s`} sub={`${fmtCompact(cur.tokens_per_second / data.billed_gpus)} tok/s per GPU`} color="var(--cyan)" />
            <Kpi label="Cost / 1M Tokens" value={fmtUsd(cur.usd_per_million_tokens)} sub={`${data.billed_gpus} × ${data.gpu_name.replace("NVIDIA ", "")}`} color="var(--amber)" />
          </div>

          <div className="grid-2">
            <Card
              title="Throughput vs. Latency"
              subtitle={<><span style={{ color: "#22d3ee" }}>● tok/s</span> &nbsp; <span style={{ color: "#f59e0b" }}>● ms per token</span></>}
            >
              <TradeoffChart points={data.sweep} current={cur} slo={slo} />
            </Card>

            <Card
              title="Per-GPU Memory"
              subtitle={`${fmt(used, 1)} of ${fmt(data.capacity_gb_per_gpu, 1)} GB usable · ${fmt(data.kv_bytes_per_token / 1024)} KiB KV per token`}
              action={<span className={`badge ${cur.fits ? "badge-ok" : "badge-danger"}`}>{cur.fits ? "Fits" : "Out of memory"}</span>}
            >
              <div className="stack-bar">
                {segs.map((s) => <div key={s.label} title={`${s.label}: ${fmt(s.gb, 1)} GB`} style={{ width: `${(s.gb / scale) * 100}%`, background: s.color }} />)}
              </div>
              <div className="legend">
                {segs.map((s) => <span key={s.label}><i style={{ background: s.color }} />{s.label} <b className="mono">{fmt(s.gb, 1)} GB</b></span>)}
              </div>
              <dl className="stat-list">
                <dt>Max batch by memory</dt><dd className="mono">{fmt(data.max_batch_size)}</dd>
                <dt>Reserved KV tokens</dt><dd className="mono">{fmt(data.reserved_tokens)}</dd>
                <dt>Batch efficiency</dt><dd className="mono">{fmt(data.batch_efficiency * 100, 0)}%</dd>
                <dt>Speculative speedup</dt><dd className="mono">{fmt(data.speculative_speedup, 2)}×</dd>
                <dt>Uncached prompt tokens</dt><dd className="mono">{fmt(data.uncached_prompt_tokens)}</dd>
                <dt>Billed GPUs</dt><dd className="mono">{data.disaggregated ? `${data.prefill_gpus} prefill + ${data.decode_gpus} decode` : data.tp_size}</dd>
                <dt>KV transfer</dt><dd className="mono">{data.disaggregated ? `${fmt(cur.kv_transfer_ms, 1)} ms · ${fmt(data.kv_transfer_tokens)} tok` : "colocated"}</dd>
                <dt>Decode arithmetic intensity</dt><dd className="mono">{fmt(cur.decode_intensity, 1)} FLOP/B</dd>
                <dt>Hardware ridge point</dt><dd className="mono">{fmt(data.ridge_point)} FLOP/B</dd>
                <dt>Best batch within SLO</dt>
                <dd className="mono">{data.recommended ? `${fmt(data.recommended.batch_size)} (${fmtCompact(data.recommended.tokens_per_second)} tok/s)` : "none"}</dd>
              </dl>
              {!data.recommended && <p className="card-subtitle">Increase tensor parallelism, quantize the weights, or relax the latency SLO.</p>}
            </Card>
          </div>
        </>
      )}
    </>
  );
};
