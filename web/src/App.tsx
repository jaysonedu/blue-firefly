import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  Flame,
  Layers,
  Network,
  Play,
  Radio,
  Zap,
} from "lucide-react";
import { DistRunnerPanel } from "./components/DistRunnerPanel";
import { MemoryBreakdownView } from "./components/MemoryBreakdown";
import { ScalingRoofline } from "./components/ScalingRoofline";
import { TimelineTrace } from "./components/TimelineTrace";
import { TopologyCanvas } from "./components/TopologyCanvas";
import type {
  BandwidthSweepResult,
  ClusterPreset,
  CollectiveRunResult,
  DistRunResult,
  TrainingSimResult,
} from "./types";

type TabId = "collectives" | "parallelism" | "pytorch_ddp";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>("collectives");
  const [presets, setPresets] = useState<ClusterPreset[]>([]);
  const [cudaCompiled, setCudaCompiled] = useState(false);
  const [torchVersion, setTorchVersion] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Cluster / Topology controls
  const [selectedPresetId, setSelectedPresetId] = useState("h100_8x_nvlink");
  const [worldSize, setWorldSize] = useState(8);
  const [gpusPerNode, setGpusPerNode] = useState(8);
  const [gpuSku, setGpuSku] = useState("H100_SXM5_80GB");
  const [intraLink, setIntraLink] = useState("NVLink4");
  const [interLink, setInterLink] = useState("InfiniBandNDR");

  // Collective controls
  const [algo, setAlgo] = useState<"RingAllReduce" | "RecursiveHalvingDoubling">("RingAllReduce");
  const [tensorMb, setTensorMb] = useState(16);
  const [collectiveData, setCollectiveData] = useState<CollectiveRunResult | null>(null);
  const [sweepData, setSweepData] = useState<BandwidthSweepResult | null>(null);
  const [loadingCollective, setLoadingCollective] = useState(false);

  // 3D Parallelism & ZeRO controls
  const [modelParamsB, setModelParamsB] = useState(7.0);
  const [dpSize, setDpSize] = useState(4);
  const [tpSize, setTpSize] = useState(1);
  const [ppSize, setPpSize] = useState(2);
  const [numMicroBatches, setNumMicroBatches] = useState(8);
  const [strategy, setStrategy] = useState<"DDP" | "ZeRO1" | "ZeRO2" | "ZeRO3_FSDP">("ZeRO2");
  const [actCheckpoint, setActCheckpoint] = useState(true);
  const [overlapComm, setOverlapComm] = useState(true);
  const [trainingSim, setTrainingSim] = useState<TrainingSimResult | null>(null);
  const [loadingSim, setLoadingSim] = useState(false);

  // Live PyTorch DDP controls
  const [distWorld, setDistWorld] = useState(2);
  const [distSteps, setDistSteps] = useState(6);
  const [distDModel, setDistDModel] = useState(128);
  const [distData, setDistData] = useState<DistRunResult | null>(null);
  const [runningDist, setRunningDist] = useState(false);

  const runCollectiveAndSweep = useCallback(
    async (ws = worldSize, gpn = gpusPerNode, sku = gpuSku, intra = intraLink, inter = interLink, a = algo, mb = tensorMb) => {
      setLoadingCollective(true);
      setErrorMsg(null);
      try {
        const elements = Math.max(ws, Math.round((mb * 1024 * 1024) / 4));
        const [colRes, sweepRes] = await Promise.all([
          fetch("/api/collectives/run", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              world_size: ws,
              gpus_per_node: gpn,
              gpu_sku: sku,
              intra_node_link: intra,
              inter_node_link: inter,
              tensor_elements: Math.min(elements, 16_777_216),
              algorithm: a,
            }),
          }),
          fetch("/api/collectives/sweep", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              world_size: ws,
              gpus_per_node: gpn,
              gpu_sku: sku,
              intra_node_link: intra,
              inter_node_link: inter,
            }),
          }),
        ]);
        if (!colRes.ok) throw new Error((await colRes.json()).detail ?? "Collective failed");
        if (!sweepRes.ok) throw new Error((await sweepRes.json()).detail ?? "Sweep failed");
        setCollectiveData(await colRes.json());
        setSweepData(await sweepRes.json());
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingCollective(false);
      }
    },
    [worldSize, gpusPerNode, gpuSku, intraLink, interLink, algo, tensorMb]
  );

  const runTrainingSim = useCallback(
    async (
      ws = worldSize,
      gpn = gpusPerNode,
      sku = gpuSku,
      intra = intraLink,
      inter = interLink,
      paramsB = modelParamsB,
      dp = dpSize,
      tp = tpSize,
      pp = ppSize,
      mbs = numMicroBatches,
      strat = strategy,
      ckpt = actCheckpoint,
      ovlp = overlapComm,
      a = algo
    ) => {
      setLoadingSim(true);
      setErrorMsg(null);
      try {
        const resp = await fetch("/api/training/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            world_size: Math.max(ws, dp * tp * pp),
            gpus_per_node: gpn,
            gpu_sku: sku,
            intra_node_link: intra,
            inter_node_link: inter,
            model_params_billions: paramsB,
            dp_size: dp,
            tp_size: tp,
            pp_size: pp,
            num_micro_batches: mbs,
            strategy: strat,
            collective_algo: a,
            activation_checkpointing: ckpt,
            mixed_precision_bf16: true,
            overlap_comm_backward: ovlp,
          }),
        });
        if (!resp.ok) throw new Error((await resp.json()).detail ?? "Simulation failed");
        setTrainingSim(await resp.json());
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingSim(false);
      }
    },
    [worldSize, gpusPerNode, gpuSku, intraLink, interLink, modelParamsB, dpSize, tpSize, ppSize, numMicroBatches, strategy, actCheckpoint, overlapComm, algo]
  );

  const runDistBenchmark = async () => {
    setRunningDist(true);
    setErrorMsg(null);
    try {
      const resp = await fetch("/api/dist/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          world_size: distWorld,
          steps: distSteps,
          batch_size: 8,
          seq_len: 64,
          d_model: distDModel,
          num_layers: 2,
          lr: 1e-3,
          backend: "auto",
        }),
      });
      if (!resp.ok) throw new Error((await resp.json()).detail ?? "DDP run failed");
      setDistData(await resp.json());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningDist(false);
    }
  };

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((h) => {
        setPresets(h.presets ?? []);
        setCudaCompiled(Boolean(h.cuda_status?.cuda_compiled));
        setTorchVersion(h.torch_version ?? "");
      })
      .catch(() => {});
    void runCollectiveAndSweep();
    void runTrainingSim();
  }, []);

  const applyPreset = (presetId: string) => {
    setSelectedPresetId(presetId);
    const p = presets.find((x) => x.id === presetId);
    if (!p) return;
    setWorldSize(p.world_size);
    setGpusPerNode(p.gpus_per_node);
    setGpuSku(p.gpu_sku);
    setIntraLink(p.intra_node_link);
    setInterLink(p.inter_node_link);
    const newDp = Math.max(1, Math.floor(p.world_size / Math.max(1, ppSize * tpSize)));
    setDpSize(newDp);
    void runCollectiveAndSweep(p.world_size, p.gpus_per_node, p.gpu_sku, p.intra_node_link, p.inter_node_link, algo, tensorMb);
    void runTrainingSim(p.world_size, p.gpus_per_node, p.gpu_sku, p.intra_node_link, p.inter_node_link, modelParamsB, newDp, tpSize, ppSize, numMicroBatches, strategy, actCheckpoint, overlapComm, algo);
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div
            style={{
              width: 34,
              height: 34,
              borderRadius: 9,
              background: "linear-gradient(135deg, #22d3ee, #3b82f6)",
              display: "grid",
              placeItems: "center",
              boxShadow: "0 0 18px rgba(34,211,238,0.35)",
            }}
          >
            <Flame size={19} color="#070b14" />
          </div>
          <div>
            <div style={{ fontWeight: 700, fontSize: 16, letterSpacing: "0.02em" }}>FIREFLY</div>
            <div style={{ fontSize: 11, color: "var(--text-muted)" }}>ML Infra &amp; Collectives Observatory</div>
          </div>
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <span className="badge badge-cyan">C++20 Core</span>
          <span className={`badge ${cudaCompiled ? "badge-ok" : "badge-warn"}`}>
            {cudaCompiled ? "CUDA Active" : "Hybrid CPU/Gloo + CUDA Ready"}
          </span>
        </div>

        <div className="field-group">
          <label className="field-label">Hardware Cluster Preset</label>
          <select value={selectedPresetId} onChange={(e) => applyPreset(e.target.value)}>
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <div className="field-group">
            <label className="field-label">
              <span>World Size</span>
              <span className="mono">{worldSize}</span>
            </label>
            <select value={worldSize} onChange={(e) => setWorldSize(Number(e.target.value))}>
              {[2, 4, 8, 16, 32].map((n) => (
                <option key={n} value={n}>{n} GPUs</option>
              ))}
            </select>
          </div>
          <div className="field-group">
            <label className="field-label">
              <span>GPUs / Node</span>
              <span className="mono">{gpusPerNode}</span>
            </label>
            <select value={gpusPerNode} onChange={(e) => setGpusPerNode(Number(e.target.value))}>
              {[2, 4, 8].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </div>
        </div>

        <div className="field-group">
          <label className="field-label">GPU Architecture</label>
          <select value={gpuSku} onChange={(e) => setGpuSku(e.target.value)}>
            <option value="H100_SXM5_80GB">NVIDIA H100 SXM5 (80 GB)</option>
            <option value="A100_SXM4_80GB">NVIDIA A100 SXM4 (80 GB)</option>
            <option value="L40S_48GB">NVIDIA L40S (48 GB)</option>
            <option value="RTX_4090_24GB">NVIDIA RTX 4090 (24 GB)</option>
            <option value="SimulatedCPU">Host CPU / Gloo Rank</option>
          </select>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <div className="field-group">
            <label className="field-label">Intra-Node</label>
            <select value={intraLink} onChange={(e) => setIntraLink(e.target.value)}>
              <option value="NVLink4">NVLink 4 (450 GB/s)</option>
              <option value="NVLink3">NVLink 3 (300 GB/s)</option>
              <option value="PCIeGen5">PCIe Gen5 (64 GB/s)</option>
              <option value="PCIeGen4">PCIe Gen4 (32 GB/s)</option>
              <option value="SharedMemory">SharedMem (45 GB/s)</option>
            </select>
          </div>
          <div className="field-group">
            <label className="field-label">Inter-Node</label>
            <select value={interLink} onChange={(e) => setInterLink(e.target.value)}>
              <option value="InfiniBandNDR">IB NDR (50 GB/s)</option>
              <option value="RoCEv2">RoCEv2 (25 GB/s)</option>
              <option value="SharedMemory">SharedMem</option>
            </select>
          </div>
        </div>

        <hr style={{ border: 0, borderTop: "1px solid var(--border)", width: "100%", margin: "4px 0" }} />

        <div className="field-group">
          <label className="field-label">Collective Algorithm</label>
          <select
            value={algo}
            onChange={(e) => setAlgo(e.target.value as "RingAllReduce" | "RecursiveHalvingDoubling")}
          >
            <option value="RingAllReduce">Ring AllReduce (Bandwidth-Optimal)</option>
            <option value="RecursiveHalvingDoubling">Recursive Halving-Doubling (Tree)</option>
          </select>
        </div>

        <div className="field-group">
          <label className="field-label">
            <span>Tensor Payload</span>
            <span className="mono">{tensorMb} MiB</span>
          </label>
          <input
            type="range"
            min={1}
            max={64}
            value={tensorMb}
            onChange={(e) => setTensorMb(Number(e.target.value))}
          />
        </div>

        <button
          className="btn btn-primary"
          onClick={() => void runCollectiveAndSweep()}
          disabled={loadingCollective}
        >
          <Play size={13} />
          {loadingCollective ? "Executing C++ Collectives..." : "Run C++ Collective Engine"}
        </button>

        <hr style={{ border: 0, borderTop: "1px solid var(--border)", width: "100%", margin: "4px 0" }} />

        <div className="field-group">
          <label className="field-label">
            <span>LLM Scale (Parameters)</span>
            <span className="mono">{modelParamsB}B</span>
          </label>
          <input
            type="range"
            min={1}
            max={70}
            step={1}
            value={modelParamsB}
            onChange={(e) => setModelParamsB(Number(e.target.value))}
          />
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 6 }}>
          <div className="field-group">
            <label className="field-label">DP</label>
            <input type="number" min={1} max={64} value={dpSize} onChange={(e) => setDpSize(Number(e.target.value))} />
          </div>
          <div className="field-group">
            <label className="field-label">TP</label>
            <input type="number" min={1} max={16} value={tpSize} onChange={(e) => setTpSize(Number(e.target.value))} />
          </div>
          <div className="field-group">
            <label className="field-label">PP</label>
            <input type="number" min={1} max={16} value={ppSize} onChange={(e) => setPpSize(Number(e.target.value))} />
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <div className="field-group">
            <label className="field-label">Sharding</label>
            <select value={strategy} onChange={(e) => setStrategy(e.target.value as typeof strategy)}>
              <option value="DDP">DDP</option>
              <option value="ZeRO1">ZeRO-1</option>
              <option value="ZeRO2">ZeRO-2</option>
              <option value="ZeRO3_FSDP">ZeRO-3 / FSDP</option>
            </select>
          </div>
          <div className="field-group">
            <label className="field-label">Micro-batches</label>
            <input
              type="number"
              min={1}
              max={64}
              value={numMicroBatches}
              onChange={(e) => setNumMicroBatches(Number(e.target.value))}
            />
          </div>
        </div>

        <label className="toggle-row">
          <span>Activation Checkpointing</span>
          <input type="checkbox" checked={actCheckpoint} onChange={(e) => setActCheckpoint(e.target.checked)} />
        </label>
        <label className="toggle-row">
          <span>Overlap Backward &amp; Comm</span>
          <input type="checkbox" checked={overlapComm} onChange={(e) => setOverlapComm(e.target.checked)} />
        </label>

        <button className="btn" onClick={() => void runTrainingSim()} disabled={loadingSim}>
          <Zap size={13} />
          {loadingSim ? "Simulating 3D Step..." : "Simulate 3D Parallel Step"}
        </button>

        {torchVersion && (
          <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: "auto" }}>
            PyTorch <span className="mono">{torchVersion}</span> · C++20 pybind11
          </div>
        )}
      </aside>

      <main className="main-area">
        <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
          <div className="tab-bar">
            <button
              className={`tab-btn ${activeTab === "collectives" ? "active" : ""}`}
              onClick={() => setActiveTab("collectives")}
            >
              <Network size={15} /> Collectives &amp; Bandwidth
            </button>
            <button
              className={`tab-btn ${activeTab === "parallelism" ? "active" : ""}`}
              onClick={() => setActiveTab("parallelism")}
            >
              <Layers size={15} /> 3D Parallelism, ZeRO &amp; Roofline
            </button>
            <button
              className={`tab-btn ${activeTab === "pytorch_ddp" ? "active" : ""}`}
              onClick={() => setActiveTab("pytorch_ddp")}
            >
              <Cpu size={15} /> Live PyTorch DDP Runner
            </button>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span className="badge badge-cyan">
              <Radio size={11} /> {worldSize} Ranks · {gpuSku.replace(/_/g, " ")}
            </span>
          </div>
        </header>

        {errorMsg && (
          <div className="card" style={{ borderColor: "var(--rose)", color: "#fda4af", fontSize: 13 }}>
            <strong>Error:</strong> {errorMsg}
          </div>
        )}

        {activeTab === "collectives" && (
          <>
            {collectiveData && (
              <div className="kpi-grid">
                <div className="kpi-card">
                  <div className="kpi-label">Bus Bandwidth (busbw)</div>
                  <div className="kpi-value" style={{ color: "var(--cyan)" }}>
                    {collectiveData.busbw_gbps.toFixed(1)} GB/s
                  </div>
                  <div className="kpi-sub">algbw: {collectiveData.algbw_gbps.toFixed(1)} GB/s</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Simulated Collective Latency</div>
                  <div className="kpi-value">{collectiveData.simulated_time_us.toFixed(1)} µs</div>
                  <div className="kpi-sub">C++ wall exec: {(collectiveData.wall_time_us / 1000).toFixed(2)} ms</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Numerical Verification (FP64 Ref)</div>
                  <div className="kpi-value" style={{ color: collectiveData.passed_verification ? "var(--emerald)" : "var(--rose)" }}>
                    {collectiveData.passed_verification ? "EXACT PASS" : "MISMATCH"}
                  </div>
                  <div className="kpi-sub mono">max |err| = {collectiveData.max_abs_error.toExponential(2)}</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Packet Transfers</div>
                  <div className="kpi-value">{collectiveData.packets.length}</div>
                  <div className="kpi-sub">{collectiveData.algorithm}</div>
                </div>
              </div>
            )}

            <TopologyCanvas data={collectiveData} />
            {sweepData && trainingSim && (
              <ScalingRoofline sweep={sweepData} roofline={trainingSim.roofline} />
            )}
            {collectiveData && (
              <TimelineTrace
                events={collectiveData.trace_events}
                title="Collective Step Timeline (Per Rank)"
                subtitle={`${collectiveData.algorithm} across ${collectiveData.world_size} ranks · ${(collectiveData.tensor_bytes / (1024 * 1024)).toFixed(2)} MiB tensor`}
              />
            )}
          </>
        )}

        {activeTab === "parallelism" && trainingSim && (
          <>
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Model FLOPs Utilization (MFU)</div>
                <div className="kpi-value" style={{ color: "var(--cyan)" }}>
                  {trainingSim.mfu_percent.toFixed(1)}%
                </div>
                <div className="kpi-sub">{trainingSim.tokens_per_second.toLocaleString()} tok/s cluster</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Step Latency</div>
                <div className="kpi-value">{(trainingSim.total_step_time_us / 1000).toFixed(1)} ms</div>
                <div className="kpi-sub">
                  Exposed comm: {(trainingSim.exposed_comm_time_us / 1000).toFixed(1)} ms
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">1F1B Pipeline Bubble</div>
                <div className="kpi-value" style={{ color: trainingSim.pipeline_bubble_fraction > 0.2 ? "var(--amber)" : "var(--emerald)" }}>
                  {(trainingSim.pipeline_bubble_fraction * 100).toFixed(1)}%
                </div>
                <div className="kpi-sub">(PP−1) / (M+PP−1)</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Roofline Regime</div>
                <div className="kpi-value" style={{ fontSize: 16, display: "flex", alignItems: "center", gap: 6 }}>
                  <Activity size={16} color="var(--violet)" />
                  {trainingSim.roofline.regime.replace("_", " ").toUpperCase()}
                </div>
                <div className="kpi-sub">
                  {trainingSim.roofline.achieved_tflops.toFixed(1)} / {trainingSim.roofline.peak_tflops.toFixed(0)} TFLOP/s
                </div>
              </div>
            </div>

            <MemoryBreakdownView
              activeMemory={trainingSim.memory}
              comparisons={trainingSim.strategy_comparisons}
            />

            <TimelineTrace
              events={trainingSim.trace_events}
              title="3D Parallelism 1F1B & Backward-Comm Overlap Trace"
              subtitle={`DP=${dpSize} × TP=${tpSize} × PP=${ppSize} · ${modelParamsB}B params · ${strategy}`}
            />

            {sweepData && (
              <ScalingRoofline sweep={sweepData} roofline={trainingSim.roofline} />
            )}
          </>
        )}

        {activeTab === "pytorch_ddp" && (
          <DistRunnerPanel
            data={distData}
            running={runningDist}
            onRun={() => void runDistBenchmark()}
            worldSize={distWorld}
            setWorldSize={setDistWorld}
            steps={distSteps}
            setSteps={setDistSteps}
            dModel={distDModel}
            setDModel={setDistDModel}
          />
        )}
      </main>
    </div>
  );
};
