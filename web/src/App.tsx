import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  Flame,
  FlaskConical,
  Gauge,
  Layers,
  Network,
  Play,
  Radio,
  Sparkles,
  Zap,
} from "lucide-react";
import { getJson, postJson } from "./api";
import { CheckpointPanel } from "./components/CheckpointPanel";
import { ContextParallelPanel } from "./components/ContextParallelPanel";
import { SequenceParallelPanel } from "./components/SequenceParallelPanel";
import { DistRunnerPanel, type DistOptions } from "./components/DistRunnerPanel";
import { Fp8TrainingPanel } from "./components/Fp8TrainingPanel";
import { InferencePanel } from "./components/InferencePanel";
import { KernelLabPanel } from "./components/KernelLabPanel";
import { LoraPanel } from "./components/LoraPanel";
import { MoePanel } from "./components/MoePanel";
import { HsdpPanel } from "./components/HsdpPanel";
import { OffloadPanel } from "./components/OffloadPanel";
import { OpsPanel } from "./components/OpsPanel";
import { MemoryBreakdownView } from "./components/MemoryBreakdown";
import { PlannerPanel } from "./components/PlannerPanel";
import { ScalingRoofline } from "./components/ScalingRoofline";
import { TimelineTrace } from "./components/TimelineTrace";
import { TopologyCanvas } from "./components/TopologyCanvas";
import type {
  BandwidthSweepResult,
  ClusterConfig,
  ClusterPreset,
  CollectiveAlgo,
  CollectiveOp,
  ModelPreset,
  PlanCandidate,
  CollectiveRunResult,
  DistRunResult,
  TrainingSimResult,
} from "./types";

type TabId = "collectives" | "parallelism" | "planner" | "moe" | "context" | "sequence" | "inference" | "lora" | "fp8" | "hsdp" | "offload" | "checkpoint" | "kernels" | "pytorch_ddp" | "ops";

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
  const [op, setOp] = useState<CollectiveOp>("AllReduce");
  const [algo, setAlgo] = useState<CollectiveAlgo>("RingAllReduce");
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
  const [pipelineSchedule, setPipelineSchedule] = useState<"GPipe" | "1F1B" | "Interleaved1F1B">("1F1B");
  const [virtualStages, setVirtualStages] = useState(2);
  const [trainingSim, setTrainingSim] = useState<TrainingSimResult | null>(null);
  const [loadingSim, setLoadingSim] = useState(false);

  // Live PyTorch DDP controls
  const [distWorld, setDistWorld] = useState(2);
  const [distSteps, setDistSteps] = useState(20);
  const [distOptions, setDistOptions] = useState<DistOptions>({
    grad_accum_steps: 1,
    comm_dtype: "fp32",
    zero1: false,
    activation_checkpointing: false,
    strategy: "ddp",
  });
  const [distDModel, setDistDModel] = useState(128);
  const [distData, setDistData] = useState<DistRunResult | null>(null);
  const [runningDist, setRunningDist] = useState(false);

  const runCollectiveAndSweep = useCallback(
    async (ws = worldSize, gpn = gpusPerNode, sku = gpuSku, intra = intraLink, inter = interLink, a = algo, mb = tensorMb, collectiveOp = op) => {
      setLoadingCollective(true);
      setErrorMsg(null);
      try {
        const elements = Math.max(ws, Math.round((mb * 1024 * 1024) / 4));
        const topology = {
          world_size: ws,
          gpus_per_node: gpn,
          gpu_sku: sku,
          intra_node_link: intra,
          inter_node_link: inter,
        };
        const [colRes, sweepRes] = await Promise.all([
          postJson<CollectiveRunResult>("/api/collectives/run", {
            ...topology,
            num_elements: Math.min(elements, 16_777_216),
            op: collectiveOp,
            algorithm: a,
          }),
          postJson<BandwidthSweepResult>("/api/collectives/sweep", topology),
        ]);
        setCollectiveData(colRes);
        setSweepData(sweepRes);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingCollective(false);
      }
    },
    [worldSize, gpusPerNode, gpuSku, intraLink, interLink, algo, tensorMb, op]
  );

  const runTrainingSim = useCallback(
    async (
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
      a = algo,
      schedule = pipelineSchedule,
      virt = virtualStages,
      shape?: { num_layers: number; hidden_dim: number; num_heads: number }
    ) => {
      setLoadingSim(true);
      setErrorMsg(null);
      try {
        const result = await postJson<TrainingSimResult>("/api/simulation/step", {
          gpus_per_node: gpn,
          gpu_sku: sku,
          intra_node_link: intra,
          inter_node_link: inter,
          model_params_billions: paramsB,
          ...shape,
          dp_size: dp,
          tp_size: tp,
          pp_size: pp,
          num_micro_batches: mbs,
          strategy: strat,
          collective_algo: a,
          activation_checkpointing: ckpt,
          mixed_precision_bf16: true,
          overlap_comm_backward: ovlp,
          pipeline_schedule: schedule,
          virtual_pipeline_stages: schedule === "Interleaved1F1B" ? virt : 1,
        });
        setTrainingSim(result);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingSim(false);
      }
    },
    [gpusPerNode, gpuSku, intraLink, interLink, modelParamsB, dpSize, tpSize, ppSize, numMicroBatches, strategy, actCheckpoint, overlapComm, algo, pipelineSchedule, virtualStages]
  );

  const runDistBenchmark = async () => {
    setRunningDist(true);
    setErrorMsg(null);
    try {
      const result = await postJson<DistRunResult>("/api/dist/run", {
        world_size: distWorld,
        steps: distSteps,
        batch_size: 8,
        seq_len: 64,
        model_dim: distDModel,
        layers: 2,
        lr: 3e-3,
        backend: "auto",
        ...distOptions,
      });
      setDistData(result);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningDist(false);
    }
  };

  useEffect(() => {
    getJson<ClusterPreset[]>("/api/presets").then(setPresets).catch(() => {});
    getJson<{ cuda_compiled: boolean; torch_version: string }>("/api/capabilities")
      .then((caps) => {
        setCudaCompiled(caps.cuda_compiled);
        setTorchVersion(caps.torch_version);
      })
      .catch(() => {});
    void runCollectiveAndSweep();
    void runTrainingSim();
  }, []);

  const cluster: ClusterConfig = {
    gpu_sku: gpuSku,
    gpus_per_node: gpusPerNode,
    intra_node_link: intraLink,
    inter_node_link: interLink,
  };

  const inspectPlan = (c: PlanCandidate, model: ModelPreset) => {
    setModelParamsB(model.params_b);
    setDpSize(c.dp_size);
    setTpSize(c.tp_size);
    setPpSize(c.pp_size);
    setNumMicroBatches(c.num_micro_batches);
    setStrategy(c.strategy);
    setActCheckpoint(c.activation_checkpointing);
    setActiveTab("parallelism");
    void runTrainingSim(
      gpusPerNode, gpuSku, intraLink, interLink, model.params_b, c.dp_size, c.tp_size, c.pp_size,
      c.num_micro_batches, c.strategy, c.activation_checkpointing, overlapComm, algo,
      pipelineSchedule, virtualStages,
      { num_layers: model.layers, hidden_dim: model.hidden, num_heads: model.heads },
    );
  };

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
    void runTrainingSim(p.gpus_per_node, p.gpu_sku, p.intra_node_link, p.inter_node_link, modelParamsB, newDp, tpSize, ppSize, numMicroBatches, strategy, actCheckpoint, overlapComm, algo);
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
            <option value="B200_180GB">NVIDIA B200 (180 GB)</option>
            <option value="H200_SXM_141GB">NVIDIA H200 SXM (141 GB)</option>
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
              <option value="NVLink5">NVLink 5 (900 GB/s)</option>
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
              <option value="InfiniBandXDR">IB XDR (100 GB/s)</option>
              <option value="InfiniBandNDR">IB NDR (50 GB/s)</option>
              <option value="RoCEv2">RoCEv2 (25 GB/s)</option>
              <option value="SharedMemory">SharedMem</option>
            </select>
          </div>
        </div>

        <hr style={{ border: 0, borderTop: "1px solid var(--border)", width: "100%", margin: "4px 0" }} />

        <div className="field-group">
          <label className="field-label">Collective Op</label>
          <select value={op} onChange={(e) => setOp(e.target.value as CollectiveOp)}>
            <option value="AllReduce">AllReduce</option>
            <option value="AllGather">AllGather (ZeRO / FSDP)</option>
            <option value="ReduceScatter">ReduceScatter</option>
            <option value="AllToAll">AllToAll (MoE dispatch)</option>
          </select>
        </div>

        <div className="field-group">
          <label className="field-label">Collective Algorithm</label>
          <select
            value={algo}
            disabled={op !== "AllReduce"}
            onChange={(e) => setAlgo(e.target.value as CollectiveAlgo)}
          >
            <option value="RingAllReduce">Ring AllReduce (Bandwidth-Optimal)</option>
            <option value="RecursiveHalvingDoubling">Recursive Halving-Doubling (Tree)</option>
            <option value="HierarchicalAllReduce">Hierarchical (Topology-Aware)</option>
            <option value="Auto">Auto (Cost-Model Tuned)</option>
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
        <div className="field-group">
          <label className="field-label">Pipeline Schedule</label>
          <select value={pipelineSchedule} onChange={(e) => setPipelineSchedule(e.target.value as typeof pipelineSchedule)}>
            <option value="GPipe">GPipe</option>
            <option value="1F1B">1F1B</option>
            <option value="Interleaved1F1B">Interleaved 1F1B</option>
          </select>
        </div>
        {pipelineSchedule === "Interleaved1F1B" && (
          <div className="field-group">
            <label className="field-label">Virtual Stages</label>
            <input type="number" min={2} max={8} value={virtualStages} onChange={(e) => setVirtualStages(Number(e.target.value))} />
          </div>
        )}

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
              <Cpu size={15} /> Live PyTorch Distributed Runner
            </button>
            <button className={`tab-btn ${activeTab === "planner" ? "active" : ""}`} onClick={() => setActiveTab("planner")}>
              <Sparkles size={15} /> Planner
            </button>
            <button className={`tab-btn ${activeTab === "moe" ? "active" : ""}`} onClick={() => setActiveTab("moe")}>
              <Network size={15} /> MoE
            </button>
            <button className={`tab-btn ${activeTab === "context" ? "active" : ""}`} onClick={() => setActiveTab("context")}>
              Context
            </button>
            <button className={`tab-btn ${activeTab === "sequence" ? "active" : ""}`} onClick={() => setActiveTab("sequence")}>
              Sequence
            </button>
            <button className={`tab-btn ${activeTab === "inference" ? "active" : ""}`} onClick={() => setActiveTab("inference")}>
              <Gauge size={15} /> Inference
            </button>
            <button className={`tab-btn ${activeTab === "lora" ? "active" : ""}`} onClick={() => setActiveTab("lora")}>
              LoRA
            </button>
            <button className={`tab-btn ${activeTab === "fp8" ? "active" : ""}`} onClick={() => setActiveTab("fp8")}>
              FP8
            </button>
            <button className={`tab-btn ${activeTab === "hsdp" ? "active" : ""}`} onClick={() => setActiveTab("hsdp")}>
              HSDP
            </button>
            <button className={`tab-btn ${activeTab === "offload" ? "active" : ""}`} onClick={() => setActiveTab("offload")}>
              Offload
            </button>
            <button className={`tab-btn ${activeTab === "checkpoint" ? "active" : ""}`} onClick={() => setActiveTab("checkpoint")}>
              Checkpoint
            </button>
            <button className={`tab-btn ${activeTab === "kernels" ? "active" : ""}`} onClick={() => setActiveTab("kernels")}>
              <FlaskConical size={15} /> Kernel Lab
            </button>
            <button className={`tab-btn ${activeTab === "ops" ? "active" : ""}`} onClick={() => setActiveTab("ops")}>
              <Activity size={15} /> Ops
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
                  <div className="kpi-sub">{collectiveData.op} · {collectiveData.algorithm}</div>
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
                <div className="kpi-sub">{Math.round(trainingSim.tokens_per_second).toLocaleString()} tok/s cluster</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Step Latency</div>
                <div className="kpi-value">{(trainingSim.total_step_time_us / 1000).toFixed(1)} ms</div>
                <div className="kpi-sub">
                  Exposed comm: {(trainingSim.exposed_comm_time_us / 1000).toFixed(1)} ms
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">{trainingSim.pipeline_schedule} Pipeline Bubble</div>
                <div className="kpi-value" style={{ color: trainingSim.pipeline_bubble_fraction > 0.2 ? "var(--amber)" : "var(--emerald)" }}>
                  {(trainingSim.pipeline_bubble_fraction * 100).toFixed(1)}%
                </div>
                <div className="kpi-sub">
                  {trainingSim.pipeline_schedule === "1F1B" ? "(PP−1) / (M+PP−1)" : "idle fraction from the scheduled trace"}
                </div>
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
              title={`3D Parallelism ${trainingSim.pipeline_schedule} & Backward-Comm Overlap Trace`}
              subtitle={`DP=${dpSize} × TP=${tpSize} × PP=${ppSize} · ${modelParamsB}B params · ${strategy}`}
            />

            {sweepData && (
              <ScalingRoofline sweep={sweepData} roofline={trainingSim.roofline} />
            )}
          </>
        )}

        {activeTab === "planner" && <PlannerPanel cluster={cluster} onApply={inspectPlan} />}
        {activeTab === "moe" && <MoePanel cluster={cluster} />}
        {activeTab === "context" && <ContextParallelPanel cluster={cluster} />}
        {activeTab === "sequence" && <SequenceParallelPanel cluster={cluster} />}
        {activeTab === "inference" && <InferencePanel cluster={cluster} />}
        {activeTab === "lora" && <LoraPanel cluster={cluster} />}
        {activeTab === "fp8" && <Fp8TrainingPanel cluster={cluster} />}
        {activeTab === "hsdp" && <HsdpPanel cluster={cluster} />}
        {activeTab === "offload" && <OffloadPanel cluster={cluster} />}
        {activeTab === "checkpoint" && <CheckpointPanel />}
        {activeTab === "kernels" && <KernelLabPanel />}
        {activeTab === "ops" && <OpsPanel />}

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
            options={distOptions}
            setOptions={setDistOptions}
          />
        )}
      </main>
    </div>
  );
};
