import React, { useEffect, useMemo, useState } from "react";
import { Pause, Play, RotateCcw, SkipBack, SkipForward } from "lucide-react";
import type { CollectivePacket, CollectiveRunResult } from "../types";

interface Props {
  data: CollectiveRunResult | null;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

export const TopologyCanvas: React.FC<Props> = ({ data }) => {
  const [roundIdx, setRoundIdx] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [progress, setProgress] = useState(0); // 0..1 within current round

  const maxRound = useMemo(() => {
    if (!data || data.packets.length === 0) return 0;
    return Math.max(...data.packets.map((p) => p.round));
  }, [data]);

  useEffect(() => {
    setRoundIdx(0);
    setProgress(0);
    setPlaying(true);
  }, [data?.algorithm, data?.world_size, data?.tensor_elements]);

  useEffect(() => {
    if (!playing || !data || data.packets.length === 0) return;
    let rafId = 0;
    let lastTs = performance.now();
    const roundDurationMs = 950;

    const tick = (now: number) => {
      const dt = now - lastTs;
      lastTs = now;
      setProgress((prev) => {
        const next = prev + dt / roundDurationMs;
        if (next >= 1) {
          setRoundIdx((r) => (r >= maxRound ? 0 : r + 1));
          return 0;
        }
        return next;
      });
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, data, maxRound]);

  const activePackets: CollectivePacket[] = useMemo(() => {
    if (!data) return [];
    return data.packets.filter((p) => p.round === roundIdx);
  }, [data, roundIdx]);

  if (!data) {
    return (
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">GPU Topology & Collective Packet Flow</h3>
        </div>
        <p style={{ color: "var(--text-secondary)", fontSize: 13 }}>
          Run a collective experiment from the sidebar to visualize chunk transfers across ranks.
        </p>
      </div>
    );
  }

  const width = 760;
  const height = 390;
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.35;
  const n = data.world_size;
  const gpusPerNode = Math.max(1, data.topology.gpus_per_node);
  const numNodes = Math.ceil(n / gpusPerNode);

  const positions = Array.from({ length: n }, (_, i) => {
    const angle = (2 * Math.PI * i) / n - Math.PI / 2;
    return {
      x: cx + radius * Math.cos(angle),
      y: cy + radius * Math.sin(angle),
      nodeId: Math.floor(i / gpusPerNode),
    };
  });

  const currentPhase = activePackets[0]?.phase ?? "reduce_scatter";
  const isAllGather = currentPhase === "all_gather";
  const isAllToAll = currentPhase === "all_to_all";
  const phaseLabel = isAllToAll ? "AllToAll exchange" : isAllGather ? "AllGather" : "Reduce-Scatter";

  return (
    <div className="card">
      <div className="card-header">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <h3 className="card-title">GPU Interconnect Topology & Packet Flow</h3>
          <span className={`badge ${isAllToAll ? "badge-warn" : isAllGather ? "badge-warn" : "badge-cyan"}`}>
            {phaseLabel}
          </span>
          <span className="badge mono">
            Round {roundIdx + 1} / {maxRound + 1}
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button
            className="btn"
            title="Reset"
            onClick={() => {
              setRoundIdx(0);
              setProgress(0);
            }}
          >
            <RotateCcw size={13} />
          </button>
          <button
            className="btn"
            title="Previous Round"
            onClick={() => {
              setPlaying(false);
              setRoundIdx((r) => Math.max(0, r - 1));
              setProgress(0.5);
            }}
          >
            <SkipBack size={13} />
          </button>
          <button
            className="btn btn-primary"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
            {playing ? "Pause" : "Play"}
          </button>
          <button
            className="btn"
            title="Next Round"
            onClick={() => {
              setPlaying(false);
              setRoundIdx((r) => Math.min(maxRound, r + 1));
              setProgress(0.5);
            }}
          >
            <SkipForward size={13} />
          </button>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 220px", gap: 16, alignItems: "center" }}>
        <svg
          viewBox={`0 0 ${width} ${height}`}
          style={{
            width: "100%",
            height: "auto",
            maxHeight: 380,
            background: "radial-gradient(circle at center, #0f172a 0%, #070b14 100%)",
            borderRadius: 10,
            border: "1px solid var(--border)",
          }}
        >
          <defs>
            <filter id="glow">
              <feGaussianBlur stdDeviation="2.5" result="coloredBlur" />
              <feMerge>
                <feMergeNode in="coloredBlur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Subtle ring guide */}
          <circle
            cx={cx}
            cy={cy}
            r={radius}
            fill="none"
            stroke="rgba(51,65,85,0.35)"
            strokeDasharray="4 6"
            strokeWidth={1.2}
          />

          {/* Base topology links */}
          {Array.from({ length: n }, (_, i) => {
            const next = (i + 1) % n;
            const p1 = positions[i];
            const p2 = positions[next];
            const sameNode = p1.nodeId === p2.nodeId;
            return (
              <line
                key={`base-${i}`}
                x1={p1.x}
                y1={p1.y}
                x2={p2.x}
                y2={p2.y}
                stroke={sameNode ? "rgba(56, 189, 248, 0.2)" : "rgba(244, 63, 94, 0.25)"}
                strokeWidth={sameNode ? 2 : 1.5}
                strokeDasharray={sameNode ? undefined : "5 4"}
              />
            );
          })}

          {/* Active collective transfers for this round */}
          {activePackets.map((pkt, idx) => {
            const s = positions[pkt.src_rank];
            const d = positions[pkt.dst_rank];
            if (!s || !d) return null;
            const sameNode = s.nodeId === d.nodeId;
            const color = isAllGather ? "#f59e0b" : sameNode ? "#22d3ee" : "#fb7185";
            const px = s.x + (d.x - s.x) * progress;
            const py = s.y + (d.y - s.y) * progress;

            return (
              <g key={`pkt-${idx}`}>
                <line
                  x1={s.x}
                  y1={s.y}
                  x2={d.x}
                  y2={d.y}
                  stroke={color}
                  strokeOpacity={0.55}
                  strokeWidth={2.5}
                />
                <circle cx={px} cy={py} r={6.5} fill={color} filter="url(#glow)" />
                <text
                  x={px}
                  y={py - 11}
                  textAnchor="middle"
                  fill="#f8fafc"
                  fontSize={10}
                  fontWeight={700}
                  className="mono"
                >
                  c{pkt.chunk_id}
                </text>
              </g>
            );
          })}

          {/* GPU Rank nodes */}
          {positions.map((pos, r) => {
            const nodeColors = ["#0ea5e9", "#8b5cf6", "#10b981", "#f59e0b"];
            const ringColor = nodeColors[pos.nodeId % nodeColors.length];
            return (
              <g key={`rank-${r}`}>
                <circle
                  cx={pos.x}
                  cy={pos.y}
                  r={25}
                  fill="#0f172a"
                  stroke={ringColor}
                  strokeWidth={2.5}
                />
                <text
                  x={pos.x}
                  y={pos.y - 2}
                  textAnchor="middle"
                  fill="#f8fafc"
                  fontSize={12}
                  fontWeight={700}
                >
                  GPU {r}
                </text>
                <text
                  x={pos.x}
                  y={pos.y + 12}
                  textAnchor="middle"
                  fill="#94a3b8"
                  fontSize={9}
                  className="mono"
                >
                  N{pos.nodeId}
                </text>
              </g>
            );
          })}

          {/* Center summary */}
          <text x={cx} y={cy - 10} textAnchor="middle" fill="#e2e8f0" fontSize={13} fontWeight={700}>
            {data.algorithm}
          </text>
          <text x={cx} y={cy + 8} textAnchor="middle" fill="#94a3b8" fontSize={11} className="mono">
            {n} GPUs · {numNodes} {numNodes === 1 ? "Node" : "Nodes"}
          </text>
          <text x={cx} y={cy + 25} textAnchor="middle" fill="#22d3ee" fontSize={11} className="mono">
            BusBW: {data.busbw_gbps.toFixed(1)} GB/s
          </text>
        </svg>

        {/* Packet inspector */}
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          <div style={{ fontSize: 12, fontWeight: 600, color: "var(--text-secondary)" }}>
            Round Scrubber
          </div>
          <input
            type="range"
            min={0}
            max={maxRound}
            value={roundIdx}
            onChange={(e) => {
              setPlaying(false);
              setRoundIdx(Number(e.target.value));
              setProgress(0.5);
            }}
          />
          <div
            style={{
              maxHeight: 265,
              overflowY: "auto",
              display: "flex",
              flexDirection: "column",
              gap: 6,
              paddingRight: 4,
            }}
          >
            {activePackets.slice(0, 8).map((pkt, i) => (
              <div
                key={i}
                style={{
                  background: "var(--bg-elevated)",
                  border: "1px solid var(--border)",
                  borderRadius: 7,
                  padding: "6px 8px",
                  fontSize: 11,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 600 }}>
                  <span className="mono">
                    R{pkt.src_rank} → R{pkt.dst_rank}
                  </span>
                  <span style={{ color: "var(--cyan)" }} className="mono">
                    chunk {pkt.chunk_id}
                  </span>
                </div>
                <div style={{ color: "var(--text-muted)", fontSize: 10, marginTop: 2 }}>
                  {formatBytes(pkt.bytes)} · {pkt.duration_us.toFixed(1)} µs · {pkt.link_bandwidth_gbps} GB/s
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
