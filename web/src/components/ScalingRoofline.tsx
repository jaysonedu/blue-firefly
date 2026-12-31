import React from "react";
import type { BandwidthSweepResult, RooflinePoint } from "../types";

interface Props {
  sweep: BandwidthSweepResult | null;
  roofline: (RooflinePoint & { hbm_bandwidth_gbps?: number }) | null;
}

function formatSize(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(0)}M`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)}K`;
  return `${bytes}B`;
}

export const ScalingRoofline: React.FC<Props> = ({ sweep, roofline }) => {
  // 1. Bandwidth Sweep SVG (Ring vs Halving-Doubling BusBW)
  const renderSweepChart = () => {
    if (!sweep || sweep.points.length === 0) return null;
    const W = 520;
    const H = 230;
    const pad = { l: 48, r: 16, t: 18, b: 36 };
    const pts = sweep.points;
    const maxBw = Math.max(
      1,
      ...pts.map((p) => Math.max(p.ring_busbw_gbps, p.tree_busbw_gbps, p.hier_busbw_gbps))
    ) * 1.15;

    const xOf = (idx: number) =>
      pad.l + (idx / Math.max(1, pts.length - 1)) * (W - pad.l - pad.r);
    const yOf = (bw: number) =>
      H - pad.b - (bw / maxBw) * (H - pad.t - pad.b);

    const ringPath = pts
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yOf(p.ring_busbw_gbps).toFixed(1)}`)
      .join(" ");
    const treePath = pts
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yOf(p.tree_busbw_gbps).toFixed(1)}`)
      .join(" ");

    const hasHier = pts.some((p) => p.hier_time_us > 0 && Math.abs(p.hier_time_us - p.ring_time_us) > 1e-6);
    const hierPath = pts
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xOf(i).toFixed(1)} ${yOf(p.hier_busbw_gbps).toFixed(1)}`)
      .join(" ");

    return (
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">AllReduce Bus Bandwidth Sweep (Latency vs Bandwidth Bound)</h3>
            <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
              {sweep.world_size} ranks · {sweep.intra_node_link} intra · {sweep.inter_node_link} inter
            </div>
          </div>
          <div style={{ display: "flex", gap: 12, fontSize: 11 }}>
            <span style={{ color: "#22d3ee" }}>● Ring BusBW</span>
            <span style={{ color: "#f59e0b" }}>● Halving-Doubling BusBW</span>
            {hasHier && <span style={{ color: "#c084fc" }}>● Hierarchical BusBW</span>}
          </div>
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
          {[0.25, 0.5, 0.75, 1.0].map((frac) => {
            const y = H - pad.b - frac * (H - pad.t - pad.b);
            const val = maxBw * frac;
            return (
              <g key={frac}>
                <line x1={pad.l} y1={y} x2={W - pad.r} y2={y} stroke="#1e293b" strokeDasharray="3 3" />
                <text x={pad.l - 6} y={y + 3} fill="#64748b" fontSize={10} textAnchor="end">
                  {val.toFixed(0)}
                </text>
              </g>
            );
          })}
          <text x={12} y={H / 2} fill="#64748b" fontSize={10} transform={`rotate(-90 12 ${H / 2})`} textAnchor="middle">
            BusBW (GB/s)
          </text>

          <path d={ringPath} fill="none" stroke="#22d3ee" strokeWidth={2.5} />
          <path d={treePath} fill="none" stroke="#f59e0b" strokeWidth={2.5} strokeDasharray="5 3" />
          {hasHier && <path d={hierPath} fill="none" stroke="#c084fc" strokeWidth={2.5} />}

          {pts.map((p, i) => (
            <g key={p.bytes}>
              <circle cx={xOf(i)} cy={yOf(p.ring_busbw_gbps)} r={3.2} fill="#22d3ee">
                <title>{`${formatSize(p.bytes)}: Ring ${p.ring_busbw_gbps.toFixed(1)} GB/s (${p.ring_time_us.toFixed(1)} us)`}</title>
              </circle>
              <circle cx={xOf(i)} cy={yOf(p.tree_busbw_gbps)} r={3.2} fill="#f59e0b">
                <title>{`${formatSize(p.bytes)}: Tree ${p.tree_busbw_gbps.toFixed(1)} GB/s (${p.tree_time_us.toFixed(1)} us)`}</title>
              </circle>
              {hasHier && (
                <circle cx={xOf(i)} cy={yOf(p.hier_busbw_gbps)} r={3.2} fill="#c084fc">
                  <title>{`${formatSize(p.bytes)}: Hierarchical ${p.hier_busbw_gbps.toFixed(1)} GB/s (${p.hier_time_us.toFixed(1)} us)`}</title>
                </circle>
              )}
              {i % 2 === 0 && (
                <text x={xOf(i)} y={H - 12} fill="#64748b" fontSize={10} textAnchor="middle">
                  {formatSize(p.bytes)}
                </text>
              )}
            </g>
          ))}
        </svg>
      </div>
    );
  };

  // 2. Log-Log Roofline Model SVG
  const renderRooflineChart = () => {
    if (!roofline) return null;
    const W = 520;
    const H = 230;
    const pad = { l: 52, r: 20, t: 18, b: 36 };
    // ridge = peak (GFLOP/s) / bandwidth (GB/s), so bandwidth follows from the ridge point.
    const hbmBw =
      roofline.hbm_bandwidth_gbps ??
      (roofline.peak_tflops * 1000) / Math.max(1e-6, roofline.ridge_point_flop_per_byte);
    const peak = Math.max(10, roofline.peak_tflops);

    const minX = 1;
    const maxX = 2048;
    const minY = 1;
    const maxY = peak * 1.4;

    const logX = (ai: number) => {
      const clamped = Math.max(minX, Math.min(maxX, ai));
      return pad.l + ((Math.log10(clamped) - Math.log10(minX)) / (Math.log10(maxX) - Math.log10(minX))) * (W - pad.l - pad.r);
    };
    const logY = (tf: number) => {
      const clamped = Math.max(minY, Math.min(maxY, tf));
      return H - pad.b - ((Math.log10(clamped) - Math.log10(minY)) / (Math.log10(maxY) - Math.log10(minY))) * (H - pad.t - pad.b);
    };

    const ridge = Math.max(1, roofline.ridge_point_flop_per_byte);
    const xStart = logX(minX);
    const yStart = logY((minX * hbmBw) / 1000);
    const xRidge = logX(ridge);
    const yPeak = logY(peak);
    const xEnd = logX(maxX);

    const ptX = logX(roofline.arithmetic_intensity_flop_per_byte);
    const ptY = logY(roofline.achieved_tflops);

    return (
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">GPU Roofline Performance Model</h3>
            <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
              Ridge: {ridge.toFixed(1)} FLOP/B · AI: {roofline.arithmetic_intensity_flop_per_byte.toFixed(1)} FLOP/B ·{" "}
              Achieved: {roofline.achieved_tflops.toFixed(1)} / {peak.toFixed(0)} TFLOP/s
            </div>
          </div>
          <span className={`badge ${roofline.regime === "compute_bound" ? "badge-ok" : "badge-warn"}`}>
            {roofline.regime === "compute_bound" ? "Compute-Bound" : "Memory-Bound"}
          </span>
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
          {[1, 10, 100, 1000].map((v) =>
            v <= maxY ? (
              <g key={v}>
                <line x1={pad.l} y1={logY(v)} x2={W - pad.r} y2={logY(v)} stroke="#1e293b" strokeDasharray="3 3" />
                <text x={pad.l - 6} y={logY(v) + 3} fill="#64748b" fontSize={10} textAnchor="end">
                  {v}
                </text>
              </g>
            ) : null
          )}
          {[1, 8, 64, 256, 1024].map((ai) => (
            <text key={ai} x={logX(ai)} y={H - 12} fill="#64748b" fontSize={10} textAnchor="middle">
              {ai}
            </text>
          ))}
          <text x={14} y={H / 2} fill="#64748b" fontSize={10} transform={`rotate(-90 14 ${H / 2})`} textAnchor="middle">
            TFLOP/s (log)
          </text>
          <text x={W / 2} y={H - 2} fill="#64748b" fontSize={10} textAnchor="middle">
            Arithmetic Intensity (FLOP / Byte)
          </text>

          {/* Roofline envelope */}
          <polyline
            points={`${xStart},${yStart} ${xRidge},${yPeak} ${xEnd},${yPeak}`}
            fill="none"
            stroke="#38bdf8"
            strokeWidth={2.5}
          />
          {/* Ridge marker */}
          <line x1={xRidge} y1={yPeak} x2={xRidge} y2={H - pad.b} stroke="#334155" strokeDasharray="4 4" />

          {/* Workload operating point */}
          <circle cx={ptX} cy={ptY} r={6} fill="#10b981" stroke="#070b14" strokeWidth={2}>
            <title>{`${roofline.label}: ${roofline.achieved_tflops.toFixed(1)} TFLOP/s @ ${roofline.arithmetic_intensity_flop_per_byte.toFixed(1)} FLOP/B`}</title>
          </circle>
        </svg>
      </div>
    );
  };

  return (
    <div className="grid-2">
      {renderSweepChart()}
      {renderRooflineChart()}
    </div>
  );
};
