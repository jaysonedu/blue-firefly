import React from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";
import type { MemoryBreakdown } from "../types";

interface Props {
  activeMemory: MemoryBreakdown;
  comparisons: MemoryBreakdown[];
}

const SEGMENTS: Array<{ key: keyof MemoryBreakdown; label: string; color: string }> = [
  { key: "weights_gb", label: "Weights", color: "#38bdf8" },
  { key: "gradients_gb", label: "Gradients", color: "#a78bfa" },
  { key: "optimizer_states_gb", label: "Optimizer (AdamW)", color: "#f59e0b" },
  { key: "activations_gb", label: "Activations", color: "#10b981" },
  { key: "comm_buffers_gb", label: "Comm Buffers", color: "#64748b" },
];

export const MemoryBreakdownView: React.FC<Props> = ({ activeMemory, comparisons }) => {
  const maxScaleGb = Math.max(
    activeMemory.vram_capacity_gb * 1.15,
    ...comparisons.map((c) => c.total_gb * 1.05),
    10
  );

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">Per-GPU VRAM Sharding Breakdown (DDP vs ZeRO / FSDP)</h3>
          <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
            Active: <strong>{activeMemory.strategy}</strong> · {activeMemory.total_gb.toFixed(2)} GB /{" "}
            {activeMemory.vram_capacity_gb.toFixed(0)} GB VRAM · Comm:{" "}
            {activeMemory.comm_volume_gb_per_step.toFixed(2)} GB/step
          </div>
        </div>

        <span className={`badge ${activeMemory.fits_in_vram ? "badge-ok" : "badge-danger"}`}>
          {activeMemory.fits_in_vram ? (
            <>
              <CheckCircle2 size={12} /> Fits ({activeMemory.headroom_gb.toFixed(1)} GB free)
            </>
          ) : (
            <>
              <AlertTriangle size={12} /> OOM (+{Math.abs(activeMemory.headroom_gb).toFixed(1)} GB over)
            </>
          )}
        </span>
      </div>

      {/* Legend */}
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", marginBottom: 14, fontSize: 11, color: "var(--text-secondary)" }}>
        {SEGMENTS.map((seg) => (
          <span key={seg.key} style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span style={{ width: 10, height: 10, borderRadius: 2, background: seg.color, display: "inline-block" }} />
            {seg.label}
          </span>
        ))}
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span style={{ width: 12, height: 2, background: "#f43f5e", display: "inline-block" }} />
          GPU VRAM Limit ({activeMemory.vram_capacity_gb.toFixed(0)} GB)
        </span>
      </div>

      {/* Stacked bars */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12, position: "relative" }}>
        {comparisons.map((row) => {
          const isCurrent = row.strategy === activeMemory.strategy;
          const vramPct = Math.min(100, (row.vram_capacity_gb / maxScaleGb) * 100);
          return (
            <div
              key={row.strategy}
              style={{
                padding: "8px 10px",
                borderRadius: 8,
                background: isCurrent ? "rgba(34, 211, 238, 0.08)" : "rgba(255,255,255,0.02)",
                border: isCurrent ? "1px solid rgba(34, 211, 238, 0.45)" : "1px solid var(--border)",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 6 }}>
                <span className="mono" style={{ fontWeight: isCurrent ? 700 : 500 }}>
                  {row.strategy} {isCurrent ? "(Active)" : ""}
                </span>
                <span className="mono" style={{ color: row.fits_in_vram ? "#34d399" : "#fb7185" }}>
                  {row.total_gb.toFixed(2)} GB {row.fits_in_vram ? "✓" : "OOM"} ·{" "}
                  <span style={{ color: "var(--text-muted)" }}>
                    comm {row.comm_volume_gb_per_step.toFixed(2)} GB
                  </span>
                </span>
              </div>

              <div
                style={{
                  position: "relative",
                  height: 22,
                  borderRadius: 6,
                  background: "#0b1120",
                  overflow: "hidden",
                  display: "flex",
                }}
              >
                {SEGMENTS.map((seg) => {
                  const val = Number(row[seg.key]);
                  const pct = Math.max(0, (val / maxScaleGb) * 100);
                  if (pct <= 0.15) return null;
                  return (
                    <div
                      key={seg.key}
                      title={`${seg.label}: ${val.toFixed(2)} GB`}
                      style={{
                        width: `${pct}%`,
                        background: seg.color,
                        height: "100%",
                        borderRight: "1px solid rgba(7, 11, 20, 0.4)",
                      }}
                    />
                  );
                })}
                {/* VRAM capacity marker */}
                <div
                  title={`VRAM Limit: ${row.vram_capacity_gb} GB`}
                  style={{
                    position: "absolute",
                    left: `${vramPct}%`,
                    top: 0,
                    bottom: 0,
                    width: 2,
                    background: "#f43f5e",
                    boxShadow: "0 0 8px rgba(244,63,94,0.8)",
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
