import React, { useMemo, useState } from "react";
import { Download } from "lucide-react";
import { postRaw } from "../api";
import type { TraceEvent } from "../types";

interface Props {
  events: TraceEvent[];
  title: string;
  subtitle?: string;
}

const CATEGORY_COLORS: Record<string, string> = {
  forward: "#38bdf8",
  backward: "#a78bfa",
  allreduce: "#f59e0b",
  reduce_scatter: "#22d3ee",
  all_gather: "#10b981",
  all_to_all: "#fb7185",
  optimizer: "#34d399",
  bubble: "#f43f5e",
};

export const TimelineTrace: React.FC<Props> = ({ events, title, subtitle }) => {
  const [hovered, setHovered] = useState<TraceEvent | null>(null);
  const [exporting, setExporting] = useState(false);

  const { ranks, maxEndUs } = useMemo(() => {
    const rankSet = new Set<number>();
    let maxEnd = 1.0;
    for (const ev of events) {
      rankSet.add(ev.rank);
      const end = ev.start_us + ev.duration_us;
      if (end > maxEnd) maxEnd = end;
    }
    return {
      ranks: Array.from(rankSet).sort((a, b) => a - b),
      maxEndUs: maxEnd,
    };
  }, [events]);

  const handleExport = async () => {
    if (events.length === 0) return;
    setExporting(true);
    try {
      const resp = await postRaw("/api/traces/chrome", { events });
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "firefly_perfetto_trace.json";
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      window.alert(`Trace export failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setExporting(false);
    }
  };

  if (events.length === 0) {
    return null;
  }

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">{title}</h3>
          {subtitle && (
            <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
              {subtitle}
            </div>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div style={{ display: "flex", gap: 10, fontSize: 11, color: "var(--text-secondary)" }}>
            {Object.entries(CATEGORY_COLORS)
              .filter(([cat]) => events.some((e) => e.category === cat))
              .map(([cat, col]) => (
                <span key={cat} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                  <span
                    style={{
                      width: 9,
                      height: 9,
                      borderRadius: 2,
                      background: col,
                      display: "inline-block",
                    }}
                  />
                  {cat}
                </span>
              ))}
          </div>

          <button className="btn" onClick={handleExport} disabled={exporting}>
            <Download size={13} />
            {exporting ? "Exporting..." : "Export Perfetto JSON"}
          </button>
        </div>
      </div>

      {/* Hover details bar */}
      <div
        style={{
          minHeight: 28,
          marginBottom: 8,
          padding: "5px 10px",
          borderRadius: 7,
          background: "var(--bg-elevated)",
          border: "1px solid var(--border)",
          fontSize: 11,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          color: "var(--text-secondary)",
        }}
      >
        {hovered ? (
          <>
            <span className="mono" style={{ color: "var(--text-primary)", fontWeight: 600 }}>
              Rank {hovered.rank} [{hovered.stream}] · {hovered.name}
            </span>
            <span className="mono">
              start: {hovered.start_us.toFixed(1)} µs | dur: {hovered.duration_us.toFixed(1)} µs
              {hovered.bytes > 0 ? ` | ${(hovered.bytes / 1024).toFixed(1)} KiB` : ""}
            </span>
          </>
        ) : (
          <span>Hover over any timeline kernel/collective span to inspect microsecond timing.</span>
        )}
      </div>

      {/* Gantt Swimlanes */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        {ranks.map((rank) => {
          const rankEvents = events.filter((e) => e.rank === rank);
          const computeEvents = rankEvents.filter((e) => e.stream !== "comm_tx");
          const commEvents = rankEvents.filter((e) => e.stream === "comm_tx");
          return (
            <div
              key={rank}
              style={{
                display: "grid",
                gridTemplateColumns: "68px 1fr",
                gap: 8,
                alignItems: "center",
              }}
            >
              <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", fontWeight: 600 }}>
                Rank {rank}
              </div>

              <div
                style={{
                  background: "#070b14",
                  border: "1px solid var(--border)",
                  borderRadius: 6,
                  padding: "4px 2px",
                  display: "flex",
                  flexDirection: "column",
                  gap: 3,
                }}
              >
                {/* Compute / Optimizer stream */}
                {computeEvents.length > 0 && (
                  <div style={{ position: "relative", height: 18, width: "100%" }}>
                    {computeEvents.map((ev, idx) => {
                      const leftPct = (ev.start_us / maxEndUs) * 100;
                      const widthPct = Math.max(0.45, (ev.duration_us / maxEndUs) * 100);
                      const bg = CATEGORY_COLORS[ev.category] ?? "#64748b";
                      return (
                        <div
                          key={idx}
                          onMouseEnter={() => setHovered(ev)}
                          style={{
                            position: "absolute",
                            left: `${leftPct}%`,
                            width: `${widthPct}%`,
                            height: "100%",
                            background: bg,
                            opacity: ev.category === "bubble" ? 0.55 : 0.9,
                            borderRadius: 3,
                            border: "1px solid rgba(15,23,42,0.7)",
                            cursor: "pointer",
                          }}
                        />
                      );
                    })}
                  </div>
                )}

                {/* Communication TX stream */}
                {commEvents.length > 0 && (
                  <div style={{ position: "relative", height: 14, width: "100%" }}>
                    {commEvents.map((ev, idx) => {
                      const leftPct = (ev.start_us / maxEndUs) * 100;
                      const widthPct = Math.max(0.45, (ev.duration_us / maxEndUs) * 100);
                      const bg = CATEGORY_COLORS[ev.category] ?? "#f59e0b";
                      return (
                        <div
                          key={idx}
                          onMouseEnter={() => setHovered(ev)}
                          style={{
                            position: "absolute",
                            left: `${leftPct}%`,
                            width: `${widthPct}%`,
                            height: "100%",
                            background: bg,
                            borderRadius: 3,
                            border: "1px solid rgba(15,23,42,0.7)",
                            cursor: "pointer",
                          }}
                        />
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>

      <div
        className="mono"
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 10,
          color: "var(--text-muted)",
          marginTop: 6,
          paddingLeft: 76,
        }}
      >
        <span>0 µs</span>
        <span>{(maxEndUs * 0.25).toFixed(0)} µs</span>
        <span>{(maxEndUs * 0.5).toFixed(0)} µs</span>
        <span>{(maxEndUs * 0.75).toFixed(0)} µs</span>
        <span>{maxEndUs.toFixed(0)} µs</span>
      </div>
    </div>
  );
};
