import React, { useCallback, useEffect, useState } from "react";
import { Activity, RefreshCw } from "lucide-react";
import { getJson } from "../api";
import { Card, ErrorNote, Kpi, fmt } from "./ui";

interface OpsRequestRow {
  method: string;
  path: string;
  status: number;
  count: number;
}

interface OpsLatencyRow {
  path: string;
  count: number;
  avg_ms: number;
}

interface OpsSnapshot {
  status: string;
  health: string;
  cpp_core_loaded: boolean;
  cuda_compiled: boolean;
  torch_cuda_available: boolean;
  torch_version?: string;
  version: string;
  uptime_seconds: number;
  rss_bytes?: number | null;
  requests: OpsRequestRow[];
  latency: OpsLatencyRow[];
}

export const OpsPanel: React.FC = () => {
  const [data, setData] = useState<OpsSnapshot | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(() => {
    setLoading(true);
    getJson<OpsSnapshot>("/api/ops")
      .then((snapshot) => {
        setData(snapshot);
        setError(null);
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [refresh]);

  const requestTotal = data?.requests.reduce((sum, row) => sum + row.count, 0) ?? 0;
  const healthLatency = data?.latency.find((row) => row.path === "/api/health");

  return (
    <>
      <Card
        title={<><Activity size={16} color="var(--cyan)" /> Operations</>}
        subtitle="Live liveness, readiness, and in-process HTTP counters from this API process."
        action={
          <button className="btn btn-amber" onClick={refresh} disabled={loading}>
            <RefreshCw size={13} />
            {loading ? "Refreshing..." : "Refresh"}
          </button>
        }
      >
        <ErrorNote message={error} />
        {data && (
          <div className="kpi-grid">
            <Kpi label="Health" value={data.health.toUpperCase()} sub={`firefly ${data.version} · up ${fmt(data.uptime_seconds, 0)}s`} color="var(--emerald)" />
            <Kpi
              label="Ready"
              value={data.status === "ready" ? "READY" : "NOT READY"}
              sub={data.cpp_core_loaded ? "C++ core loaded" : "C++ core missing"}
              color={data.status === "ready" ? "var(--emerald)" : "var(--rose)"}
            />
            <Kpi
              label="Requests"
              value={fmt(requestTotal)}
              sub={data.rss_bytes ? `${fmt(data.rss_bytes / (1024 * 1024), 1)} MiB RSS` : `${data.requests.length} method/path/status rows`}
            />
            <Kpi
              label="/api/health avg"
              value={healthLatency ? `${fmt(healthLatency.avg_ms, 2)} ms` : "—"}
              sub={data.torch_version ? `PyTorch ${data.torch_version}` : "waiting for samples"}
              color="var(--cyan)"
            />
          </div>
        )}
      </Card>

      {data && (
        <div className="grid-2">
          <Card title="Request counters" subtitle="Completed HTTP requests by method, path, and status.">
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Method</th><th>Path</th><th>Status</th><th>Count</th>
                  </tr>
                </thead>
                <tbody>
                  {data.requests.length === 0 && (
                    <tr><td colSpan={4}>No completed requests yet.</td></tr>
                  )}
                  {data.requests.map((row) => (
                    <tr key={`${row.method}-${row.path}-${row.status}`}>
                      <td className="mono">{row.method}</td>
                      <td className="mono">{row.path}</td>
                      <td className="mono">{row.status}</td>
                      <td className="mono">{fmt(row.count)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
          <Card title="Mean latency" subtitle="Average request duration by path since process start.">
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Path</th><th>Samples</th><th>Average</th>
                  </tr>
                </thead>
                <tbody>
                  {data.latency.map((row) => (
                    <tr key={row.path}>
                      <td className="mono">{row.path}</td>
                      <td className="mono">{fmt(row.count)}</td>
                      <td className="mono">{fmt(row.avg_ms, 2)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      )}
    </>
  );
};
