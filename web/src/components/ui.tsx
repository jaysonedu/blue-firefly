import React from "react";

export const Kpi: React.FC<{ label: string; value: React.ReactNode; sub?: React.ReactNode; color?: string }> = ({
  label,
  value,
  sub,
  color,
}) => (
  <div className="kpi-card">
    <div className="kpi-label">{label}</div>
    <div className="kpi-value" style={color ? { color } : undefined}>{value}</div>
    {sub !== undefined && <div className="kpi-sub">{sub}</div>}
  </div>
);

export const Card: React.FC<{ title: React.ReactNode; subtitle?: React.ReactNode; action?: React.ReactNode; children: React.ReactNode }> = ({
  title,
  subtitle,
  action,
  children,
}) => (
  <div className="card">
    <div className="card-header">
      <div>
        <h3 className="card-title">{title}</h3>
        {subtitle && <div className="card-subtitle">{subtitle}</div>}
      </div>
      {action}
    </div>
    {children}
  </div>
);

export const Field: React.FC<{ label: string; value?: React.ReactNode; children: React.ReactNode }> = ({ label, value, children }) => (
  <label className="field-group">
    <span className="field-label">
      <span>{label}</span>
      {value !== undefined && <span className="mono">{value}</span>}
    </span>
    {children}
  </label>
);

export const ErrorNote: React.FC<{ message: string | null }> = ({ message }) =>
  message ? (
    <div className="card error-note" role="alert">
      <strong>Error:</strong> {message}
    </div>
  ) : null;

export const fmt = (n: number, digits = 0) =>
  n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export function fmtUsd(n: number): string {
  if (n >= 1e6) return `$${fmt(n / 1e6, 2)}M`;
  if (n >= 1e4) return `$${fmt(n / 1e3, 1)}k`;
  return `$${fmt(n, n < 10 ? 2 : 0)}`;
}

export function fmtCompact(n: number): string {
  if (n >= 1e6) return `${fmt(n / 1e6, 2)}M`;
  if (n >= 1e4) return `${fmt(n / 1e3, 1)}k`;
  return fmt(n);
}

export function fmtHours(h: number): string {
  if (h < 1) return `${fmt(h * 60)} min`;
  if (h < 72) return `${fmt(h, 1)} h`;
  return `${fmt(h / 24, 1)} days`;
}
