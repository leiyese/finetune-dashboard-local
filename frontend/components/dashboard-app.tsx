"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";
const MAX_POINTS = 400;
const MAX_LOGS = 1200;

type TabName = "current" | "history";

type DatasetOption = {
  name: string;
  path: string;
};

type MetricPoint = {
  timestamp: string;
  value: number;
  step?: number | null;
};

type MetricsSeries = {
  loss: MetricPoint[];
  grad_norm: MetricPoint[];
  ram_percent: MetricPoint[];
  unified_memory_percent: MetricPoint[];
  gpu_util_percent: MetricPoint[];
  [key: string]: MetricPoint[];
};

type LogEntry = {
  timestamp: string;
  level: "info" | "warning" | "error";
  message: string;
};

type RunDetail = {
  id: number;
  model_name: string;
  dataset_name: string;
  status: string;
  start_time: string;
  end_time?: string | null;
  duration_seconds?: number | null;
  final_loss?: number | null;
  metrics: MetricsSeries;
  logs: LogEntry[];
};

type CurrentRunResponse = {
  is_active: boolean;
  stop_supported: boolean;
  run: RunDetail | null;
  message?: string;
};

type RunSummary = {
  id: number;
  model_name: string;
  dataset_name: string;
  status: string;
  final_loss?: number | null;
  duration_seconds?: number | null;
  start_time: string;
  end_time?: string | null;
  created_at: string;
};

type StreamMetricEvent = {
  run_id: number;
  metric_type: string;
  timestamp: string;
  value: number;
  step?: number | null;
};

type StreamLogEvent = {
  run_id: number;
  timestamp: string;
  level: "info" | "warning" | "error";
  message: string;
};

function trimPoints(points: MetricPoint[]): MetricPoint[] {
  return points.length > MAX_POINTS ? points.slice(-MAX_POINTS) : points;
}

function trimLogs(logs: LogEntry[]): LogEntry[] {
  return logs.length > MAX_LOGS ? logs.slice(-MAX_LOGS) : logs;
}

function formatTimestamp(value?: string | null): string {
  if (!value) {
    return "—";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  return date.toLocaleString();
}

function statusTone(status: string): string {
  switch (status) {
    case "running":
      return "text-emerald-600 dark:text-emerald-400";
    case "stopping":
      return "text-orange-500 dark:text-orange-400";
    case "stopped":
      return "text-orange-600 dark:text-orange-400";
    case "failed":
      return "text-rose-600 dark:text-rose-400";
    case "completed":
      return "text-cyan-600 dark:text-cyan-400";
    default:
      return "text-slate-500 dark:text-slate-400";
  }
}

function safeMetricSeries(metrics?: MetricsSeries): MetricsSeries {
  return {
    loss: metrics?.loss ?? [],
    grad_norm: metrics?.grad_norm ?? [],
    ram_percent: metrics?.ram_percent ?? [],
    unified_memory_percent: metrics?.unified_memory_percent ?? [],
    gpu_util_percent: metrics?.gpu_util_percent ?? [],
  };
}

function toSingleLineData(points: MetricPoint[]) {
  return points.map((point, index) => ({
    tick: point.step ?? index + 1,
    value: point.value,
  }));
}

function toUtilizationData(metrics: MetricsSeries) {
  const ram = metrics.ram_percent;
  const unified = metrics.unified_memory_percent;
  const gpu = metrics.gpu_util_percent;
  const maxLen = Math.max(ram.length, unified.length, gpu.length);
  return Array.from({ length: maxLen }, (_, index) => ({
    tick: index + 1,
    ram: ram[index]?.value ?? null,
    unified: unified[index]?.value ?? null,
    gpu: gpu[index]?.value ?? null,
  }));
}

function latestValue(points: MetricPoint[]): number | null {
  if (!points.length) {
    return null;
  }
  return points[points.length - 1]?.value ?? null;
}

function metricWithFallback(value: number | null, digits = 2): string {
  if (value === null || Number.isNaN(value)) {
    return "—";
  }
  return value.toFixed(digits);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });

  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        message = payload.detail;
      }
    } catch {
      // keep original message
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

function UtilizationBar({
  label,
  value,
  accentClass,
}: {
  label: string;
  value: number | null;
  accentClass: string;
}) {
  const width = `${Math.max(0, Math.min(100, value ?? 0))}%`;
  return (
    <div className="space-y-1 rounded-xl bg-slate-50 p-4 dark:bg-slate-900/50">
      <div className="flex items-center justify-between text-xs font-medium uppercase tracking-wide text-slate-500 dark:text-slate-400">
        <span>{label}</span>
        <span>{metricWithFallback(value)}%</span>
      </div>
      <div className="h-3 rounded-full bg-slate-200 dark:bg-slate-700">
        <div className={`h-3 rounded-full transition-all ${accentClass}`} style={{ width }} />
      </div>
    </div>
  );
}

function ChartCard({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle: string;
  children: React.ReactNode;
}) {
  return (
    <section className="rounded-2xl bg-white p-5 shadow-card dark:bg-slate-900">
      <div className="mb-3">
        <h3 className="text-sm font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">{title}</h3>
        <p className="text-sm text-slate-600 dark:text-slate-300">{subtitle}</p>
      </div>
      <div className="h-64 w-full">{children}</div>
    </section>
  );
}

function RunDashboard({
  run,
  isActive,
  message,
  mode,
  datasets,
  selectedDataset,
  onDatasetChange,
  modelName,
  onModelChange,
  onStart,
  onStop,
  startDisabled,
  stopDisabled,
}: {
  run: RunDetail | null;
  isActive: boolean;
  message?: string;
  mode: "current" | "history";
  datasets: DatasetOption[];
  selectedDataset: string;
  onDatasetChange: (datasetName: string) => void;
  modelName: string;
  onModelChange: (modelName: string) => void;
  onStart: () => void;
  onStop: () => void;
  startDisabled: boolean;
  stopDisabled: boolean;
}) {
  const metrics = safeMetricSeries(run?.metrics);
  const latestRam = latestValue(metrics.ram_percent);
  const latestUnified = latestValue(metrics.unified_memory_percent);
  const latestGpu = latestValue(metrics.gpu_util_percent);
  const latestLoss = latestValue(metrics.loss);

  return (
    <div className="space-y-6">
      <section className="rounded-2xl bg-white p-6 shadow-card dark:bg-slate-900">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              {mode === "current" ? "Current Run" : `Historical Run #${run?.id ?? "—"}`}
            </p>
            <h2 className="text-2xl font-semibold text-slate-900 dark:text-white">
              {run?.model_name ?? modelName}
            </h2>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
              Dataset: <span className="font-medium">{(run?.dataset_name ?? selectedDataset) || "Not selected"}</span>
            </p>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
              Status:{" "}
              <span className={`font-semibold ${statusTone(run?.status ?? (isActive ? "running" : "idle"))}`}>
                {run?.status ?? (isActive ? "running" : "idle")}
              </span>
            </p>
            {message ? <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">{message}</p> : null}
          </div>

          {mode === "current" ? (
            <div className="grid w-full max-w-xl grid-cols-1 gap-3 md:grid-cols-3">
              <select
                value={selectedDataset}
                onChange={(event) => onDatasetChange(event.target.value)}
                className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm outline-none ring-emerald-500 focus:ring dark:border-slate-700 dark:bg-slate-800"
              >
                <option value="">Select dataset…</option>
                {datasets.map((dataset) => (
                  <option key={dataset.name} value={dataset.name}>
                    {dataset.name}
                  </option>
                ))}
              </select>
              <input
                value={modelName}
                onChange={(event) => onModelChange(event.target.value)}
                placeholder="Model name"
                className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm outline-none ring-emerald-500 focus:ring dark:border-slate-700 dark:bg-slate-800"
              />
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={onStart}
                  disabled={startDisabled}
                  className="w-full rounded-xl bg-emerald-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Start
                </button>
                <button
                  type="button"
                  onClick={onStop}
                  disabled={stopDisabled}
                  className="w-full rounded-xl bg-orange-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-orange-500 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  Stop
                </button>
              </div>
            </div>
          ) : null}
        </div>
      </section>

      <section className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <div className="rounded-2xl bg-white p-5 shadow-card dark:bg-slate-900">
          <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">Training Loss</p>
          <p className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">{metricWithFallback(latestLoss, 4)}</p>
        </div>
        <div className="rounded-2xl bg-white p-5 shadow-card dark:bg-slate-900">
          <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">Duration</p>
          <p className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
            {run?.duration_seconds ? `${run.duration_seconds.toFixed(1)}s` : "—"}
          </p>
        </div>
        <div className="rounded-2xl bg-white p-5 shadow-card dark:bg-slate-900">
          <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">Start</p>
          <p className="mt-2 text-sm font-medium text-slate-800 dark:text-slate-100">{formatTimestamp(run?.start_time)}</p>
        </div>
        <div className="rounded-2xl bg-white p-5 shadow-card dark:bg-slate-900">
          <p className="text-xs uppercase tracking-wide text-slate-500 dark:text-slate-400">End</p>
          <p className="mt-2 text-sm font-medium text-slate-800 dark:text-slate-100">{formatTimestamp(run?.end_time)}</p>
        </div>
      </section>

      <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <UtilizationBar label="GPU Utilization (mock)" value={latestGpu} accentClass="bg-orange-500" />
        <UtilizationBar label="RAM Utilization" value={latestRam} accentClass="bg-emerald-500" />
        <UtilizationBar
          label="Unified Memory Utilization"
          value={latestUnified}
          accentClass="bg-gradient-to-r from-emerald-500 to-orange-500"
        />
      </section>

      <section className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <ChartCard title="Training Loss" subtitle="Real-time loss curve from trainer output">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={toSingleLineData(metrics.loss)}>
              <CartesianGrid strokeDasharray="3 3" stroke="#33415540" />
              <XAxis dataKey="tick" />
              <YAxis domain={["dataMin - 0.02", "dataMax + 0.02"]} />
              <Tooltip />
              <Line type="monotone" dataKey="value" stroke="#10b981" dot={false} strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>

        <ChartCard title="Gradient Norm" subtitle="Real-time gradient norm curve">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={toSingleLineData(metrics.grad_norm)}>
              <CartesianGrid strokeDasharray="3 3" stroke="#33415540" />
              <XAxis dataKey="tick" />
              <YAxis domain={["dataMin - 0.02", "dataMax + 0.02"]} />
              <Tooltip />
              <Line type="monotone" dataKey="value" stroke="#f97316" dot={false} strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </ChartCard>
      </section>

      <ChartCard title="System Utilization" subtitle="RAM / Unified Memory / GPU utilization over time">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={toUtilizationData(metrics)}>
            <CartesianGrid strokeDasharray="3 3" stroke="#33415540" />
            <XAxis dataKey="tick" />
            <YAxis domain={[0, 100]} />
            <Tooltip />
            <Legend />
            <Line name="RAM %" type="monotone" dataKey="ram" stroke="#10b981" dot={false} strokeWidth={2} />
            <Line
              name="Unified Memory %"
              type="monotone"
              dataKey="unified"
              stroke="#22d3ee"
              dot={false}
              strokeWidth={2}
            />
            <Line name="GPU %" type="monotone" dataKey="gpu" stroke="#f97316" dot={false} strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </ChartCard>

      <section className="rounded-2xl bg-white p-5 shadow-card dark:bg-slate-900">
        <h3 className="text-sm font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">Logs</h3>
        <div className="mt-3 h-72 overflow-y-auto rounded-xl bg-slate-950 p-4 font-mono text-xs text-emerald-300">
          {run?.logs?.length ? (
            run.logs.map((log, index) => (
              <div key={`${log.timestamp}-${index}`} className="pb-1">
                <span className="text-cyan-300">[{new Date(log.timestamp).toLocaleTimeString()}]</span>{" "}
                <span className="uppercase text-slate-400">{log.level}</span>{" "}
                <span>{log.message}</span>
              </div>
            ))
          ) : (
            <p className="text-slate-400">No logs yet.</p>
          )}
        </div>
      </section>
    </div>
  );
}

export default function DashboardApp() {
  const [tab, setTab] = useState<TabName>("current");
  const [datasets, setDatasets] = useState<DatasetOption[]>([]);
  const [selectedDataset, setSelectedDataset] = useState("");
  const [modelName, setModelName] = useState("mlx-community/Llama-3.2-3B-Instruct");
  const [currentRun, setCurrentRun] = useState<RunDetail | null>(null);
  const [currentActive, setCurrentActive] = useState(false);
  const [currentMessage, setCurrentMessage] = useState<string | undefined>(undefined);
  const [historyRows, setHistoryRows] = useState<RunSummary[]>([]);
  const [selectedHistoryRun, setSelectedHistoryRun] = useState<RunDetail | null>(null);
  const [isLoadingCurrent, setIsLoadingCurrent] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const [startPending, setStartPending] = useState(false);
  const [stopPending, setStopPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDatasets = useCallback(async () => {
    const items = await requestJson<DatasetOption[]>("/api/datasets");
    setDatasets(items);
    if (!selectedDataset && items.length) {
      setSelectedDataset(items[0].name);
    }
  }, [selectedDataset]);

  const loadCurrentRun = useCallback(async () => {
    setIsLoadingCurrent(true);
    try {
      const payload = await requestJson<CurrentRunResponse>("/api/run/current");
      setCurrentRun(payload.run);
      setCurrentActive(payload.is_active);
      setCurrentMessage(payload.message);
    } finally {
      setIsLoadingCurrent(false);
    }
  }, []);

  const loadHistory = useCallback(async () => {
    setIsLoadingHistory(true);
    try {
      const rows = await requestJson<RunSummary[]>("/api/runs");
      setHistoryRows(rows);
    } finally {
      setIsLoadingHistory(false);
    }
  }, []);

  const loadHistoryRunDetail = useCallback(async (runId: number) => {
    const detail = await requestJson<RunDetail>(`/api/runs/${runId}`);
    setSelectedHistoryRun(detail);
  }, []);

  useEffect(() => {
    Promise.all([loadDatasets(), loadCurrentRun(), loadHistory()]).catch((caughtError: unknown) => {
      setError(caughtError instanceof Error ? caughtError.message : "Failed to initialize dashboard.");
    });
  }, [loadCurrentRun, loadDatasets, loadHistory]);

  useEffect(() => {
    const intervalId = window.setInterval(() => {
      loadCurrentRun().catch(() => undefined);
    }, 5000);
    return () => {
      window.clearInterval(intervalId);
    };
  }, [loadCurrentRun]);

  useEffect(() => {
    const eventSource = new EventSource(`${API_BASE}/api/run/stream`);

    const onState = (event: MessageEvent<string>) => {
      try {
        const payload = JSON.parse(event.data) as CurrentRunResponse;
        setCurrentRun(payload.run);
        setCurrentActive(payload.is_active);
        setCurrentMessage(payload.message);
        if (!payload.is_active) {
          loadHistory().catch(() => undefined);
        }
      } catch {
        // no-op
      }
    };

    const onLog = (event: MessageEvent<string>) => {
      try {
        const payload = JSON.parse(event.data) as StreamLogEvent;
        setCurrentRun((previous) => {
          if (!previous || previous.id !== payload.run_id) {
            return previous;
          }
          return {
            ...previous,
            logs: trimLogs([...previous.logs, payload]),
          };
        });
      } catch {
        // no-op
      }
    };

    const onMetric = (event: MessageEvent<string>) => {
      try {
        const payload = JSON.parse(event.data) as StreamMetricEvent;
        setCurrentRun((previous) => {
          if (!previous || previous.id !== payload.run_id) {
            return previous;
          }
          const existingSeries = previous.metrics[payload.metric_type] ?? [];
          const updatedSeries = trimPoints([
            ...existingSeries,
            {
              timestamp: payload.timestamp,
              value: payload.value,
              step: payload.step ?? null,
            },
          ]);

          return {
            ...previous,
            metrics: {
              ...previous.metrics,
              [payload.metric_type]: updatedSeries,
            },
          };
        });
      } catch {
        // no-op
      }
    };

    eventSource.addEventListener("state", onState as EventListener);
    eventSource.addEventListener("log", onLog as EventListener);
    eventSource.addEventListener("metric", onMetric as EventListener);
    eventSource.addEventListener("system", onMetric as EventListener);
    eventSource.onerror = () => {
      // EventSource handles reconnection automatically.
    };

    return () => {
      eventSource.close();
    };
  }, [loadHistory]);

  const handleStart = useCallback(async () => {
    if (!selectedDataset) {
      setError("Please select a dataset before starting.");
      return;
    }
    setError(null);
    setStartPending(true);
    try {
      const payload = await requestJson<CurrentRunResponse>("/api/run/start", {
        method: "POST",
        body: JSON.stringify({
          dataset_name: selectedDataset,
          model_name: modelName,
        }),
      });
      setCurrentRun(payload.run);
      setCurrentActive(payload.is_active);
      setCurrentMessage(payload.message);
      setTab("current");
      await loadHistory();
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : "Failed to start run.");
    } finally {
      setStartPending(false);
    }
  }, [loadHistory, modelName, selectedDataset]);

  const handleStop = useCallback(async () => {
    setError(null);
    setStopPending(true);
    try {
      const payload = await requestJson<CurrentRunResponse>("/api/run/stop", { method: "POST" });
      setCurrentRun(payload.run);
      setCurrentActive(payload.is_active);
      setCurrentMessage(payload.message);
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : "Failed to stop run.");
    } finally {
      setStopPending(false);
    }
  }, []);

  const selectedHistoryId = selectedHistoryRun?.id ?? null;
  const canStart = !startPending && !currentActive && selectedDataset.length > 0;
  const canStop = !stopPending && currentActive;
  const activeStatusLabel = useMemo(() => {
    if (currentActive) {
      return "RUNNING";
    }
    if (currentRun?.status) {
      return currentRun.status.toUpperCase();
    }
    return "IDLE";
  }, [currentActive, currentRun?.status]);

  return (
    <main className="min-h-screen">
      <div className="mx-auto max-w-7xl space-y-6 px-4 py-6 md:px-8 md:py-8">
        <header className="rounded-2xl bg-white p-6 shadow-card dark:bg-slate-900">
          <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
            <div>
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Fine-Tune Control Plane
              </p>
              <h1 className="text-2xl font-bold text-slate-900 dark:text-white">Local LLM Dashboard</h1>
              <p className="mt-1 text-sm text-slate-600 dark:text-slate-300">
                FastAPI + Next.js App Router with SQLite history and SSE streaming.
              </p>
            </div>
            <div className="inline-flex items-center gap-2 rounded-full border border-slate-200 px-4 py-2 text-xs font-semibold uppercase tracking-wide dark:border-slate-700">
              <span
                className={`h-2.5 w-2.5 rounded-full ${currentActive ? "bg-emerald-500" : "bg-slate-400 dark:bg-slate-500"}`}
              />
              {activeStatusLabel}
            </div>
          </div>
        </header>

        <section className="inline-flex rounded-xl bg-slate-200 p-1 text-sm dark:bg-slate-800">
          <button
            type="button"
            className={`rounded-lg px-4 py-2 font-semibold transition ${
              tab === "current" ? "bg-white text-slate-900 shadow dark:bg-slate-700 dark:text-white" : "text-slate-600 dark:text-slate-300"
            }`}
            onClick={() => setTab("current")}
          >
            Current Run
          </button>
          <button
            type="button"
            className={`rounded-lg px-4 py-2 font-semibold transition ${
              tab === "history" ? "bg-white text-slate-900 shadow dark:bg-slate-700 dark:text-white" : "text-slate-600 dark:text-slate-300"
            }`}
            onClick={() => setTab("history")}
          >
            History
          </button>
        </section>

        {error ? (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700 dark:border-rose-500/40 dark:bg-rose-950/40 dark:text-rose-300">
            {error}
          </div>
        ) : null}

        {tab === "current" ? (
          <RunDashboard
            run={currentRun}
            isActive={currentActive}
            message={currentMessage ?? (isLoadingCurrent ? "Loading current run..." : undefined)}
            mode="current"
            datasets={datasets}
            selectedDataset={selectedDataset}
            onDatasetChange={setSelectedDataset}
            modelName={modelName}
            onModelChange={setModelName}
            onStart={handleStart}
            onStop={handleStop}
            startDisabled={!canStart}
            stopDisabled={!canStop}
          />
        ) : (
          <div className="space-y-6">
            <section className="rounded-2xl bg-white p-5 shadow-card dark:bg-slate-900">
              <h2 className="text-lg font-semibold text-slate-900 dark:text-white">Past Runs</h2>
              <div className="mt-4 overflow-x-auto">
                <table className="min-w-full border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-slate-200 text-xs uppercase tracking-wide text-slate-500 dark:border-slate-700 dark:text-slate-400">
                      <th className="px-3 py-2">Run</th>
                      <th className="px-3 py-2">Model</th>
                      <th className="px-3 py-2">Dataset</th>
                      <th className="px-3 py-2">Status</th>
                      <th className="px-3 py-2">Final Loss</th>
                      <th className="px-3 py-2">Duration</th>
                      <th className="px-3 py-2">Started</th>
                    </tr>
                  </thead>
                  <tbody>
                    {historyRows.map((row) => (
                      <tr
                        key={row.id}
                        onClick={() => {
                          loadHistoryRunDetail(row.id).catch((caughtError: unknown) => {
                            setError(caughtError instanceof Error ? caughtError.message : "Failed to load run detail.");
                          });
                        }}
                        className={`cursor-pointer border-b border-slate-100 transition hover:bg-slate-50 dark:border-slate-800 dark:hover:bg-slate-800/50 ${
                          selectedHistoryId === row.id ? "bg-slate-100 dark:bg-slate-800/70" : ""
                        }`}
                      >
                        <td className="px-3 py-2 font-medium">#{row.id}</td>
                        <td className="px-3 py-2">{row.model_name}</td>
                        <td className="px-3 py-2">{row.dataset_name}</td>
                        <td className={`px-3 py-2 font-semibold ${statusTone(row.status)}`}>{row.status}</td>
                        <td className="px-3 py-2">{row.final_loss?.toFixed(4) ?? "—"}</td>
                        <td className="px-3 py-2">{row.duration_seconds ? `${row.duration_seconds.toFixed(1)}s` : "—"}</td>
                        <td className="px-3 py-2">{formatTimestamp(row.start_time)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {isLoadingHistory ? <p className="mt-3 text-sm text-slate-500 dark:text-slate-400">Refreshing history…</p> : null}
            </section>

            <RunDashboard
              run={selectedHistoryRun}
              isActive={false}
              mode="history"
              datasets={datasets}
              selectedDataset={selectedDataset}
              onDatasetChange={setSelectedDataset}
              modelName={modelName}
              onModelChange={setModelName}
              onStart={handleStart}
              onStop={handleStop}
              startDisabled
              stopDisabled
            />
          </div>
        )}
      </div>
    </main>
  );
}
