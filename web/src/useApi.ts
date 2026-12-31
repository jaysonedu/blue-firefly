import { useEffect, useState } from "react";
import { getJson, postJson } from "./api";
import type { ModelPreset } from "./types";

/** POSTs `body` whenever it changes, debounced, ignoring stale responses. */
export function usePost<T>(path: string, body: unknown, delayMs = 250) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const key = JSON.stringify(body);

  useEffect(() => {
    let stale = false;
    setLoading(true);
    const timer = setTimeout(() => {
      postJson<T>(path, JSON.parse(key))
        .then((res) => {
          if (stale) return;
          setData(res);
          setError(null);
        })
        .catch((err: Error) => !stale && setError(err.message))
        .finally(() => !stale && setLoading(false));
    }, delayMs);
    return () => {
      stale = true;
      clearTimeout(timer);
    };
  }, [path, key, delayMs]);

  return { data, error, loading };
}

export function useModels(): ModelPreset[] {
  const [models, setModels] = useState<ModelPreset[]>([]);
  useEffect(() => {
    getJson<ModelPreset[]>("/api/models").then(setModels).catch(() => {});
  }, []);
  return models;
}
