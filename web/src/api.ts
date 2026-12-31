/** Thin typed client for the Firefly REST API. */

function describeError(detail: unknown, status: number): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg ?? "invalid"}`)
      .join("; ");
  }
  return `Request failed with HTTP ${status}`;
}

async function request(path: string, init?: RequestInit): Promise<Response> {
  const resp = await fetch(path, init);
  if (!resp.ok) {
    let detail: unknown;
    try {
      detail = (await resp.json()).detail;
    } catch {
      detail = undefined;
    }
    throw new Error(describeError(detail, resp.status));
  }
  return resp;
}

export async function getJson<T>(path: string): Promise<T> {
  return (await request(path)).json();
}

export function postRaw(path: string, body: unknown): Promise<Response> {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export async function postJson<T>(path: string, body: unknown): Promise<T> {
  return (await postRaw(path, body)).json();
}
