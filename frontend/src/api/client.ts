// Fetch wrapper. Reads bearer token + API base URL from localStorage,
// falling back to the Vite build-time VITE_API_BASE_URL env var. Throws
// `UnauthorizedError` on 401 so callers can clear auth + redirect to /settings.

import type {
  AskRequest,
  AskResponse,
  ConversationListItem,
  ConversationView,
  TurnResponse,
} from "./types";

export const LS_BEARER = "graphrag.bearer";
export const LS_API_BASE = "graphrag.apiBase";
export const LS_INGEST_BASE = "graphrag.ingestionBase";

const BUILD_DEFAULT =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ||
  "http://localhost:8000";
const INGEST_DEFAULT =
  (import.meta.env.VITE_INGESTION_BASE_URL as string | undefined) ||
  "http://localhost:8100";

export class UnauthorizedError extends Error {
  constructor() {
    super("unauthorized");
    this.name = "UnauthorizedError";
  }
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public body: string,
  ) {
    super(`API ${status}: ${body.slice(0, 200)}`);
    this.name = "ApiError";
  }
}

export function getApiBase(): string {
  return localStorage.getItem(LS_API_BASE) || BUILD_DEFAULT;
}

export function getIngestionBase(): string {
  return localStorage.getItem(LS_INGEST_BASE) || INGEST_DEFAULT;
}

export function getBearer(): string {
  return localStorage.getItem(LS_BEARER) || "";
}

export function clearAuth(): void {
  localStorage.removeItem(LS_BEARER);
}

/** The server's own sentence for a refused request ({"detail": ...}), else its text. */
export function errorText(e: unknown): string {
  if (e instanceof UnauthorizedError) return "The token was refused. Check it in Settings.";
  if (e instanceof ApiError) {
    try {
      const d = JSON.parse(e.body).detail;
      if (typeof d === "string") return d;
      if (d && typeof d === "object" && typeof d.message === "string") return d.message;
      if (Array.isArray(d)) return d.map((x) => x.msg ?? String(x)).join("; ");
    } catch {
      /* not JSON */
    }
    return e.body.slice(0, 500) || `Error ${e.status}`;
  }
  if (e instanceof TypeError) return "The server cannot be reached. Is it running, and is its address right in Settings?";
  return (e as Error)?.message ?? String(e);
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  baseUrl?: string,
): Promise<T> {
  const base = (baseUrl ?? getApiBase()).replace(/\/$/, "");
  const bearer = getBearer();
  const headers: Record<string, string> = {
    ...(init.headers as Record<string, string> | undefined),
  };
  if (bearer) headers["Authorization"] = `Bearer ${bearer}`;
  if (init.body && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }

  const resp = await fetch(`${base}${path}`, { ...init, headers });
  if (resp.status === 401) {
    throw new UnauthorizedError();
  }
  if (!resp.ok) {
    throw new ApiError(resp.status, await resp.text());
  }
  if (resp.status === 204) return undefined as T;
  return (await resp.json()) as T;
}

// ---- API surface used by the UI ------------------------------------------

export interface SettingInfo {
  key: string;
  group: string;
  kind: "text" | "email" | "choice" | "integer" | "number" | "boolean" | "ontology" | "fractions" | "limits";
  label: string;
  help: string;
  options: (string | number)[];
  min: number | null;
  max: number | null;
  default: unknown;
  value: unknown;
  changed: boolean;
  section: string;
}

export interface SettingsAnswer {
  settings: SettingInfo[];
  note: string;
  deployment?: "local" | "render";
}

export const api = {
  health: () => request<{ status: string; database?: string; stack?: string }>("/health"),

  /** 401 with a wrong token; the deployment tells the UI whether INGESTION exists. */
  authCheck: (bearer?: string, base?: string) =>
    request<{ ok: boolean; deployment: "local" | "render"; missing_keys?: string[] }>(
      "/auth/check",
      bearer === undefined ? {} : { headers: { Authorization: `Bearer ${bearer}` } },
      base,
    ),

  chatSettings: () => request<SettingsAnswer>("/settings"),
  saveChatSettings: (values: Record<string, unknown>) =>
    request<SettingsAnswer>("/settings", { method: "PUT", body: JSON.stringify({ values }) }),

  ask: (body: AskRequest) =>
    request<AskResponse>("/qa", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  startConversation: (title?: string | null) =>
    request<{ iri: string; id: string; title: string | null }>(
      "/conversations",
      {
        method: "POST",
        body: JSON.stringify({ title: title ?? null }),
      },
    ),

  conversationTurn: (
    iri: string,
    body: {
      question: string;
      mode?: string;
      max_cost_usd?: number;
      use_structured_data?: boolean | null;
    },
  ) =>
    request<TurnResponse>(
      `/conversations/${encodeURIComponent(iri)}/turns`,
      {
        method: "POST",
        body: JSON.stringify(body),
      },
    ),

  listConversations: (limit = 50, offset = 0) =>
    request<ConversationListItem[]>(
      `/conversations?limit=${limit}&offset=${offset}`,
    ),

  getConversation: (iri: string) =>
    request<ConversationView>(
      `/conversations/${encodeURIComponent(iri)}`,
    ),
};

// ---- INGESTION (local installs only) --------------------------------------

function ingest<T>(path: string, init: RequestInit = {}): Promise<T> {
  return request<T>(path, init, getIngestionBase());
}

const post = (body?: unknown): RequestInit => ({
  method: "POST",
  body: JSON.stringify(body ?? {}),
});

export const ingestion = {
  health: (base?: string) =>
    request<{ status: string; service: string; stack?: string }>("/health", {}, base ?? getIngestionBase()),
  info: () => ingest<import("./ingestTypes").Info>("/info"),
  folders: (root: "documents" | "tables" | "uploads", path: string) =>
    ingest<import("./ingestTypes").FolderListing>(
      `/folders?root=${root}&path=${encodeURIComponent(path)}`,
    ),
  ontologies: () => ingest<{ name: string; sha256: string }[]>("/ontologies"),
  prebuilt: () => ingest<import("./ingestTypes").Prebuilt[]>("/prebuilt"),
  settings: () => ingest<SettingsAnswer>("/settings"),
  saveSettings: (values: Record<string, unknown>) =>
    ingest<SettingsAnswer>("/settings", { method: "PUT", body: JSON.stringify({ values }) }),
  plan: (o: import("./ingestTypes").RunOptions) =>
    ingest<import("./ingestTypes").PlanAnswer>("/plan", post(o)),
  start: (o: import("./ingestTypes").StartRequest) => ingest<{ run: string }>("/runs", post(o)),
  runs: () => ingest<import("./ingestTypes").RunRow[]>("/runs"),
  run: (id: string) => ingest<import("./ingestTypes").RunDetail>(`/runs/${id}`),
  server: () => ingest<import("./ingestTypes").ServerState>("/server"),
  publish: (id: string, body: { dry_run: boolean; replace_in_place: boolean; private_confirmed: boolean }) =>
    ingest<import("./ingestTypes").PublishAnswer>(`/runs/${id}/publish`, post(body)),
  serverRollback: () => ingest<{ output: string }>("/server/rollback", post({})),
  serverCheck: () => ingest<import("./ingestTypes").ServerCheck>("/server/check"),
  prepareServer: () =>
    ingest<import("./ingestTypes").ServerCheck & { output: string }>("/server/prepare", post({ confirmed: true })),
  act: (id: string, action: string, body?: Record<string, unknown>) =>
    ingest<{ output?: string; started?: boolean }>(`/runs/${id}/${action}`, post(body)),
  ontology: (id: string, q: string, newOnly: boolean, offset = 0, limit = 200) =>
    ingest<import("./ingestTypes").OntologyPage>(
      `/runs/${id}/ontology?q=${encodeURIComponent(q)}&new_only=${newOnly}&offset=${offset}&limit=${limit}`,
    ),
  editOntology: (id: string, edits: import("./ingestTypes").Edit[]) =>
    ingest<{ folder: string; changes: string[] }>(`/runs/${id}/ontology/edits`, post({ edits })),
  owlAddress: (id: string) => `${getIngestionBase().replace(/\/$/, "")}/runs/${id}/ontology/merged.owl`,
  additionsAddress: (id: string) => `${getIngestionBase().replace(/\/$/, "")}/runs/${id}/prebuilt/additions.owl`,
  uploadOwl: (id: string, file: File) =>
    ingest<{ changes: string[]; unsupported: string[] }>(`/runs/${id}/ontology/merged.owl`, {
      method: "PUT",
      body: file,
      headers: { "Content-Type": "application/rdf+xml" },
    }),
  uploads: () => ingest<import("./ingestTypes").UploadsAnswer>("/uploads"),
  upload: (folder: string, file: File) =>
    ingest<{ folder: string; name: string; size: number }>(
      `/uploads/${encodeURIComponent(folder)}/${encodeURIComponent(file.name)}`,
      { method: "PUT", body: file, headers: { "Content-Type": "application/octet-stream" } },
    ),
  deleteUpload: (folder: string, name?: string) =>
    ingest<{ deleted: string }>(
      `/uploads/${encodeURIComponent(folder)}${name ? `/${encodeURIComponent(name)}` : ""}`,
      { method: "DELETE" },
    ),
  documents: () => ingest<import("./ingestTypes").DocumentsAnswer>("/documents"),
  deleteDocument: (iri: string, hard: boolean) =>
    ingest<{ output: string }>(`/documents/${encodeURIComponent(iri)}?hard=${hard}`, { method: "DELETE" }),
  tables: () => ingest<{ tables: import("./ingestTypes").TableRow[] }>("/tables"),
  tableMetadataText: async (name: string) => {
    const r = await fetch(`${getIngestionBase().replace(/\/$/, "")}/tables/${encodeURIComponent(name)}/metadata`, {
      headers: { Authorization: `Bearer ${getBearer()}` },
    });
    if (r.status === 401) throw new UnauthorizedError();
    if (!r.ok) throw new ApiError(r.status, await r.text());
    return r.text();
  },
  tableImpact: (name: string) => ingest<import("./ingestTypes").TableImpact>(`/tables/${encodeURIComponent(name)}/impact`),
  deleteTable: (name: string) => ingest<{ name: string }>(`/tables/${encodeURIComponent(name)}`, { method: "DELETE" }),
  documentImpact: (iri: string, hard: boolean) =>
    ingest<import("./ingestTypes").DeletionImpact>(`/documents/${encodeURIComponent(iri)}/impact?hard=${hard}`),
  restoreDocument: (iri: string) =>
    ingest<{ title: string; action: string }>(`/documents/${encodeURIComponent(iri)}/restore`, post()),
  testsets: () =>
    ingest<{ root: string; testsets: import("./ingestTypes").TestsetRow[]; skipped?: { path: string; reason: string }[] }>(
      "/testsets",
    ),
  presets: () => ingest<import("./ingestTypes").PresetsAnswer>("/presets"),
  keys: () => ingest<import("./ingestTypes").KeysAnswer>("/keys"),
  checkKeys: () => ingest<import("./ingestTypes").KeysAnswer>("/keys/check", post()),
  review: (id: string) =>
    ingest<import("./ingestTypes").SubsetReview | import("./ingestTypes").TestReview>(`/runs/${id}/review`),
  prebuiltReview: (id: string) => ingest<import("./ingestTypes").PrebuiltReview>(`/runs/${id}/review`),
  evaluation: (id: string) => ingest<import("./ingestTypes").Evaluation>(`/runs/${id}/evaluation`),
  tableMetadata: (id: string) =>
    ingest<{ folder: string; files: { name: string; table: string; changed: boolean; text: string }[] }>(
      `/runs/${id}/table-metadata`,
    ),
  saveTableMetadata: (id: string, name: string, text: string) =>
    ingest<{ name: string; size: number }>(`/runs/${id}/table-metadata/${encodeURIComponent(name)}`, {
      method: "PUT",
      body: JSON.stringify({ text }),
    }),
};

/** Downloads a file that needs the token (a plain link cannot send it). */
export async function downloadWithToken(url: string, filename: string): Promise<void> {
  const resp = await fetch(url, { headers: { Authorization: `Bearer ${getBearer()}` } });
  if (resp.status === 401) throw new UnauthorizedError();
  if (!resp.ok) throw new ApiError(resp.status, await resp.text());
  const blob = await resp.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}
