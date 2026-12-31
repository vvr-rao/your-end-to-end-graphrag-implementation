import { useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, RotateCcw, X, XCircle } from "lucide-react";
import {
  ApiError,
  LS_API_BASE,
  LS_BEARER,
  LS_INGEST_BASE,
  api,
  errorText,
  getApiBase,
  getBearer,
  getIngestionBase,
  ingestion,
  type SettingInfo,
  type SettingsAnswer,
} from "../api/client";
import { CONNECTION_CHANGED, useDeployment } from "../lib/deployment";
import { KeysPanel } from "./PresetKeys";
import { ServerPanel } from "./ServerPanel";

type Tab = "connection" | "chat" | "ingestion";

/** The Settings popup, opened from the header.
 * Connection (token and server addresses) stays in this browser. Profile and
 * CHAT settings are stored next to the saved conversations; ingestion settings
 * in the control database (local installs only). API keys are never here: they
 * stay in .env. */
export function SettingsDialog({ onClose }: { onClose: () => void }) {
  const deployment = useDeployment();
  const [tab, setTab] = useState<Tab>(getBearer() ? "chat" : "connection");
  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [onClose]);
  const tabs: [Tab, string][] = [
    ["connection", "Connection"],
    ["chat", "Profile and CHAT"],
    ...(deployment.ingestion ? ([["ingestion", "Ingestion"]] as [Tab, string][]) : []),
  ];
  return (
    <div
      className="fixed inset-0 z-50 bg-black/30 flex items-start justify-center p-4 overflow-y-auto"
      role="dialog"
      aria-modal="true"
      aria-label="Settings"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <div className="w-full max-w-2xl bg-white rounded-lg shadow-xl border border-stone-200 mt-8">
        <header className="flex items-center px-5 py-3 border-b border-stone-200">
          <h2 className="text-lg font-semibold">Settings</h2>
          <button onClick={onClose} className="ml-auto p-1 rounded hover:bg-stone-100" aria-label="Close">
            <X className="h-5 w-5" />
          </button>
        </header>
        <nav className="flex gap-1 px-5 pt-3">
          {tabs.map(([id, label]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              className={`px-3 py-1.5 rounded text-sm ${tab === id ? "bg-stone-200 text-stone-900" : "text-stone-500 hover:bg-stone-100"}`}
            >
              {label}
            </button>
          ))}
        </nav>
        <div className="p-5">
          {tab === "connection" && <Connection />}
          {tab === "chat" && <ChatSettings render={deployment.kind === "render"} />}
          {tab === "ingestion" && deployment.ingestion && <IngestionSettings />}
        </div>
      </div>
    </div>
  );
}

function Connection() {
  const client = useQueryClient();
  const [bearer, setBearer] = useState(getBearer());
  const [apiBase, setApiBase] = useState(getApiBase());
  const [ingestBase, setIngestBase] = useState(getIngestionBase());
  const [status, setStatus] = useState<{ ok: boolean; message: string }[]>([]);

  const save = async () => {
    const put = (k: string, v: string) => (v.trim() ? localStorage.setItem(k, v.trim()) : localStorage.removeItem(k));
    put(LS_BEARER, bearer);
    put(LS_API_BASE, apiBase);
    put(LS_INGEST_BASE, ingestBase);
    window.dispatchEvent(new Event(CONNECTION_CHANGED));
    const out: { ok: boolean; message: string }[] = [];
    try {
      const r = await api.authCheck();
      out.push({ ok: true, message: `CHAT: token accepted (${r.deployment === "render" ? "on Render" : "this computer"}).` });
    } catch (e) {
      out.push({ ok: false, message: `CHAT: ${errorText(e)}` });
    }
    try {
      await ingestion.health();
      try {
        await ingestion.info();
        out.push({ ok: true, message: "INGESTION: token accepted." });
      } catch (e) {
        out.push({ ok: false, message: `INGESTION: ${errorText(e)}` });
      }
    } catch (e) {
      out.push(
        e instanceof ApiError
          ? { ok: false, message: `INGESTION: ${errorText(e)}` }
          : { ok: true, message: "INGESTION is not running here (CHAT only): the INGESTION tab is hidden." },
      );
    }
    setStatus(out);
    client.invalidateQueries();
  };

  return (
    <div className="space-y-4">
      <p className="text-sm text-stone-600">
        Kept in this browser only. Anyone using this browser can use the token.
      </p>
      <Field label="Shared token (BEARER_TOKEN in .env)">
        <input
          type="password"
          value={bearer}
          onChange={(e) => setBearer(e.target.value)}
          autoComplete="off"
          className="input font-mono"
          aria-label="Shared token"
        />
      </Field>
      <Field label="CHAT address">
        <input value={apiBase} onChange={(e) => setApiBase(e.target.value)} className="input" aria-label="CHAT address" />
      </Field>
      <Field label="INGESTION address (this computer only)">
        <input
          value={ingestBase}
          onChange={(e) => setIngestBase(e.target.value)}
          className="input"
          aria-label="INGESTION address"
        />
      </Field>
      <button onClick={save} className="btn-primary">
        Save and check
      </button>
      {status.map((s) => (
        <div key={s.message} className={`flex items-center gap-2 text-sm ${s.ok ? "text-emerald-700" : "text-rose-700"}`}>
          {s.ok ? <CheckCircle2 className="h-4 w-4" /> : <XCircle className="h-4 w-4" />}
          {s.message}
        </div>
      ))}
    </div>
  );
}

function ChatSettings({ render }: { render: boolean }) {
  const q = useQuery({ queryKey: ["chat-settings"], queryFn: api.chatSettings, enabled: !!getBearer(), retry: false });
  if (!getBearer()) return <p className="text-sm text-stone-600">Set the shared token under Connection first.</p>;
  return (
    <SettingsForm
      query={q}
      save={api.saveChatSettings}
      queryKey="chat-settings"
      intro={
        render
          ? "Anyone with the shared token can change these settings."
          : "Stored with the saved conversations. Anyone with the shared token can change these settings."
      }
    />
  );
}

function IngestionSettings() {
  const q = useQuery({ queryKey: ["ingestion-settings"], queryFn: ingestion.settings, retry: false });
  const ontologies = useQuery({ queryKey: ["ontologies"], queryFn: ingestion.ontologies, retry: false });
  const client = useQueryClient();
  return (
    <div className="space-y-5">
      <KeysPanel />
      <ServerPanel />
      <SettingsForm
        query={q}
        save={ingestion.saveSettings}
        queryKey="ingestion-settings"
        intro="A run keeps the settings it started with; a change applies to the next run. API keys are set in .env, never here."
        ontologies={ontologies.data ?? []}
        // A new preset needs other keys: show their status at once.
        onSaved={(values) => {
          if ("models.preset" in values) {
            ingestion
              .checkKeys()
              .then((k) => client.setQueryData(["keys"], k))
              .catch(() => undefined);
            client.invalidateQueries({ queryKey: ["presets"] });
          }
        }}
      />
    </div>
  );
}

function SettingsForm({
  query,
  save,
  queryKey,
  intro,
  ontologies = [],
  onSaved,
}: {
  query: { data?: SettingsAnswer; error: unknown; isLoading: boolean };
  save: (v: Record<string, unknown>) => Promise<SettingsAnswer>;
  queryKey: string;
  intro: string;
  ontologies?: { name: string; sha256: string }[];
  onSaved?: (values: Record<string, unknown>) => void;
}) {
  const client = useQueryClient();
  const [draft, setDraft] = useState<Record<string, unknown>>({});
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const sections = useMemo(() => {
    const out = new Map<string, SettingInfo[]>();
    for (const s of query.data?.settings ?? []) out.set(s.section, [...(out.get(s.section) ?? []), s]);
    return [...out.entries()];
  }, [query.data]);
  if (query.isLoading) return <p className="text-sm text-stone-500">Loading…</p>;
  if (query.error) return <p className="text-sm text-rose-700">{errorText(query.error)}</p>;

  const apply = async (values: Record<string, unknown>) => {
    try {
      const answer = await save(values);
      // The question pages read the same query ("chat-settings"): the next question
      // uses the saved values without a reload.
      client.setQueryData([queryKey], answer);
      setDraft({});
      setMessage({ ok: true, text: "Saved." });
      onSaved?.(values);
    } catch (e) {
      setMessage({ ok: false, text: errorText(e) });
    }
  };
  const changedKeys = (query.data?.settings ?? []).filter((s) => s.changed).map((s) => s.key);

  return (
    <div className="space-y-5">
      <p className="text-sm text-stone-600">{intro}</p>
      {sections.map(([section, items]) => {
        const rows = items.map((s) => (
          <SettingRow
            key={s.key}
            s={s}
            value={s.key in draft ? draft[s.key] : s.value}
            onChange={(v) => setDraft({ ...draft, [s.key]: v })}
            onRestore={() => apply({ [s.key]: null })}
            ontologies={ontologies}
          />
        ));
        if (items.length <= SMALL_SECTION) {
          return (
            <fieldset key={section} className="space-y-3">
              <legend className="text-sm font-semibold text-stone-800 mb-1">{section}</legend>
              {rows}
            </fieldset>
          );
        }
        // Big sections start closed; the count says whether anything in them was changed.
        const changed = items.filter((s) => s.changed).length;
        const editing = items.filter((s) => s.key in draft).length;
        return (
          <details key={section} className="group rounded border border-stone-200" open={editing > 0 || undefined}>
            <summary className="cursor-pointer list-none flex items-center gap-2 px-3 py-2 text-sm font-semibold text-stone-800">
              <span className="group-open:hidden">▸</span>
              <span className="hidden group-open:inline">▾</span>
              {section}
              <span className="text-xs font-normal text-stone-500">
                {items.length} settings,{" "}
                <span className={changed ? "text-amber-700" : ""} aria-label={`${section}: changed`}>
                  {changed ? `${changed} changed from the default` : "all at the default"}
                </span>
              </span>
            </summary>
            <div className="space-y-3 px-3 pb-3">{rows}</div>
          </details>
        );
      })}
      <div className="flex items-center gap-3 pt-2 border-t border-stone-200">
        <button className="btn-primary" disabled={!Object.keys(draft).length} onClick={() => apply(draft)}>
          Save
        </button>
        <button
          className="btn"
          disabled={!changedKeys.length}
          onClick={() => apply(Object.fromEntries(changedKeys.map((k) => [k, null])))}
        >
          Restore all defaults
        </button>
        {message && <span className={`text-sm ${message.ok ? "text-emerald-700" : "text-rose-700"}`}>{message.text}</span>}
      </div>
    </div>
  );
}

/** Sections with at most this many settings are always open. */
const SMALL_SECTION = 2;

function shown(v: unknown): string {
  if (v === null || v === undefined || v === "") return "automatic";
  if (Array.isArray(v)) return v.length ? v.join(", ") : "none";
  if (typeof v === "object") {
    const o = v as Record<string, unknown>;
    if (typeof o.folder === "string") return o.folder;
    const pairs = Object.entries(o);
    return pairs.length ? pairs.map(([k, x]) => `${k}=${x}`).join(", ") : "none";
  }
  return String(v);
}

/** A list or step=USD pairs as the user types it; the server checks and orders it. */
function asText(v: unknown): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "string") return v;
  return shown(v);
}

export function SettingRow({
  s,
  value,
  onChange,
  onRestore,
  ontologies,
}: {
  s: SettingInfo;
  value: unknown;
  onChange: (v: unknown) => void;
  onRestore: () => void;
  ontologies: { name: string; sha256: string }[];
}) {
  const id = `setting-${s.key}`;
  let input: JSX.Element;
  if (s.kind === "choice") {
    input = (
      <select id={id} className="input" value={(value as string) ?? ""} onChange={(e) => onChange(e.target.value || null)}>
        {s.key !== "models.preset" && <option value="">Default ({shown(s.default)})</option>}
        {s.options.map((o) => (
          <option key={String(o)} value={String(o)}>
            {String(o)}
          </option>
        ))}
      </select>
    );
  } else if (s.kind === "boolean") {
    input = (
      <select
        id={id}
        className="input"
        value={value === null || value === undefined ? "" : String(value)}
        onChange={(e) => onChange(e.target.value === "" ? null : e.target.value === "true")}
      >
        <option value="">Default ({shown(s.default)})</option>
        <option value="true">yes</option>
        <option value="false">no</option>
      </select>
    );
  } else if (s.kind === "fractions" || s.kind === "limits") {
    const text = asText(value);
    input = (
      <div className="space-y-1">
        <input
          id={id}
          className="input"
          type="text"
          placeholder={s.kind === "fractions" ? "0.5, 0.8" : "extract-entities=5, test: extract-entities=1"}
          value={text}
          onChange={(e) => onChange(e.target.value === "" ? null : e.target.value)}
        />
        {s.kind === "limits" && (
          <select
            className="input"
            aria-label={`Add a step to ${s.label}`}
            value=""
            onChange={(e) => {
              const step = e.target.value;
              if (step) onChange(`${text ? `${text}, ` : ""}${step}=`);
            }}
          >
            <option value="">Add a step…</option>
            {s.options.flatMap((o) => [String(o), `test: ${o}`]).map((o) => (
              <option key={o} value={o}>
                {o}
              </option>
            ))}
          </select>
        )}
      </div>
    );
  } else if (s.kind === "ontology") {
    const current = value as { folder: string; sha256: string } | null;
    input = (
      <select
        id={id}
        className="input"
        value={current?.folder ?? ""}
        onChange={(e) => {
          const o = ontologies.find((x) => x.name === e.target.value);
          onChange(o ? { folder: o.name, sha256: o.sha256 } : null);
        }}
      >
        <option value="">Automatic (none kept)</option>
        {ontologies.map((o) => (
          <option key={o.name} value={o.name}>
            {o.name}
          </option>
        ))}
      </select>
    );
  } else {
    const numeric = s.kind === "integer" || s.kind === "number";
    input = (
      <input
        id={id}
        className="input"
        type={numeric ? "number" : s.kind === "email" ? "email" : "text"}
        step={s.kind === "integer" ? 1 : "any"}
        min={s.min ?? undefined}
        max={s.max ?? undefined}
        placeholder={s.default === null || s.default === undefined ? "" : `default ${shown(s.default)}`}
        value={value === null || value === undefined ? "" : String(value)}
        onChange={(e) => {
          const raw = e.target.value;
          onChange(raw === "" ? null : numeric ? Number(raw) : raw);
        }}
      />
    );
  }
  return (
    <div className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 items-start">
      <label htmlFor={id} className="text-sm font-medium text-stone-800">
        {s.label}
        {s.changed && <span className="ml-2 text-xs font-normal text-amber-700">changed</span>}
      </label>
      <div />
      <div>
        {input}
        <p className="text-xs text-stone-500 mt-1">
          {s.help} Default: {shown(s.default)}.
        </p>
      </div>
      <button
        className="p-2 rounded hover:bg-stone-100 disabled:opacity-30"
        title="Restore the default"
        aria-label={`Restore the default of ${s.label}`}
        disabled={!s.changed}
        onClick={onRestore}
      >
        <RotateCcw className="h-4 w-4" />
      </button>
    </div>
  );
}

export function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block space-y-1">
      <span className="text-sm font-medium text-stone-800">{label}</span>
      {children}
    </label>
  );
}
