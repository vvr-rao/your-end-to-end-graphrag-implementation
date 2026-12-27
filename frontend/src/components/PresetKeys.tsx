import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2, CircleSlash, KeyRound, RefreshCw, XCircle } from "lucide-react";
import { errorText, ingestion } from "../api/client";
import type { KeyCheck, KeysAnswer, PresetInfo } from "../api/ingestTypes";

const STATUS: Record<KeyCheck["status"], { label: string; tone: string; icon: JSX.Element }> = {
  ok: { label: "OK", tone: "text-emerald-700", icon: <CheckCircle2 className="h-4 w-4" /> },
  missing: { label: "missing", tone: "text-rose-700", icon: <CircleSlash className="h-4 w-4" /> },
  refused: { label: "refused", tone: "text-rose-700", icon: <XCircle className="h-4 w-4" /> },
  no_access: { label: "no access", tone: "text-rose-700", icon: <XCircle className="h-4 w-4" /> },
  unreachable: { label: "no answer", tone: "text-amber-700", icon: <AlertTriangle className="h-4 w-4" /> },
};

function minutes(seconds: number): string {
  return seconds >= 90 ? `about ${Math.round(seconds / 60)} min` : `${seconds} s`;
}

/** One preset, in plain words, with what it measured on the 2-document example. */
export function PresetCard({ p, chosen, onPick }: { p: PresetInfo; chosen: boolean; onPick?: () => void }) {
  return (
    <label
      className={`block rounded border p-3 space-y-1 ${chosen ? "border-emerald-600 bg-emerald-50" : "border-stone-200 bg-white"} ${onPick ? "cursor-pointer" : ""}`}
    >
      <span className="flex items-center gap-2">
        {onPick && <input type="radio" name="preset" checked={chosen} onChange={onPick} aria-label={p.title} />}
        <span className="font-medium">{p.title}</span>
      </span>
      <span className="block text-sm text-stone-700">{p.text}</span>
      <span className="block text-xs text-stone-600">
        Cost: {p.cost} Speed: {p.speed} {p.gpu ? "Rents a GPU (asked first)." : p.gpu === false ? "No GPU." : ""}
      </span>
      {p.measured && (
        <span className="block text-xs text-stone-600" aria-label={`Measured: ${p.name}`}>
          On the 2-document example: ${p.measured.usd.toFixed(2)}, building the ontology {minutes(p.measured.expand_seconds)},
          test questions {p.measured.test}
          {p.measured.note ? ` (${p.measured.note})` : ""}.
        </span>
      )}
      <span className="block text-xs text-stone-600">
        Keys in .env: {p.keys.length ? p.keys.join(", ") : "none"}
        {p.optional_keys.length ? `; also ${p.optional_keys.join(", ")} when DeepInfra has no GPU to rent` : ""}
      </span>
    </label>
  );
}

/** The first visit, after the token: the model preset is chosen before anything
 * else on INGESTION. OpenAI only is selected, but nothing is saved until it is
 * confirmed. */
export function PresetChooser({ onDone }: { onDone: () => void }) {
  const client = useQueryClient();
  const q = useQuery({ queryKey: ["presets"], queryFn: ingestion.presets, retry: false });
  const [pick, setPick] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  // After "Use this preset" the window stays open with each key's result.
  const [saved, setSaved] = useState(false);
  const [keys, setKeys] = useState<KeysAnswer | null>(null);
  if (!q.data) return null;
  const choice = pick ?? q.data.recommended;
  const shown = q.data.presets.filter((p) => p.name !== "configured");
  const check = async () => {
    setBusy(true);
    setError("");
    try {
      const k = await ingestion.checkKeys();
      setKeys(k);
      client.setQueryData(["keys"], k);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const confirm = async () => {
    setBusy(true);
    setError("");
    try {
      await ingestion.saveSettings({ "models.preset": choice });
      await client.invalidateQueries({ queryKey: ["ingestion-settings"] });
      setSaved(true);
    } catch (e) {
      setError(errorText(e));
      setBusy(false);
      return;
    }
    await check();
  };
  const done = () => {
    client.invalidateQueries({ queryKey: ["presets"] });
    onDone();
  };
  const title = shown.find((p) => p.name === choice)?.title ?? choice;
  const allOk = !!keys && keys.checks.every((k) => k.status === "ok");
  return (
    <div className="fixed inset-0 z-[60] bg-black/30 flex items-start justify-center p-4 overflow-y-auto" role="dialog" aria-modal="true" aria-label="Choose a model preset">
      <div className="w-full max-w-2xl bg-white rounded-lg shadow-xl border border-stone-200 mt-8 p-5 space-y-4">
        <h2 className="text-lg font-semibold">Choose a model preset</h2>
        {!saved ? (
          <>
            <p className="text-sm text-stone-600">
              It decides which providers build your graph, and which API keys you put in .env. You can change it later
              in Settings. Nothing is planned or started until its keys work.
            </p>
            <div className="space-y-2">
              {shown.map((p) => (
                <PresetCard key={p.name} p={p} chosen={choice === p.name} onPick={() => setPick(p.name)} />
              ))}
            </div>
            <p className="text-xs text-stone-500">{q.data.measured_on}</p>
            <div className="flex items-center gap-3">
              <button className="btn-primary" disabled={busy} onClick={confirm}>
                Use this preset
              </button>
              {error && <span className="text-sm text-rose-700">{error}</span>}
            </div>
          </>
        ) : (
          <section className="space-y-3" aria-label="Keys of the preset">
            <p className="text-sm">
              Preset: <span className="font-medium">{title}</span>. Its keys:
            </p>
            {!keys && busy && <p className="text-sm text-stone-600">Checking each key with its provider (free)…</p>}
            {keys && <KeyList checks={keys.checks} />}
            {keys && !allOk && (
              <p className="text-sm text-stone-700">
                To fix a key: edit .env, run <code>docker compose up -d</code>, then press Check again.
              </p>
            )}
            {allOk && <p className="text-sm text-emerald-700">Every key works: you can plan a run.</p>}
            <div className="flex items-center gap-3">
              <button className="btn" disabled={busy} onClick={check}>
                Check again
              </button>
              <button className="btn-primary" disabled={busy && !keys} onClick={done}>
                {allOk ? "Done" : "Close (fix the keys later)"}
              </button>
              <button className="btn" disabled={busy} onClick={() => { setSaved(false); setKeys(null); }}>
                Choose another preset
              </button>
              {error && <span className="text-sm text-rose-700">{error}</span>}
            </div>
          </section>
        )}
      </div>
    </div>
  );
}

/** Each key's status, with what to do when it is not OK. Never the key itself. */
export function KeyList({ checks }: { checks: KeyCheck[] }) {
  return (
    <ul className="space-y-1">
      {checks.map((k) => {
        const s = STATUS[k.status] ?? STATUS.unreachable;
        return (
          <li key={k.provider} className="text-sm" aria-label={`Key ${k.provider}`}>
            <span className={`inline-flex items-center gap-1 font-medium ${s.tone}`}>
              {s.icon} {k.provider}: {k.status === "no_access" ? `no access to ${k.not_offered.join(", ")}` : s.label}
            </span>
            {k.status !== "ok" && <span className="block text-xs text-stone-700 whitespace-pre-wrap">{k.message}</span>}
          </li>
        );
      })}
    </ul>
  );
}

/** Settings → Ingestion: the chosen preset and each key it needs. The keys stay in
 * .env; only their status is shown. */
export function KeysPanel() {
  const client = useQueryClient();
  const presets = useQuery({ queryKey: ["presets"], queryFn: ingestion.presets, retry: false });
  const keys = useQuery({ queryKey: ["keys"], queryFn: ingestion.keys, retry: false });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const again = async () => {
    setBusy(true);
    setError("");
    try {
      client.setQueryData(["keys"], await ingestion.checkKeys());
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const chosen = presets.data?.presets.find((p) => p.name === presets.data?.chosen);
  return (
    <section className="space-y-2 rounded border border-stone-200 p-3" aria-label="Model preset and keys">
      <h3 className="text-sm font-semibold flex items-center gap-2">
        <KeyRound className="h-4 w-4" /> Model preset and keys
      </h3>
      <p className="text-sm">
        Preset: <span className="font-medium">{chosen ? chosen.title : presets.data?.chosen ? presets.data.chosen : "not chosen yet"}</span>
        <span className="text-xs text-stone-500"> (change it under Models below)</span>
      </p>
      {keys.data && keys.data.checks.length === 0 && (
        <p className="text-sm text-stone-600">Not checked yet: press Check again.</p>
      )}
      <KeyList checks={keys.data?.checks ?? []} />
      <div className="flex items-center gap-3">
        <button className="btn" disabled={busy} onClick={again}>
          <RefreshCw className="h-4 w-4 inline mr-1" />
          Check again
        </button>
        {keys.data?.checks[0]?.checked_at && (
          <span className="text-xs text-stone-500">Checked {new Date(keys.data.checks[0].checked_at).toLocaleString()}</span>
        )}
        {error && <span className="text-sm text-rose-700">{error}</span>}
      </div>
      <p className="text-xs text-stone-500">{keys.data?.fix}</p>
    </section>
  );
}
