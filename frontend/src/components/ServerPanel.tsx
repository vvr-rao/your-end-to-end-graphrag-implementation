import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2, RefreshCw, Server, XCircle } from "lucide-react";
import { errorText, ingestion } from "../api/client";
import type { ServerCheck } from "../api/ingestTypes";

const LABEL: Record<ServerCheck["state"], string> = {
  no_address: "No server address",
  bad_address: "The address is not usable",
  transaction_pooler: "Wrong pooler (port 6543)",
  cannot_connect: "Can't connect",
  password_refused: "User or password refused",
  not_encrypted: "Not encrypted",
  missing_extensions: "Missing extensions",
  not_migrated: "Not prepared yet",
  older: "Needs a migration",
  newer: "Newer than this YEGI",
  ok: "OK",
};

/** Settings → Ingestion → Server: where a graph is published (Render's Supabase).
 * The address stays in .env; only the server's state and what to do are shown. */
export function ServerPanel() {
  const client = useQueryClient();
  const check = useQuery({ queryKey: ["server-check"], queryFn: ingestion.serverCheck, retry: false });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [output, setOutput] = useState("");
  const run = async (what: () => Promise<ServerCheck & { output?: string }>) => {
    setBusy(true);
    setError("");
    try {
      const answer = await what();
      client.setQueryData(["server-check"], answer);
      setOutput(answer.output ?? "");
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  const s = check.data;
  const prepare = s && (s.state === "not_migrated" || s.state === "older");
  const tone = !s ? "text-stone-600" : s.state === "ok" ? "text-emerald-700" : prepare ? "text-amber-700" : "text-rose-700";
  return (
    <section className="space-y-2 rounded border border-stone-200 p-3" aria-label="Server">
      <h3 className="text-sm font-semibold flex items-center gap-2">
        <Server className="h-4 w-4" /> Server (to publish a graph to Render and Supabase)
      </h3>
      {check.isLoading && <p className="text-sm text-stone-500">Checking the server…</p>}
      {check.error && <p className="text-sm text-rose-700">{errorText(check.error)}</p>}
      {s && (
        <div className="space-y-1" aria-label="Server status">
          <p className={`text-sm font-medium inline-flex items-center gap-1 ${tone}`}>
            {s.state === "ok" ? <CheckCircle2 className="h-4 w-4" /> : prepare ? <AlertTriangle className="h-4 w-4" /> : <XCircle className="h-4 w-4" />}
            {LABEL[s.state]}
            {s.state === "ok" && s.documents != null && <span className="font-normal text-stone-600"> · {s.documents} documents in its graph</span>}
          </p>
          <p className="text-xs text-stone-700 whitespace-pre-wrap">{s.fix}</p>
          {s.extensions && (
            <p className="text-xs text-stone-500">
              Extensions: {Object.entries(s.extensions).map(([k, v]) => `${k} in schema ${v}`).join(", ")}
            </p>
          )}
        </div>
      )}
      <div className="flex items-center gap-3">
        <button className="btn" disabled={busy} onClick={() => run(ingestion.serverCheck)}>
          <RefreshCw className="h-4 w-4 inline mr-1" />
          Check again
        </button>
        {prepare && (
          <button
            className="btn-primary"
            disabled={busy}
            onClick={() => {
              const what = s.state === "older"
                ? "This backs up the server's graph (with its conversations) into backups/, then migrates YEGI's tables on the server."
                : "This creates YEGI's tables on the server. Nothing else on it is changed.";
              if (window.confirm(`${what} Prepare the server now?`)) void run(ingestion.prepareServer);
            }}
          >
            Prepare the server
          </button>
        )}
        {busy && <span className="text-sm text-stone-500">Working…</span>}
        {error && <span className="text-sm text-rose-700">{error}</span>}
      </div>
      {output && <pre className="text-xs whitespace-pre-wrap bg-stone-50 p-2 rounded" aria-label="Prepare output">{output}</pre>}
      <p className="text-xs text-stone-500">
        The address is read from .env when the container is created: after editing it, run <code>docker compose up -d</code>, then Check again.
      </p>
    </section>
  );
}
