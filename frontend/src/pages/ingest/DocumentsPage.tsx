import { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { errorText, ingestion } from "../../api/client";
import type { DeletionImpact } from "../../api/ingestTypes";

/** The documents in the live graph, and those the last run could not read.
 * Deleting removes a document from YEGI only: the original file is never
 * touched. Before a delete, the page shows what it changes and what it keeps.
 * A removed document can be restored from what is stored. To add documents, or
 * try failed ones again, start a run on their folder: unchanged documents are
 * not paid for again. */
export function DocumentsPage() {
  const client = useQueryClient();
  const q = useQuery({ queryKey: ["documents"], queryFn: ingestion.documents, retry: false });
  const [filter, setFilter] = useState("");
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  const [preview, setPreview] = useState<DeletionImpact | null>(null);
  const [busy, setBusy] = useState(false);
  const [understood, setUnderstood] = useState(false);

  const ask = async (iri: string, hard: boolean) => {
    setSaid(null);
    try {
      setUnderstood(false);
      setPreview(await ingestion.documentImpact(iri, hard));
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
  };
  const confirm = async () => {
    if (!preview) return;
    setBusy(true);
    try {
      await ingestion.deleteDocument(preview.iri, preview.mode === "HARD");
      setSaid({ ok: true, text: `${preview.mode === "HARD" ? "Deleted" : "Removed"} ${preview.title ?? preview.iri}.` });
      setPreview(null);
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    } finally {
      setBusy(false);
      client.invalidateQueries({ queryKey: ["documents"] });
    }
  };
  const restore = async (iri: string, title: string) => {
    setSaid(null);
    try {
      const r = await ingestion.restoreDocument(iri);
      setSaid({ ok: true, text: r.action === "restored" ? `Restored ${title}.` : `${title} is already in use.` });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
    client.invalidateQueries({ queryKey: ["documents"] });
  };

  if (q.error) return <p className="text-sm text-rose-700">{errorText(q.error)}</p>;
  const docs = (q.data?.documents ?? []).filter(
    (d) => !filter || `${d.title ?? ""} ${d.iri}`.toLowerCase().includes(filter.toLowerCase()),
  );
  const folders = q.data?.last_run_folders;
  const again = new URLSearchParams();
  if (folders?.documents !== null && folders?.documents !== undefined) again.set("documents", folders.documents);
  if (folders?.tables !== null && folders?.tables !== undefined) again.set("tables", folders.tables);
  const locked = !!q.data?.run_unfinished;
  return (
    <div className="space-y-5">
      <div className="flex items-center gap-3">
        <h1 className="text-xl font-semibold">Documents</h1>
        <Link to="/ingest/new" className="btn-primary ml-auto">
          Add documents (new run)
        </Link>
      </div>
      {locked && (
        <p className="text-sm text-amber-800">
          Run <Link className="underline" to={`/ingest/runs/${q.data!.run_unfinished}`}>{q.data!.run_unfinished}</Link> is
          unfinished: documents can be deleted or restored after it ends or is cancelled.
        </p>
      )}
      {said && <p className={`text-sm ${said.ok ? "text-emerald-700" : "text-rose-700"}`}>{said.text}</p>}
      {preview && (
        <section
          className={`card space-y-2 ${preview.mode === "HARD" ? "border-2 border-rose-500 bg-rose-50" : "border-amber-300"}`}
          role="region"
          aria-label="What the deletion changes"
        >
          <h2 className={`font-semibold ${preview.mode === "HARD" ? "text-rose-800" : ""}`}>
            {preview.mode === "HARD" ? "Delete for good" : "Remove from answers"}: {preview.title ?? preview.iri}
          </h2>

          <table className="text-sm" aria-label="Entities and relationships">
            <thead>
              <tr className="text-left text-stone-500">
                <th />
                <th className="font-normal pr-4">{preview.mode === "HARD" ? "Removed" : "Removed if deleted for good"}</th>
                <th className="font-normal">Kept</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="pr-4">Entities</td>
                <td>{preview.mode === "HARD" ? preview.entities_removed : `(${preview.entities_removed})`}</td>
                <td>{preview.mode === "HARD" ? preview.entities_kept : preview.entities_kept + preview.entities_removed}</td>
              </tr>
              <tr>
                <td className="pr-4">Relationships</td>
                <td>{preview.mode === "HARD" ? preview.relationships_removed : `(${preview.relationships_removed})`}</td>
                <td>
                  {preview.mode === "HARD" ? preview.relationships_kept : preview.relationships_kept + preview.relationships_removed}
                </td>
              </tr>
            </tbody>
          </table>
          <ul className="text-sm list-disc pl-5 space-y-0.5">
            {preview.effects.map((e) => (
              <li key={e}>{e}</li>
            ))}
            <li>The file itself is not touched.</li>
          </ul>
          {preview.mode === "HARD" && (
            <label className="flex items-center gap-2 text-sm text-rose-800">
              <input type="checkbox" checked={understood} onChange={(e) => setUnderstood(e.target.checked)} />I
              understand that this deletes it for good
            </label>
          )}
          <div className="flex gap-2">
            <button
              className={preview.mode === "HARD" ? "btn-danger" : "btn-primary"}
              disabled={busy || locked || (preview.mode === "HARD" && !understood)}
              onClick={confirm}
            >
              {preview.mode === "HARD" ? "Delete for good" : "Remove"}
            </button>
            <button className="btn" onClick={() => setPreview(null)}>
              Keep it
            </button>
          </div>
        </section>
      )}
      <section className="card space-y-3">
        <div className="flex items-center gap-3">
          <h2 className="font-semibold">In the graph ({q.data?.documents.length ?? "…"})</h2>
          <input className="input max-w-xs ml-auto" placeholder="Find" value={filter} onChange={(e) => setFilter(e.target.value)} />
        </div>
        <table className="text-sm w-full">
          <thead>
            <tr className="text-left text-stone-500">
              <th className="font-normal">Title</th>
              <th className="font-normal">Status</th>
              <th className="font-normal">Passages</th>
              <th className="font-normal">Added</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {docs.map((d) => (
              <tr key={d.iri} className="border-t border-stone-100">
                <td className="py-1.5" title={d.iri}>
                  {d.title ?? d.iri}
                </td>
                <td>{d.status}</td>
                <td>{d.chunks}</td>
                <td className="text-xs text-stone-500">{new Date(d.created_at).toLocaleDateString()}</td>
                <td className="text-right whitespace-nowrap">
                  {d.status === "DELETED" ? (
                    <button className="btn !py-0.5" disabled={locked} onClick={() => restore(d.iri, d.title ?? d.iri)}>
                      Restore
                    </button>
                  ) : (
                    <button className="btn !py-0.5" disabled={locked} onClick={() => ask(d.iri, false)}>
                      Remove
                    </button>
                  )}{" "}
                  <button className="btn-danger !py-0.5" disabled={locked} onClick={() => ask(d.iri, true)}>
                    Delete for good…
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      {!!q.data?.not_read.length && (
        <section className="card space-y-2">
          <div className="flex items-center gap-3">
            <h2 className="font-semibold">
              Not read in the last run (
              <Link className="underline" to={`/ingest/runs/${q.data.last_run}`}>
                {q.data.last_run}
              </Link>
              )
            </h2>
            {folders && (folders.documents !== null || folders.tables !== null) && (
              <Link className="btn ml-auto" to={`/ingest/new?${again.toString()}`}>
                Reprocess failed
              </Link>
            )}
          </div>
          <p className="text-xs text-stone-500">
            Fix or replace them, then reprocess: a new run on the same folder processes only new, changed and failed
            documents; the others are not paid for again.
          </p>
          <ul className="text-sm list-disc pl-5">
            {q.data.not_read.map((n) => (
              <li key={n.path}>
                {n.path} — {n.status}
                {n.reason ? `: ${n.reason}` : ""}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
