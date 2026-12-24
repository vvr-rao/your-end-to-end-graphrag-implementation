import { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { errorText, ingestion } from "../../api/client";

/** The documents in the live graph, and those the last run could not read.
 * Deleting removes a document from YEGI only: the original file is never
 * touched. To add documents, or try failed ones again, start a run on their
 * folder: unchanged documents are not paid for again. */
export function DocumentsPage() {
  const client = useQueryClient();
  const q = useQuery({ queryKey: ["documents"], queryFn: ingestion.documents, retry: false });
  const [filter, setFilter] = useState("");
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  const remove = async (iri: string, title: string, hard: boolean) => {
    const what = hard
      ? `Delete "${title}" for good? Its passages and the information only it supports are removed. The file itself is not touched.`
      : `Remove "${title}" from answers? It can be found again in a later run. The file itself is not touched.`;
    if (!window.confirm(what)) return;
    try {
      await ingestion.deleteDocument(iri, hard);
      setSaid({ ok: true, text: `Removed ${title}.` });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
    client.invalidateQueries({ queryKey: ["documents"] });
  };
  if (q.error) return <p className="text-sm text-rose-700">{errorText(q.error)}</p>;
  const docs = (q.data?.documents ?? []).filter(
    (d) => !filter || `${d.title ?? ""} ${d.iri}`.toLowerCase().includes(filter.toLowerCase()),
  );
  return (
    <div className="space-y-5">
      <div className="flex items-center gap-3">
        <h1 className="text-xl font-semibold">Documents</h1>
        <Link to="/ingest/new" className="btn-primary ml-auto">
          Add documents (new run)
        </Link>
      </div>
      {q.data?.run_unfinished && (
        <p className="text-sm text-amber-800">
          Run <Link className="underline" to={`/ingest/runs/${q.data.run_unfinished}`}>{q.data.run_unfinished}</Link> is
          unfinished: documents can be deleted after it ends or is cancelled.
        </p>
      )}
      {said && <p className={`text-sm ${said.ok ? "text-emerald-700" : "text-rose-700"}`}>{said.text}</p>}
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
                  {d.status !== "DELETED" && (
                    <button className="btn !py-0.5" disabled={!!q.data?.run_unfinished} onClick={() => remove(d.iri, d.title ?? d.iri, false)}>
                      Remove
                    </button>
                  )}{" "}
                  <button className="btn-danger !py-0.5" disabled={!!q.data?.run_unfinished} onClick={() => remove(d.iri, d.title ?? d.iri, true)}>
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      {!!q.data?.not_read.length && (
        <section className="card space-y-2">
          <h2 className="font-semibold">
            Not read in the last run (
            <Link className="underline" to={`/ingest/runs/${q.data.last_run}`}>
              {q.data.last_run}
            </Link>
            )
          </h2>
          <p className="text-xs text-stone-500">
            Fix or replace them, then start a run on the same folder: only new, changed and failed documents are processed.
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
