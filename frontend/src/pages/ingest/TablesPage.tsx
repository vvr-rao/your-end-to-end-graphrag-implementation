import { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { errorText, ingestion } from "../../api/client";
import type { TableImpact } from "../../api/ingestTypes";

/** The data tables in the live graph: their metadata, and deleting one with
 * it. The file is never touched; loading it again reuses its profile. To add
 * tables, start a run on their folder. */
export function TablesPage() {
  const client = useQueryClient();
  const q = useQuery({ queryKey: ["tables"], queryFn: ingestion.tables, retry: false });
  const docs = useQuery({ queryKey: ["documents"], queryFn: ingestion.documents, retry: false });
  const [shown, setShown] = useState<{ name: string; text: string } | null>(null);
  const [preview, setPreview] = useState<TableImpact | null>(null);
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const locked = docs.data?.run_unfinished ?? null;

  const show = async (name: string) => {
    if (shown?.name === name) return setShown(null);
    try {
      setShown({ name, text: await ingestion.tableMetadataText(name) });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
  };
  const ask = async (name: string) => {
    setSaid(null);
    try {
      setPreview(await ingestion.tableImpact(name));
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
  };
  const remove = async () => {
    if (!preview) return;
    setBusy(true);
    try {
      await ingestion.deleteTable(preview.name);
      setSaid({ ok: true, text: `Deleted ${preview.name}.` });
      setPreview(null);
      if (shown?.name === preview.name) setShown(null);
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    } finally {
      setBusy(false);
      client.invalidateQueries({ queryKey: ["tables"] });
    }
  };

  if (q.error) return <p className="text-sm text-rose-700">{errorText(q.error)}</p>;
  return (
    <div className="space-y-5">
      <div className="flex items-center gap-3">
        <h1 className="text-xl font-semibold">Data tables</h1>
        <Link to="/ingest/new" className="btn-primary ml-auto">
          Add tables (new run)
        </Link>
      </div>
      {locked && (
        <p className="text-sm text-amber-800">
          Run <Link className="underline" to={`/ingest/runs/${locked}`}>{locked}</Link> is unfinished: tables can be
          deleted after it ends or is cancelled.
        </p>
      )}
      {said && <p className={`text-sm ${said.ok ? "text-emerald-700" : "text-rose-700"}`}>{said.text}</p>}
      {preview && (
        <section className="card space-y-2 border-amber-300" role="region" aria-label="What deleting the table changes">
          <h2 className="font-semibold">Delete {preview.name}</h2>
          <ul className="text-sm list-disc pl-5 space-y-0.5">
            {preview.effects.map((e) => (
              <li key={e}>{e}</li>
            ))}
          </ul>
          <div className="flex gap-2">
            <button className="btn-danger" disabled={busy || !!locked} onClick={remove}>
              Delete the table
            </button>
            <button className="btn" onClick={() => setPreview(null)}>
              Keep it
            </button>
          </div>
        </section>
      )}
      <section className="card space-y-3">
        <h2 className="font-semibold">In the graph ({q.data?.tables.length ?? "…"})</h2>
        {q.data && q.data.tables.length === 0 && <p className="text-sm text-stone-500">No data tables are loaded.</p>}
        <table className="text-sm w-full">
          <thead>
            <tr className="text-left text-stone-500">
              <th className="font-normal">Table</th>
              <th className="font-normal">File</th>
              <th className="font-normal text-right">Rows</th>
              <th className="font-normal text-right">Columns</th>
              <th className="font-normal text-right">Queries</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {(q.data?.tables ?? []).map((t) => (
              <tr key={t.name} className="border-t border-stone-100 align-top">
                <td className="py-1.5" title={t.description}>
                  {t.name}
                  {!t.loaded && <span className="text-xs text-rose-700"> (its rows are missing)</span>}
                </td>
                <td className="text-xs text-stone-600">{t.source}</td>
                <td className="text-right">{t.rows?.toLocaleString("en-US") ?? "–"}</td>
                <td className="text-right">{t.columns}</td>
                <td className="text-right">{t.queries}</td>
                <td className="text-right whitespace-nowrap">
                  <button className="btn !py-0.5" onClick={() => show(t.name)}>
                    {shown?.name === t.name ? "Hide metadata" : "Metadata"}
                  </button>{" "}
                  <button className="btn-danger !py-0.5" disabled={!!locked} onClick={() => ask(t.name)}>
                    Delete
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      {shown && (
        <section className="card space-y-2" role="region" aria-label={`Metadata of ${shown.name}`}>
          <h2 className="font-semibold">Metadata: {shown.name}</h2>
          <pre className="text-xs whitespace-pre-wrap max-h-[32rem] overflow-auto">{shown.text}</pre>
        </section>
      )}
    </div>
  );
}
