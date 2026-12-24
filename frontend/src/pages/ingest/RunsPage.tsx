import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { errorText, ingestion } from "../../api/client";
import { StatusBadge } from "./RunPage";

/** Runs, newest first. A run keeps going when the browser is closed; this page
 * reads where it is from the control database. */
export function RunsPage() {
  const q = useQuery({ queryKey: ["runs"], queryFn: ingestion.runs, refetchInterval: 5000, retry: false });
  return (
    <div className="space-y-4">
      <div className="flex items-center">
        <h1 className="text-xl font-semibold">Runs</h1>
        <Link to="/ingest/new" className="btn-primary ml-auto">
          New run
        </Link>
      </div>
      {q.error && <p className="text-sm text-rose-700">{errorText(q.error)}</p>}
      {q.data && !q.data.length && <p className="text-sm text-stone-600">No runs yet.</p>}
      <ul className="space-y-2">
        {(q.data ?? []).map((r) => (
          <li key={r.id}>
            <Link to={`/ingest/runs/${r.id}`} className="card flex items-center gap-4 hover:border-stone-400 !p-3">
              <code className="text-sm">{r.id}</code>
              <StatusBadge status={r.status} />
              <span className="text-xs text-stone-500">{r.mode}</span>
              <span className="text-sm text-stone-600 truncate flex-1">{r.problem?.message?.split("\n")[0] ?? ""}</span>
              <span className="text-xs text-stone-400">{r.created_at ? new Date(r.created_at).toLocaleString() : ""}</span>
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}
