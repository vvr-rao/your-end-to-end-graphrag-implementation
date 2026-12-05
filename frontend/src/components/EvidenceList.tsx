import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import type { EvidenceItem } from "../api/types";

const kindColor: Record<string, string> = {
  chunk: "bg-sky-100 text-sky-800",
  artifact: "bg-violet-100 text-violet-800",
  class: "bg-emerald-100 text-emerald-800",
  entity: "bg-amber-100 text-amber-800",
  sql_result: "bg-rose-100 text-rose-800",
  table_metadata: "bg-rose-50 text-rose-700",
};

const MAX_ROWS = 15;

/** A data-table result: table, stored query, and the first rows returned. */
function SqlRows({ ev }: { ev: EvidenceItem }) {
  const columns = (ev.columns as string[] | null | undefined) ?? [];
  const rows = (ev.rows as (string | null)[][] | null | undefined) ?? [];
  const total = (ev.total_rows as number | null | undefined) ?? rows.length;
  return (
    <div className="space-y-1">
      <div className="text-xs text-stone-600">
        table <code>{String(ev.table ?? "")}</code>
        {ev.query_id ? (
          <>
            {" "}· query <code>{String(ev.query_id)}</code>
          </>
        ) : null}
        {" "}· {total} row{total === 1 ? "" : "s"}
      </div>
      {columns.length > 0 && rows.length > 0 && (
        <div className="overflow-x-auto">
          <table className="text-xs border-collapse">
            <thead>
              <tr>
                {columns.map((c) => (
                  <th key={c} className="border border-stone-200 px-2 py-1 text-left bg-stone-100">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, MAX_ROWS).map((r, i) => (
                <tr key={i}>
                  {r.map((v, j) => (
                    <td key={j} className="border border-stone-200 px-2 py-1">
                      {v ?? ""}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {rows.length > MAX_ROWS && (
            <div className="text-xs text-stone-500 mt-1">
              first {MAX_ROWS} of {rows.length} rows shown
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function EvidenceList({ evidence }: { evidence: EvidenceItem[] }) {
  const [open, setOpen] = useState(false);
  if (!evidence || evidence.length === 0) return null;
  return (
    <div className="mt-6 border-t border-stone-200 pt-4">
      <button
        onClick={() => setOpen((x) => !x)}
        className="flex items-center gap-2 text-sm text-stone-700 hover:text-stone-900"
      >
        {open ? (
          <ChevronDown className="h-4 w-4" />
        ) : (
          <ChevronRight className="h-4 w-4" />
        )}
        Evidence ({evidence.length})
      </button>
      {open && (
        <ul className="mt-3 space-y-2">
          {evidence.map((ev, i) => (
            <li
              key={i}
              className="text-sm border border-stone-200 rounded p-3 bg-stone-50"
            >
              <div className="flex items-center gap-2 mb-1">
                <span className="text-stone-500 text-xs">#{ev.rank ?? i + 1}</span>
                <span
                  className={`text-xs px-1.5 py-0.5 rounded ${
                    kindColor[ev.kind] || "bg-stone-200 text-stone-700"
                  }`}
                >
                  {ev.kind}
                </span>
                {ev.iri && (
                  <code className="text-xs text-stone-600 truncate">{ev.iri}</code>
                )}
              </div>
              {ev.kind === "sql_result" ? (
                <SqlRows ev={ev} />
              ) : (
                Boolean(ev.snippet || ev.text) && (
                  <p className="text-stone-800 whitespace-pre-wrap">
                    {String(ev.snippet || ev.text).slice(0, 600)}
                  </p>
                )
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
