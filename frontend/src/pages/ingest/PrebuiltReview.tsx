import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import { downloadWithToken, errorText, ingestion } from "../../api/client";
import type { RunDetail } from "../../api/ingestTypes";

/** The review of a prebuilt ontology's build: everything needed to approve it.
 * The kept classes with parent, other names and description, the dropped ones
 * with the reason, and the links saved with them. Protégé is optional. */
export function PrebuiltReview({ run }: { run: RunDetail }) {
  const [find, setFind] = useState("");
  const [failed, setFailed] = useState<string | null>(null);
  const q = useQuery({
    queryKey: ["review", run.id, "review-prebuilt", run.problem?.message],
    queryFn: () => ingestion.prebuiltReview(run.id),
    retry: false,
  });
  if (q.error) return <p className="text-xs text-rose-700">{errorText(q.error)}</p>;
  if (!q.data) return <p className="text-xs text-stone-500">Loading the classes…</p>;
  const d = q.data;
  const wanted = find.trim().toLowerCase();
  const has = (...texts: string[]) => !wanted || texts.some((t) => t.toLowerCase().includes(wanted));
  const kept = d.kept.filter((c) => has(c.label, c.parent, c.description, ...c.other_names, ...c.companies));
  const dropped = d.dropped.filter((c) => has(c.label, c.why, ...c.companies));

  return (
    <div className="bg-white rounded border border-stone-200 p-3 space-y-3 text-sm" role="region" aria-label="Prebuilt ontology review">
      <div className="flex flex-wrap items-center gap-3">
        <span>
          {d.kept.length} classes kept, {d.dropped.length} dropped
        </span>
        <input
          className="input max-w-xs"
          placeholder="Find in both lists"
          aria-label="Find in both lists"
          value={find}
          onChange={(e) => setFind(e.target.value)}
        />
        <button
          className="btn flex items-center gap-1"
          onClick={() =>
            downloadWithToken(ingestion.additionsAddress(run.id), "additions.owl").catch((e) => setFailed(errorText(e)))
          }
        >
          <Download className="h-4 w-4" /> additions.owl (optional, for Protégé)
        </button>
      </div>
      {failed && <p className="text-xs text-rose-700">{failed}</p>}
      <details open>
        <summary className="cursor-pointer font-medium">
          Kept ({kept.length}
          {wanted ? ` of ${d.kept.length}` : ""})
        </summary>
        <div className="max-h-[32rem] overflow-auto">
          <table className="text-xs w-full" aria-label="Kept classes">
            <thead className="sticky top-0 bg-white text-left">
              <tr>
                <th className="pr-3 py-1">Class</th>
                <th className="pr-3">Parent</th>
                <th className="pr-3">Other names</th>
                <th className="pr-3">Description</th>
                <th>Companies</th>
              </tr>
            </thead>
            <tbody>
              {kept.map((c) => (
                <tr key={c.iri} className="align-top border-t border-stone-100">
                  <td className="pr-3 py-1 font-medium" title={c.why}>
                    {c.label}
                  </td>
                  <td className={`pr-3 ${c.parent ? "" : "text-rose-700"}`}>{c.parent || "none"}</td>
                  <td className="pr-3">{c.other_names.join(", ") || "—"}</td>
                  <td className="pr-3">{c.description}</td>
                  <td className="text-stone-500">{c.companies.join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <details>
        <summary className="cursor-pointer font-medium">
          Dropped ({dropped.length}
          {wanted ? ` of ${d.dropped.length}` : ""})
        </summary>
        <div className="max-h-[24rem] overflow-auto">
          <table className="text-xs w-full" aria-label="Dropped classes">
            <tbody>
              {dropped.map((c) => (
                <tr key={c.iri} className="align-top border-t border-stone-100">
                  <td className="pr-3 py-1 font-medium">{c.label}</td>
                  <td className="pr-3">{c.why}</td>
                  <td className="text-stone-500">{c.companies.join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <details>
        <summary className="cursor-pointer font-medium">Links between classes of the base ({d.links.length})</summary>
        <ul className="text-xs list-disc pl-5 max-h-[16rem] overflow-auto">
          {d.links.map((l) => (
            <li key={`${l.a_iri} ${l.b_iri}`} title={`${l.a_iri} — ${l.b_iri}`}>
              {l.a} is {l.relation === "equivalent" ? "the same as" : l.relation} {l.b}
            </li>
          ))}
        </ul>
      </details>
      {d.duplicates && (
        <details>
          <summary className="cursor-pointer font-medium">How look-alike classes were handled</summary>
          <pre className="text-xs whitespace-pre-wrap max-h-[24rem] overflow-auto">{d.duplicates}</pre>
        </details>
      )}
      <p className="text-xs text-stone-500">
        Approving saves these {d.kept.length} classes and the links into the repository folder of this ontology. The
        companies are shown here only: the saved file has their number, not their names.
      </p>
    </div>
  );
}
