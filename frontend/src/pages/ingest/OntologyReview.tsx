import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Upload } from "lucide-react";
import { downloadWithToken, errorText, ingestion } from "../../api/client";
import type { Edit, OntologyClass, RunDetail } from "../../api/ingestTypes";

/** The ontology under review: new classes first. Three simple edits (reject,
 * rename, move under another parent) are collected and applied together into
 * a new version folder; anything else is done in Protégé: download merged.owl,
 * edit, upload it, and approve with "Check and apply my changes". */
export function OntologyReview({ run }: { run: RunDetail }) {
  const client = useQueryClient();
  const [q, setQ] = useState("");
  // The merged ontology has no new classes yet: show every class there.
  const [newOnly, setNewOnly] = useState(run.problem?.stage !== "review-merged-ontology");
  const [offset, setOffset] = useState(0);
  const [edits, setEdits] = useState<Edit[]>([]);
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  const page = useQuery({
    queryKey: ["ontology", run.id, String(run.state.ontology), q, newOnly, offset],
    queryFn: () => ingestion.ontology(run.id, q, newOnly, offset),
    retry: false,
  });
  const allClasses = useQuery({
    queryKey: ["ontology-all", run.id, String(run.state.ontology)],
    queryFn: () => ingestion.ontology(run.id, "", false, 0, 1000),
    retry: false,
  });

  const add = (e: Edit) => setEdits([...edits.filter((x) => !(x.iri === e.iri && x.op === e.op)), e]);
  const apply = async () => {
    try {
      const r = await ingestion.editOntology(run.id, edits);
      setEdits([]);
      setSaid({ ok: true, text: `Applied (${r.changes.length}): new version ${r.folder}. Review it, then approve.` });
      client.invalidateQueries({ queryKey: ["run", run.id] });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
  };
  const upload = async (file: File | undefined) => {
    if (!file) return;
    try {
      const r = await ingestion.uploadOwl(run.id, file);
      setSaid({
        ok: !r.unsupported.length,
        text:
          (r.changes.length ? `Found ${r.changes.length} changes:\n${r.changes.slice(0, 30).join("\n")}` : "No changes found.") +
          (r.unsupported.length ? `\nNot supported (nothing will be applied): ${r.unsupported.join("; ")}` : "") +
          (r.changes.length ? "\nApprove with \"Check and apply my changes\" ticked to use them." : ""),
      });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
  };

  return (
    <div className="bg-white rounded border border-stone-200 p-3 space-y-3" aria-label="Ontology review">
      <div className="flex flex-wrap items-center gap-3 text-sm">
        {page.data && (
          <span>
            {page.data.total} classes, {page.data.new} new — <code className="text-xs">{page.data.folder}</code>
          </span>
        )}
        <button
          className="btn flex items-center gap-1"
          onClick={() => downloadWithToken(ingestion.owlAddress(run.id), `${page.data?.folder ?? "ontology"}.owl`).catch((e) => setSaid({ ok: false, text: errorText(e) }))}
        >
          <Download className="h-4 w-4" /> Download for Protégé
        </button>
        <label className="btn flex items-center gap-1 cursor-pointer">
          <Upload className="h-4 w-4" /> Upload the edited file
          <input type="file" accept=".owl,.rdf,.xml" className="hidden" onChange={(e) => upload(e.target.files?.[0])} />
        </label>
      </div>
      <div className="flex items-center gap-3 text-sm">
        <input
          className="input max-w-xs"
          placeholder="Find a class"
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setOffset(0);
          }}
        />
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={newOnly} onChange={(e) => setNewOnly(e.target.checked)} /> New classes only
        </label>
      </div>
      {page.error && <p className="text-sm text-rose-700">{errorText(page.error)}</p>}
      <ul className="divide-y divide-stone-100 max-h-[28rem] overflow-y-auto">
        {(page.data?.classes ?? []).map((c) => (
          <ClassRow key={c.iri} c={c} edits={edits.filter((e) => e.iri === c.iri)} onEdit={add} all={allClasses.data?.classes ?? []} />
        ))}
      </ul>
      {page.data && page.data.matching > offset + page.data.classes.length && (
        <button className="btn" onClick={() => setOffset(offset + page.data!.classes.length)}>
          More
        </button>
      )}
      {edits.length > 0 && (
        <div className="border-t border-stone-200 pt-3 space-y-2">
          <p className="text-sm font-medium">Your changes ({edits.length})</p>
          <ul className="text-xs list-disc pl-5">
            {edits.map((e, i) => (
              <li key={i}>
                {e.op} {e.iri.split(/[#/]/).pop()}
                {e.label ? ` → "${e.label}"` : ""}
                {e.parent ? ` under ${e.parent.split(/[#/]/).pop()}` : ""}{" "}
                <button className="underline" onClick={() => setEdits(edits.filter((_, j) => j !== i))}>
                  undo
                </button>
              </li>
            ))}
          </ul>
          <button className="btn-primary" onClick={apply}>
            Apply the changes
          </button>
        </div>
      )}
      {said && <pre className={`text-xs whitespace-pre-wrap ${said.ok ? "text-emerald-800" : "text-rose-700"}`}>{said.text}</pre>}
    </div>
  );
}

function ClassRow({
  c,
  edits,
  onEdit,
  all,
}: {
  c: OntologyClass;
  edits: Edit[];
  onEdit: (e: Edit) => void;
  all: OntologyClass[];
}) {
  const [mode, setMode] = useState<"" | "rename" | "move">("");
  const [label, setLabel] = useState(c.label);
  const [parent, setParent] = useState("");
  const rejected = edits.some((e) => e.op === "reject");
  return (
    <li className={`py-2 text-sm ${rejected ? "line-through text-stone-400" : ""}`}>
      <div className="flex items-center gap-2">
        <span className="font-medium">{c.label}</span>
        {c.new && <span className="text-xs bg-emerald-100 text-emerald-900 rounded px-1">new</span>}
        <span className="text-xs text-stone-500">under {c.parents.map((p) => p.label).join(", ") || "the top"}</span>
        <span className="ml-auto flex gap-1">
          <button className="btn !py-0.5" onClick={() => onEdit({ op: "reject", iri: c.iri })} disabled={rejected}>
            Reject
          </button>
          <button className="btn !py-0.5" onClick={() => setMode(mode === "rename" ? "" : "rename")}>
            Rename
          </button>
          <button className="btn !py-0.5" onClick={() => setMode(mode === "move" ? "" : "move")}>
            Move
          </button>
        </span>
      </div>
      {c.comment && <p className="text-xs text-stone-500">{c.comment}</p>}
      {mode === "rename" && (
        <div className="flex gap-2 mt-1">
          <input className="input" value={label} onChange={(e) => setLabel(e.target.value)} aria-label="New label" />
          <button
            className="btn"
            onClick={() => {
              onEdit({ op: "rename", iri: c.iri, label });
              setMode("");
            }}
          >
            OK
          </button>
        </div>
      )}
      {mode === "move" && (
        <div className="flex gap-2 mt-1">
          <select className="input" value={parent} onChange={(e) => setParent(e.target.value)} aria-label="New parent">
            <option value="">Choose the new parent…</option>
            {all
              .filter((x) => x.iri !== c.iri)
              .map((x) => (
                <option key={x.iri} value={x.iri}>
                  {x.label}
                </option>
              ))}
          </select>
          <button
            className="btn"
            disabled={!parent}
            onClick={() => {
              onEdit({ op: "move", iri: c.iri, parent });
              setMode("");
            }}
          >
            OK
          </button>
        </div>
      )}
    </li>
  );
}
