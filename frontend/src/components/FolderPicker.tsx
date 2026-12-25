import { useQuery } from "@tanstack/react-query";
import { ChevronRight, Folder, FolderOpen } from "lucide-react";
import { errorText, ingestion } from "../api/client";

/** Choose a folder inside the attached documents or tables folder. Only what
 * Docker attached (YEGI_DOCUMENTS, YEGI_TABLES) can be chosen; links that lead
 * outside are shown and cannot be opened. */
export function FolderPicker({
  root,
  value,
  onChange,
}: {
  root: "documents" | "tables" | "uploads";
  value: string | null;
  onChange: (path: string | null) => void;
}) {
  const at = value ?? "";
  const q = useQuery({ queryKey: ["folders", root, at], queryFn: () => ingestion.folders(root, at), retry: false });
  const parts = at ? at.split("/") : [];
  const f = q.data?.files;
  return (
    <div className="rounded border border-stone-300 bg-white">
      <div className="flex flex-wrap items-center gap-1 px-3 py-2 border-b border-stone-200 text-sm">
        <button className="underline text-stone-700" onClick={() => onChange("")}>
          {root === "uploads" ? "uploaded files" : root}
        </button>
        {parts.map((p, i) => (
          <span key={i} className="flex items-center gap-1">
            <ChevronRight className="h-3 w-3 text-stone-400" />
            <button className="underline text-stone-700" onClick={() => onChange(parts.slice(0, i + 1).join("/"))}>
              {p}
            </button>
          </span>
        ))}
      </div>
      {q.error ? (
        <p className="p-3 text-sm text-rose-700">{errorText(q.error)}</p>
      ) : (
        <>
          <ul className="max-h-48 overflow-y-auto text-sm">
            {(q.data?.folders ?? []).map((d) => (
              <li key={d.name}>
                <button
                  disabled={d.outside}
                  title={d.outside ? "This link leads outside the attached folder" : undefined}
                  onClick={() => onChange(at ? `${at}/${d.name}` : d.name)}
                  className="w-full text-left px-3 py-1.5 flex items-center gap-2 hover:bg-stone-50 disabled:text-stone-400"
                >
                  <Folder className="h-4 w-4" /> {d.name}
                  {d.outside && <span className="text-xs">(outside: not used)</span>}
                </button>
              </li>
            ))}
            {q.data && !q.data.folders.length && <li className="px-3 py-1.5 text-stone-400">no subfolders</li>}
          </ul>
          <div className="px-3 py-2 border-t border-stone-200 text-xs text-stone-600 flex items-center gap-2">
            <FolderOpen className="h-4 w-4" />
            {f
              ? root !== "tables"
                ? `here: ${f.pdf} PDF, ${f.txt} text, ${f.other} other files (not read) — subfolders are included`
                : `here: ${f.tables} table files, ${f.other} other files`
              : "…"}
          </div>
        </>
      )}
    </div>
  );
}
