import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { errorText, ingestion } from "../../api/client";

const MB = 2 ** 20;
const KINDS = ".pdf,.txt,.csv,.tsv,.json,.jsonl,.ndjson,.parquet";

/** Upload files from this computer into a folder of their own, for documents
 * the attached folder does not have. A run then reads that folder ("uploaded
 * files" above). The uploaded files are the only copy YEGI keeps; the graph
 * keeps what it read from them. */
export function UploadPanel() {
  const client = useQueryClient();
  const q = useQuery({ queryKey: ["uploads"], queryFn: ingestion.uploads, retry: false });
  const [folder, setFolder] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [progress, setProgress] = useState<string | null>(null);
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);

  const send = async () => {
    setSaid(null);
    const failed: string[] = [];
    for (const [i, f] of files.entries()) {
      setProgress(`Uploading ${f.name} (${i + 1} of ${files.length})…`);
      try {
        await ingestion.upload(folder.trim(), f);
      } catch (e) {
        failed.push(`${f.name}: ${errorText(e)}`);
      }
    }
    setProgress(null);
    setFiles([]);
    client.invalidateQueries({ queryKey: ["uploads"] });
    client.invalidateQueries({ queryKey: ["folders", "uploads"] });
    setSaid(
      failed.length
        ? { ok: false, text: `Not uploaded: ${failed.join("; ")}` }
        : { ok: true, text: `Uploaded ${files.length} file(s) to ${folder.trim()}. Choose "uploaded files" above.` },
    );
  };
  const remove = async (name: string, file?: string) => {
    if (!window.confirm(`Delete ${file ? `${name}/${file}` : `the folder ${name}`}? The graph keeps what it read.`)) return;
    try {
      await ingestion.deleteUpload(name, file);
      client.invalidateQueries({ queryKey: ["uploads"] });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
  };
  const largest = q.data ? Math.min(q.data.largest_file, q.data.free ?? q.data.largest_file) : null;
  const tooBig = largest !== null ? files.filter((f) => f.size > largest) : [];

  return (
    <section className="card space-y-3" role="region" aria-label="Upload files">
      <h2 className="font-semibold">Upload files (optional)</h2>
      <p className="text-xs text-stone-600">
        For files not in the attached folder: PDF and text documents, or CSV, JSON and Parquet tables. They go to a
        folder of their own; then choose "uploaded files" above.
        {largest !== null && ` Each file up to ${Math.floor(largest / MB).toLocaleString("en-US")} MB.`}
      </p>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <input
          className="input w-48"
          placeholder="Folder name"
          aria-label="Upload folder name"
          value={folder}
          onChange={(e) => setFolder(e.target.value)}
        />
        <input
          type="file"
          multiple
          accept={KINDS}
          aria-label="Files to upload"
          onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
        />
        <button
          className="btn-primary"
          disabled={!folder.trim() || !files.length || !!progress || tooBig.length > 0}
          onClick={send}
        >
          Upload
        </button>
      </div>
      {tooBig.length > 0 && (
        <p className="text-xs text-rose-700">Too large: {tooBig.map((f) => f.name).join(", ")}</p>
      )}
      {progress && <p className="text-xs text-stone-600">{progress}</p>}
      {said && <p className={`text-xs ${said.ok ? "text-emerald-700" : "text-rose-700"}`}>{said.text}</p>}
      {q.error && <p className="text-xs text-rose-700">{errorText(q.error)}</p>}
      {(q.data?.folders ?? []).map((d) => (
        <details key={d.name} className="text-sm">
          <summary>
            {d.name} — {d.files.length} file(s), {(d.size / MB).toFixed(1)} MB{" "}
            <button className="text-xs underline text-rose-700" onClick={() => remove(d.name)}>
              delete folder
            </button>
          </summary>
          <ul className="pl-4 text-xs">
            {d.files.map((f) => (
              <li key={f.name}>
                {f.name} ({(f.size / MB).toFixed(2)} MB){" "}
                <button className="underline text-rose-700" onClick={() => remove(d.name, f.name)}>
                  delete
                </button>
              </li>
            ))}
          </ul>
        </details>
      ))}
    </section>
  );
}
