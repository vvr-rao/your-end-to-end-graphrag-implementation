import { useState } from "react";
import { useParams } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2, Circle, Loader2, PauseCircle, XCircle } from "lucide-react";
import { errorText, ingestion } from "../../api/client";
import type { PublishAnswer, RunDetail } from "../../api/ingestTypes";
import { OntologyReview } from "./OntologyReview";
import { PrebuiltReview } from "./PrebuiltReview";

const FINAL = new Set(["completed", "completed with warnings", "cancelled", "not started"]);

export function StatusBadge({ status }: { status: string }) {
  const tone =
    status === "awaiting user"
      ? "bg-amber-100 text-amber-900"
      : status === "failed" || status === "not started"
      ? "bg-rose-100 text-rose-900"
      : status === "paused"
      ? "bg-sky-100 text-sky-900"
      : status.startsWith("completed")
      ? "bg-emerald-100 text-emerald-900"
      : "bg-stone-200 text-stone-800";
  return <span className={`text-xs px-2 py-0.5 rounded ${tone}`}>{status}</span>;
}

function StageIcon({ status }: { status: string }) {
  if (status.startsWith("completed") || status === "skipped") return <CheckCircle2 className="h-4 w-4 text-emerald-600" />;
  if (status === "running") return <Loader2 className="h-4 w-4 animate-spin text-stone-600" />;
  if (status === "failed") return <XCircle className="h-4 w-4 text-rose-600" />;
  if (status === "awaiting user") return <PauseCircle className="h-4 w-4 text-amber-600" />;
  return <Circle className="h-4 w-4 text-stone-300" />;
}

const usd = (v: number | null | undefined) => (v === null || v === undefined ? "unknown" : `$${v.toFixed(2)}`);
const tokens = (v: number | null | undefined) => (v === null || v === undefined ? "–" : Number(v).toLocaleString("en-US"));

/** One run: where it is, what it cost, and what it waits for. Closing the
 * browser changes nothing; opening this page again shows the same run. */
export function RunPage() {
  const { id = "" } = useParams();
  const q = useQuery({
    queryKey: ["run", id],
    queryFn: () => ingestion.run(id),
    refetchInterval: (query) => (query.state.data && FINAL.has(query.state.data.status) ? 15000 : 3000),
    retry: false,
  });
  if (q.error) return <p className="text-sm text-rose-700">{errorText(q.error)}</p>;
  if (!q.data) return <p className="text-sm text-stone-500">Loading…</p>;
  const r = q.data;
  if (!r.stages) {
    return (
      <div className="card space-y-2">
        <h1 className="text-lg font-semibold">
          Run <code>{r.id}</code> <StatusBadge status={r.status} />
        </h1>
        {r.status === "starting" ? (
          <p className="text-sm text-stone-600">Planning the run: counting documents and checking this computer…</p>
        ) : (
          <pre className="text-xs whitespace-pre-wrap text-rose-800">{r.problem?.message}</pre>
        )}
      </div>
    );
  }
  return (
    <div className="space-y-5">
      <header className="flex items-center gap-3 flex-wrap">
        <h1 className="text-xl font-semibold">
          Run <code>{r.id}</code>
        </h1>
        <StatusBadge status={r.status} />
        <span className="text-sm text-stone-500">{r.mode}</span>
        <RunControls run={r} />
      </header>
      <ProblemPanel run={r} />
      <div className="grid md:grid-cols-[2fr_1fr] gap-5">
        <section className="card" aria-label="Steps">
          <h2 className="font-semibold mb-2">Steps</h2>
          <ol className="space-y-1">
            {r.stages.map((s) => (
              <li key={s.name} className="flex items-start gap-2 text-sm">
                <StageIcon status={s.status} />
                <span className={s.status === "pending" ? "text-stone-400" : ""}>{s.name}</span>
                {s.started_at && (
                  <span className="text-xs text-stone-500" title="Wall time of this step">
                    {took(s.started_at, s.finished_at)}
                  </span>
                )}
                {s.attempts > 1 && <span className="text-xs text-stone-400">attempt {s.attempts}</span>}
                {s.status === "failed" && s.problem && (
                  <span className="text-xs text-rose-700">{s.problem.message.split("\n")[0]}</span>
                )}
              </li>
            ))}
          </ol>
          <RequestsAtATime run={r} />
        </section>
        <section className="card space-y-3" aria-label="Costs">
          <h2 className="font-semibold">Costs</h2>
          <dl className="text-sm grid grid-cols-2 gap-1">
            <dt className="text-stone-500">Limit</dt>
            <dd>{r.budget.cap === null ? "none" : usd(r.budget.cap)}</dd>
            <dt className="text-stone-500">Spent</dt>
            <dd>{usd(r.costs.reduce((a, c) => a + (c.usd ?? 0), 0))}</dd>
            <dt className="text-stone-500">Held for open requests</dt>
            <dd>{usd(r.budget.held)}</dd>
            {r.budget.uncertain_calls > 0 && (
              <>
                <dt className="text-amber-700">Uncertain</dt>
                <dd className="text-amber-700">
                  {r.budget.uncertain_calls} requests, at most {usd(r.budget.uncertain)}
                </dd>
              </>
            )}
          </dl>
          {r.gpus.length > 0 && (
            <div className="text-sm space-y-1">
              <h3 className="font-medium">GPUs</h3>
              {r.gpus.map((g, i) => (
                <p key={i}>
                  {g.provider} {g.label}: {g.state}, {g.so_far !== null && g.so_far !== undefined ? `${usd(g.so_far)} so far` : usd(g.usd)}
                  {g.deadline && <span className="text-xs text-stone-500"> (ends by {new Date(g.deadline).toLocaleTimeString()})</span>}
                </p>
              ))}
            </div>
          )}
          {r.costs.length > 0 && (
            <details>
              <summary className="text-sm cursor-pointer">By step and model</summary>
              <table className="text-xs w-full" aria-label="Costs and tokens by step and model">
                <thead>
                  <tr className="text-stone-500 text-left">
                    <th>Step</th>
                    <th>Model</th>
                    <th className="text-right">Requests</th>
                    <th className="text-right">Input tokens</th>
                    <th className="text-right" title="Part of the input tokens, served from the provider's cache">
                      of which cached
                    </th>
                    <th className="text-right">Output tokens</th>
                    <th className="text-right">Cost</th>
                  </tr>
                </thead>
                <tbody>
                  {r.costs.map((c, i) => (
                    <tr key={i}>
                      <td>{c.stage}</td>
                      <td>{c.model}</td>
                      <td className="text-right">{c.calls}</td>
                      <td className="text-right">{tokens(c.input_tokens)}</td>
                      <td className="text-right">{c.cached_unknown && !c.cached_tokens ? "not recorded" : tokens(c.cached_tokens)}</td>
                      <td className="text-right">{tokens(c.output_tokens)}</td>
                      <td className="text-right">{usd(c.usd)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}
          {Object.keys(r.items).length > 0 && (
            <p className="text-xs text-stone-500">
              Files: {Object.entries(r.items).map(([k, v]) => `${v} ${k}`).join(", ")}
            </p>
          )}
        </section>
      </div>
      {!!r.plan.testset && r.stages.some((s) => s.name === "eval-questions" && s.status.startsWith("completed")) && (
        <EvaluationResults run={r} />
      )}
      {r.status.startsWith("completed") && <PublishToServer run={r} />}
      <section className="card" aria-label="Events">
        <h2 className="font-semibold mb-2">What happened</h2>
        <ul className="text-sm space-y-1 max-h-80 overflow-y-auto">
          {r.events.map((e, i) => (
            <li key={i} className="flex gap-2">
              <span className="text-xs text-stone-400 w-36 shrink-0">{new Date(e.at).toLocaleString()}</span>
              {e.stage && <span className="text-xs text-stone-500 shrink-0">{e.stage}</span>}
              <span className="whitespace-pre-wrap">{e.message}</span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`);

/** The run's test set: how often the right documents and the expected text were
 * found, and every question with its answer. */
/** Wall time of a step's last attempt, as "12 m 05 s"; a working step counts up to now. */
export function took(start: string, end: string | null, now = Date.now()): string {
  const seconds = Math.max(0, Math.round(((end ? Date.parse(end) : now) - Date.parse(start)) / 1000));
  return seconds >= 60 ? `${Math.floor(seconds / 60)} m ${String(seconds % 60).padStart(2, "0")} s` : `${seconds} s`;
}

// The `concurrency:` settings each step uses (backend/app/ingestion/concurrency.py, USED_IN).
const STEP_SETTINGS: Record<string, string[]> = {
  "expand-ontology": ["summarization", "chunk_classification", "class_proposal", "dedup"],
  "preview-subset": ["summarization"],
  "register-documents": ["summarization"],
  "extract-entities": ["entity_extraction"],
  "load-tables": ["table_profile", "table_refine", "table_sql"],
  "generate-artifacts": ["artifact_generation"],
  "eval-questions": ["evaluation"],
};

function RequestsAtATime({ run }: { run: RunDetail }) {
  const req = run.requests;
  const working = run.stages.find((s) => s.status === "running")?.name;
  if (!req || !working) return null;
  const settings = STEP_SETTINGS[working.replace(/^test: /, "")] ?? [];
  const values = settings.filter((k) => k in req.values);
  const models = req.now && req.now.stage === working ? Object.entries(req.now.models) : [];
  if (!values.length && !models.length) return null;
  return (
    <div className="mt-3 text-xs text-stone-600 space-y-1" role="region" aria-label="Requests at a time">
      {!!values.length && (
        <p>
          Most at once this computer allows in {working}:{" "}
          {values.map((k) => `${k.replace(/_/g, " ")} ${req.values[k]}`).join(", ")}
        </p>
      )}
      {models.map(([model, m]) => {
        const timed = Object.entries(m.measured ?? {}).map(
          ([task, t]) => `${task} ${t.seconds} s and ${(t.tokens_in + t.tokens_out).toLocaleString()} tokens a request`,
        );
        return (
          <p key={model}>
            {model}: {m.in_flight} waiting for a reply, up to {m.allowed ?? "all"} at once now
            {m.start != null && ` (started at ${m.start}`}
            {m.start != null && m.target != null && `; 70% of its limits allows ${m.target}`}
            {m.start != null && ")"}
            {!!timed.length && `; measured: ${timed.join("; ")}`}
            {m.refusals > 0 && <span className="text-amber-800">; {m.refusals} refused with 429</span>}
            {m.reason && <span className="text-amber-800">; lowered because {m.reason}</span>}
            {m.waiting_seconds > 0 ? `; next request in ${Math.ceil(m.waiting_seconds)} s` : ""}
          </p>
        );
      })}
    </div>
  );
}

function EvaluationResults({ run }: { run: RunDetail }) {
  const q = useQuery({ queryKey: ["evaluation", run.id], queryFn: () => ingestion.evaluation(run.id), retry: false });
  if (q.error) return <p className="text-sm text-rose-700">{errorText(q.error)}</p>;
  if (!q.data) return null;
  const { summary, questions } = q.data;
  const k = summary.k ?? 10;
  const retrieval = summary.retrieval ?? {};
  const answers = summary.answers ?? null;
  return (
    <section className="card space-y-3" aria-label="Evaluation">
      <h2 className="font-semibold">Evaluation: {q.data.testset}</h2>
      <dl className="grid grid-cols-2 md:grid-cols-4 gap-2 text-sm">
        <div>
          <dt className="text-stone-500">Questions</dt>
          <dd>{summary.questions ?? questions.length}</dd>
        </div>
        <div>
          <dt className="text-stone-500">Right documents found (in the top {k})</dt>
          <dd>{pct(retrieval[`recall@${k}`])}</dd>
        </div>
        <div>
          <dt className="text-stone-500">Expected text in the answer</dt>
          <dd>{pct(answers?.answer_in_reply)}</dd>
        </div>
        <div>
          <dt className="text-stone-500">Cost</dt>
          <dd>{usd(summary.cost_usd)}</dd>
        </div>
      </dl>
      <details>
        <summary className="text-sm cursor-pointer">Each question</summary>
        <table className="text-xs w-full" aria-label="Questions">
          <thead>
            <tr className="text-left text-stone-500">
              <th>Question</th>
              <th>Answer</th>
              <th className="text-right">Documents found</th>
              <th className="text-right">Expected text</th>
            </tr>
          </thead>
          <tbody>
            {questions.map((x, i) => (
              <tr key={x.id ?? i} className="align-top border-t border-stone-100">
                <td className="pr-2 py-1">{x.question}</td>
                <td className="pr-2 whitespace-pre-wrap">{x.answer || "–"}</td>
                <td className="text-right" title={x.gold_missed.length ? `Missed: ${x.gold_missed.join(", ")}` : ""}>
                  {pct(x.recall)}
                </td>
                <td className="text-right">{pct(x.answer_in_reply)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
}

function useAct(run: RunDetail) {
  const client = useQueryClient();
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  const act = async (action: string, body?: Record<string, unknown>) => {
    setBusy(true);
    setSaid(null);
    try {
      const r = await ingestion.act(run.id, action, body);
      setSaid({ ok: true, text: r.output ?? "Done. The run continues." });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    } finally {
      setBusy(false);
      client.invalidateQueries({ queryKey: ["run", run.id] });
    }
  };
  return { act, busy, said };
}

function Said({ said }: { said: { ok: boolean; text: string } | null }) {
  if (!said) return null;
  return <pre className={`text-xs whitespace-pre-wrap ${said.ok ? "text-emerald-800" : "text-rose-700"}`}>{said.text}</pre>;
}

function RunControls({ run }: { run: RunDetail }) {
  const { act, busy, said } = useAct(run);
  const final = FINAL.has(run.status);
  return (
    <div className="ml-auto flex items-center gap-2">
      {run.status === "running" && (
        <button className="btn" disabled={busy} onClick={() => act("pause")}>
          Pause
        </button>
      )}
      {!final && (
        <button
          className="btn"
          disabled={busy}
          onClick={() => {
            if (window.confirm("Cancel this run? Its working copy is removed; the live graph is not changed.")) act("cancel");
          }}
        >
          Cancel
        </button>
      )}
      {run.status.startsWith("completed") && !!run.state.published && (
        <button
          className="btn"
          disabled={busy}
          onClick={() => {
            if (window.confirm("Put the graph from before this run back?")) act("rollback");
          }}
        >
          Undo this run
        </button>
      )}
      <Said said={said} />
    </div>
  );
}

/** The chosen subset, or what the test cost and the rest of the run estimated
 * again from it: what to look at before approving. */
function ReviewDetails({ run }: { run: RunDetail }) {
  const q = useQuery({ queryKey: ["review", run.id, run.problem?.stage], queryFn: () => ingestion.review(run.id), retry: false });
  if (q.error) return <p className="text-xs text-rose-700">{errorText(q.error)}</p>;
  if (!q.data) return <p className="text-xs text-stone-500">Loading the details…</p>;
  const d = q.data;
  if (d.kind === "subset") {
    return (
      <div className="space-y-2 text-sm" role="region" aria-label="The chosen subset">
        <p>
          {d.chosen.length} of {d.documents ?? "?"} documents are chosen
          {Object.keys(d.by_reason).length > 0 &&
            ` (${Object.entries(d.by_reason)
              .map(([k, n]) => `${n} ${REASON[k] ?? k}`)
              .join(", ")})`}
          .
        </p>
        {d.saving && (
          <p>
            Building the ontology from them: about {usd(d.saving.ontology_chosen_usd)} instead of{" "}
            {usd(d.saving.ontology_all_documents_usd)} for all documents, so about {usd(d.saving.saves_usd)} less (
            {Math.round(d.saving.chosen_share_of_tokens * 100)}% of the text). Time saved: {d.saving.time}. The whole corpus is
            still loaded into the graph.
          </p>
        )}
        {d.clustering?.meaning && (
          <p className="text-xs text-stone-600">
            Clustering: {d.clustering.verdict} — {d.clustering.meaning}. {d.clustering.advice}
          </p>
        )}
        <details open>
          <summary className="cursor-pointer">Chosen ({d.chosen.length})</summary>
          <table className="text-xs w-full">
            <tbody>
              {d.chosen.map((c) => (
                <tr key={c.path}>
                  <td>{c.path}</td>
                  <td className="text-stone-500">{c.type}</td>
                  <td>{c.reasons.map((r) => REASON[r.startsWith("type-coverage") ? "type-coverage" : r] ?? r).join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
        <details>
          <summary className="cursor-pointer">Left out ({d.left_out.length})</summary>
          <table className="text-xs w-full">
            <tbody>
              {d.left_out.map((c) => (
                <tr key={c.path}>
                  <td>{c.path}</td>
                  <td className="text-stone-500">{c.type}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
        <p className="text-xs text-stone-500">
          Outlier cutoff now {d.outlier_sigma ?? "?"}: a lower value keeps more unusual documents. Choosing again makes no
          new summaries.
        </p>
      </div>
    );
  }
  const over = d.limit_usd !== null && d.projected_total_usd > d.limit_usd;
  return (
    <div className="space-y-1 text-sm" role="region" aria-label="The test run">
      <p>
        The test ran on {d.documents.length} documents and cost {usd(d.test_spent_usd)} (estimated{" "}
        {usd(d.test_estimate_usd)}).
      </p>
      <p>
        The rest of the run, estimated again from the test: about {usd(d.rest_revised_usd)} (before the test:{" "}
        {usd(d.rest_estimate_usd)}). With {usd(d.spent_usd)} spent so far, the whole run comes to about{" "}
        {usd(d.projected_total_usd)}
        {d.limit_usd !== null ? ` of the ${usd(d.limit_usd)} limit` : " (no limit)"}.
      </p>
      {over && (
        <p className="text-rose-700">
          That is more than the limit: the run would pause before the end. Continue with a higher limit, or reject the test
          and change the settings.
        </p>
      )}
      {d.unknown_prices.length > 0 && (
        <p className="text-xs text-amber-800">Not in the estimate (no known price): {d.unknown_prices.join(", ")}.</p>
      )}
      <details>
        <summary className="cursor-pointer text-xs">Documents in the test</summary>
        <ul className="text-xs list-disc pl-5">
          {d.documents.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

/** The data tables' metadata, one Markdown file per table: read it, change a
 * description or a query's ```json spec, save. Changes are checked when the
 * review is approved with "check and apply". */
function TableMetadataReview({ run }: { run: RunDetail }) {
  const client = useQueryClient();
  const q = useQuery({ queryKey: ["table-metadata", run.id], queryFn: () => ingestion.tableMetadata(run.id), retry: false });
  const [open, setOpen] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  if (q.error) return <p className="text-xs text-rose-700">{errorText(q.error)}</p>;
  if (!q.data) return <p className="text-xs text-stone-500">Loading the table metadata…</p>;
  const save = async (name: string) => {
    try {
      await ingestion.saveTableMetadata(run.id, name, draft);
      setSaid({ ok: true, text: `Saved ${name}. It is checked when you approve with "check and apply".` });
      setOpen(null);
      client.invalidateQueries({ queryKey: ["table-metadata", run.id] });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    }
  };
  return (
    <div className="space-y-2 text-sm" role="region" aria-label="Table metadata review">
      <p className="text-xs text-stone-600">
        One file per data table, in <code>{q.data.folder}</code>: its columns, and the queries answers may use. Edit
        descriptions, or a query's <code>```json</code> spec (the <code>```sql</code> is made from it). Column names and
        types are fixed by the loaded table.
      </p>
      <ul className="space-y-1">
        {q.data.files.map((f) => (
          <li key={f.name} className="border border-stone-200 rounded p-2 bg-white">
            <div className="flex items-center gap-2">
              <span className="font-medium">{f.table}</span>
              {f.changed && <span className="text-xs text-amber-800">changed</span>}
              <button
                className="btn !py-0.5 ml-auto"
                onClick={() => {
                  setOpen(open === f.name ? null : f.name);
                  setDraft(f.text);
                }}
              >
                {open === f.name ? "Close" : "Open"}
              </button>
            </div>
            {open === f.name && (
              <div className="space-y-1 mt-2">
                <textarea
                  className="input font-mono text-xs w-full h-96"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  aria-label={`Metadata of ${f.table}`}
                />
                <button className="btn-primary !py-0.5" onClick={() => save(f.name)} disabled={draft === f.text}>
                  Save
                </button>
              </div>
            )}
          </li>
        ))}
      </ul>
      <Said said={said} />
    </div>
  );
}

const REASON: Record<string, string> = {
  "cluster-representative": "closest to the centre of a group",
  "type-coverage": "covers its document type",
  outlier: "unlike the others (outlier)",
};

/** Which review a run waits for, in words: the first ontology review comes before
 * any class is added, which a user did not expect. */
const REVIEW_TITLES: Record<string, string> = {
  "review-merged-ontology": "Merged ontology: before expansion, so no new classes yet",
  "review-subset": "Documents chosen to propose new classes",
  "review-expanded-ontology": "Expanded ontology: the new classes from your documents",
  "review-test": "Test run: results on the first documents",
  "review-table-metadata": "Data tables: their columns and stored queries",
  "review-table-classes": "New classes for the data tables",
  "review-prebuilt": "Prebuilt ontology: the classes kept from the documents, before they are saved",
};

function ProblemPanel({ run }: { run: RunDetail }) {
  const { act, busy, said } = useAct(run);
  const [limit, setLimit] = useState("");
  const [hours, setHours] = useState("");
  const [unprotected, setUnprotected] = useState(false);
  const [acceptFolder, setAcceptFolder] = useState(false);
  const [applyEdits, setApplyEdits] = useState(false);
  const [sigma, setSigma] = useState("");
  const p = run.problem;
  if (!p || FINAL.has(run.status)) return null;
  const stage = p.stage ?? "";
  const ontologyReview = p.kind === "review" && (stage.endsWith("ontology") || stage === "review-table-classes");
  const tableReview = p.kind === "review" && stage === "review-table-metadata";
  const waitingWithGpu = run.leased && "gpu_wait_until" in p;
  const tone = run.status === "failed" ? "border-rose-300 bg-rose-50" : "border-amber-300 bg-amber-50";

  const title = p.kind === "review" ? REVIEW_TITLES[stage] : undefined;

  return (
    <section className={`rounded-lg border p-4 space-y-3 ${tone}`} aria-label="Waiting for you">
      {title && (
        <h2 className="font-semibold">
          {title}
        </h2>
      )}
      <p className="flex items-start gap-2 text-sm">
        <AlertTriangle className="h-4 w-4 mt-0.5 shrink-0" />
        <span className="whitespace-pre-wrap">{p.message}</span>
      </p>
      {waitingWithGpu && (
        <p className="text-xs text-stone-600">
          The GPU is kept until {new Date(Number(p.gpu_wait_until) * 1000).toLocaleTimeString()}; approve before then and
          the run keeps it.
        </p>
      )}

      {run.status === "awaiting user" && p.kind === "gpu" && (
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <label className="flex items-center gap-2">
            Most hours
            <input className="input w-24" type="number" min={0.1} step="any" value={hours} onChange={(e) => setHours(e.target.value)} />
          </label>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={unprotected} onChange={(e) => setUnprotected(e.target.checked)} />
            Rent without the watchdog (only this rental)
          </label>
          <button
            className="btn-primary"
            disabled={busy}
            onClick={() => act("approve", { ...(hours ? { gpu_hours: Number(hours) } : {}), unprotected })}
          >
            Approve this GPU rental
          </button>
        </div>
      )}

      {ontologyReview && <OntologyReview run={run} />}
      {tableReview && <TableMetadataReview run={run} />}
      {p.kind === "review" && stage === "review-prebuilt" && <PrebuiltReview run={run} />}
      {p.kind === "review" && (stage === "review-subset" || stage === "review-test") && <ReviewDetails run={run} />}

      {(run.status === "awaiting user" || waitingWithGpu) && (p.kind === "review" || p.kind === "pause") && (
        <div className="flex flex-wrap items-center gap-3 text-sm">
          {ontologyReview && (
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={applyEdits} onChange={(e) => setApplyEdits(e.target.checked)} />
              Check and apply my changes (from the uploaded OWL file)
            </label>
          )}
          {tableReview && (
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={applyEdits} onChange={(e) => setApplyEdits(e.target.checked)} />
              Check and apply my changes to the table metadata
            </label>
          )}
          <button className="btn-primary" disabled={busy} onClick={() => act("approve", { apply_edits: applyEdits })}>
            Approve
          </button>
          {stage === "review-test" && (
            <button
              className="btn"
              disabled={busy}
              onClick={() => {
                if (window.confirm("Reject the test? Its results are discarded and the test runs again (change Settings first if you want it different)."))
                  act("reject-test");
              }}
            >
              Reject the test
            </button>
          )}
          {stage === "review-subset" && (
            <span className="flex items-center gap-2">
              <input
                className="input w-24"
                type="number"
                step="any"
                min={0.1}
                placeholder="sigma"
                value={sigma}
                onChange={(e) => setSigma(e.target.value)}
                aria-label="Outlier sigma"
              />
              <button className="btn" disabled={busy || !sigma} onClick={() => act("preview-again", { outlier_sigma: Number(sigma) })}>
                Choose the subset again
              </button>
            </span>
          )}
        </div>
      )}

      {(run.status === "paused" || run.status === "failed") && (
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <label className="flex items-center gap-2">
            New limit (USD, optional)
            <input className="input w-28" type="number" min={0.01} step="any" value={limit} onChange={(e) => setLimit(e.target.value)} />
          </label>
          {p.kind === "source" && (
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={acceptFolder} onChange={(e) => setAcceptFolder(e.target.checked)} />
              The folder was attached again: check its files and continue
            </label>
          )}
          <button
            className="btn-primary"
            disabled={busy}
            onClick={() =>
              act("resume", { ...(limit ? { max_cost_usd: Number(limit) } : {}), accept_folder: acceptFolder })
            }
          >
            Continue
          </button>
        </div>
      )}

      {run.budget.uncertain_calls > 0 && !run.leased && (
        <div className="flex flex-wrap items-center gap-3 text-sm">
          <span>
            {run.budget.uncertain_calls} requests lost their reply; they may have been charged (at most{" "}
            {usd(run.budget.uncertain)}). Check the provider's usage page, then:
          </span>
          <button className="btn" disabled={busy} onClick={() => act("resolve", { charged: true })}>
            They were charged
          </button>
          <button className="btn" disabled={busy} onClick={() => act("resolve", { charged: false })}>
            Not charged
          </button>
        </div>
      )}
      <Said said={said} />
    </section>
  );
}

/** Publish this run's graph to the server in YEGI_SERVER_DATABASE_URL (.env):
 * first what would be sent and the checks, then the user's own yes. */
function PublishToServer({ run }: { run: RunDetail }) {
  const client = useQueryClient();
  const server = useQuery({ queryKey: ["server"], queryFn: ingestion.server, retry: false, refetchInterval: 15_000 });
  const [report, setReport] = useState<PublishAnswer | null>(null);
  const [inPlace, setInPlace] = useState(false);
  const [privateOk, setPrivateOk] = useState(false);
  const [busy, setBusy] = useState(false);
  const [said, setSaid] = useState<{ ok: boolean; text: string } | null>(null);
  if (!server.data) return null;
  if (!server.data.configured) {
    return (
      <section className="card space-y-1" aria-label="Publish to a server">
        <h2 className="font-semibold">Publish to a server</h2>
        <p className="text-sm text-stone-600">
          To use this graph on a server (such as Render with Supabase), put the server's database address in .env as{" "}
          <code>YEGI_SERVER_DATABASE_URL</code>, run <code>docker compose up -d</code>, then reload this page.
          Settings → Ingestion → Server checks the server and says exactly what to do.
        </p>
      </section>
    );
  }
  const ask = async (dryRun: boolean) => {
    setBusy(true);
    setSaid(null);
    try {
      const r = await ingestion.publish(run.id, { dry_run: dryRun, replace_in_place: inPlace, private_confirmed: privateOk });
      setReport(r);
      if (r.started) setSaid({ ok: true, text: "Publishing: its steps appear under What happened." });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    } finally {
      setBusy(false);
      client.invalidateQueries({ queryKey: ["run", run.id] });
      client.invalidateQueries({ queryKey: ["server"] });
    }
  };
  const rollBack = async () => {
    if (!window.confirm("Switch CHAT on the server back to its earlier graph? The newer one is kept.")) return;
    setBusy(true);
    try {
      const r = await ingestion.serverRollback();
      setSaid({ ok: true, text: r.output });
    } catch (e) {
      setSaid({ ok: false, text: errorText(e) });
    } finally {
      setBusy(false);
      client.invalidateQueries({ queryKey: ["server"] });
    }
  };
  const checked = !!report && !report.started;
  const ready = checked && report.refusals.length === 0;
  const ocre = (report?.ocre_classes ?? 0) > 0;
  return (
    <section className="card space-y-3" aria-label="Publish to a server">
      <h2 className="font-semibold">Publish to a server</h2>
      {server.data.error ? (
        <p className="text-sm text-rose-700">{server.data.error}</p>
      ) : (
        <p className="text-sm text-stone-600">
          The server now has {server.data.documents ?? "no"} documents in its graph
          {server.data.previous ? "; an earlier graph is kept for Roll back" : ""}.
        </p>
      )}
      <label className="flex items-center gap-2 text-sm">
        <input type="checkbox" checked={inPlace} onChange={(e) => { setInPlace(e.target.checked); setReport(null); }} />
        Replace in place (only when two copies do not fit: CHAT pauses, and Roll back is a restore of the backup)
      </label>
      <div className="flex flex-wrap items-center gap-2">
        <button className="btn" disabled={busy || server.data.publishing} onClick={() => ask(true)}>
          Check what would be sent
        </button>
        {server.data.previous && (
          <button className="btn" disabled={busy || server.data.publishing} onClick={rollBack}>
            Roll back the server
          </button>
        )}
      </div>
      {report && <pre className="text-xs whitespace-pre-wrap bg-stone-50 rounded p-2" aria-label="What would be sent">{report.text}</pre>}
      {checked && ocre && (
        <label className="flex items-start gap-2 text-sm text-rose-800">
          <input type="checkbox" checked={privateOk} onChange={(e) => { setPrivateOk(e.target.checked); setReport(null); }} />
          Only I and people I trust with a private copy can use this deployment, and its token is not shared publicly.
        </label>
      )}
      {ready && (
        <div className="space-y-2 rounded border border-amber-300 bg-amber-50 p-3">
          <p className="text-sm">
            Publishing writes to the server: it backs the server up first (the backup holds its conversations), then
            replaces its graph. Its conversations, saved answers and CHAT settings stay.
          </p>
          <button
            className="btn-primary"
            disabled={busy}
            onClick={() => window.confirm("Publish this graph to the server now?") && ask(false)}
          >
            Publish to the server
          </button>
        </div>
      )}
      {said && <pre className={`text-xs whitespace-pre-wrap ${said.ok ? "text-emerald-800" : "text-rose-700"}`}>{said.text}</pre>}
    </section>
  );
}
