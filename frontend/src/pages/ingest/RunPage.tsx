import { useState } from "react";
import { useParams } from "react-router-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2, Circle, Loader2, PauseCircle, XCircle } from "lucide-react";
import { errorText, ingestion } from "../../api/client";
import type { RunDetail } from "../../api/ingestTypes";
import { OntologyReview } from "./OntologyReview";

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
                {s.attempts > 1 && <span className="text-xs text-stone-400">attempt {s.attempts}</span>}
                {s.status === "failed" && s.problem && (
                  <span className="text-xs text-rose-700">{s.problem.message.split("\n")[0]}</span>
                )}
              </li>
            ))}
          </ol>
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
              <table className="text-xs w-full">
                <tbody>
                  {r.costs.map((c, i) => (
                    <tr key={i}>
                      <td>{c.stage}</td>
                      <td>{c.model}</td>
                      <td className="text-right">{c.calls}</td>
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
  const waitingWithGpu = run.leased && "gpu_wait_until" in p;
  const tone = run.status === "failed" ? "border-rose-300 bg-rose-50" : "border-amber-300 bg-amber-50";

  return (
    <section className={`rounded-lg border p-4 space-y-3 ${tone}`} aria-label="Waiting for you">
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

      {(run.status === "awaiting user" || waitingWithGpu) && (p.kind === "review" || p.kind === "pause") && (
        <div className="flex flex-wrap items-center gap-3 text-sm">
          {ontologyReview && (
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={applyEdits} onChange={(e) => setApplyEdits(e.target.checked)} />
              Apply the changes found in an uploaded OWL file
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
