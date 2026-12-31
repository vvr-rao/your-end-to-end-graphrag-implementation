import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2 } from "lucide-react";
import { ApiError, errorText, ingestion } from "../../api/client";
import type { Decision, Mode, PlanAnswer, RunOptions } from "../../api/ingestTypes";
import { FolderPicker } from "../../components/FolderPicker";
import { UploadPanel } from "./UploadPanel";
import { SettingRow } from "../../components/SettingsDialog";
import { LoadingSpinner } from "../../components/LoadingSpinner";
import { GUIDANCE, type Guidance } from "./guidance";

const SOURCE: Record<string, string> = { "this run": "this run", settings: "Settings", rule: "automatic" };
const LABEL: Record<string, string> = {
  ontology_mode: "Ontology",
  corpus: "Documents new classes come from",
  pdf_tables: "Tables inside PDFs",
  table_mining: "Table mining (financial documents)",
  classes_from_tables: "Classes for the data tables",
  where: "Where the graph will be used",
};

/** A new run. CHOOSE FOR ME decides what it can and stops where it must ask;
 * GUIDED asks every choice. Both ask for the spending limit, next to the
 * estimate: a saved amount is only suggested. Nothing starts before Start. */
export function NewRunPage() {
  const navigate = useNavigate();
  const settings = useQuery({ queryKey: ["ingestion-settings"], queryFn: ingestion.settings, retry: false });
  const ontologies = useQuery({ queryKey: ["ontologies"], queryFn: ingestion.ontologies, retry: false });
  const info = useQuery({ queryKey: ["ingestion-info"], queryFn: ingestion.info, retry: false });
  const testsets = useQuery({ queryKey: ["testsets"], queryFn: ingestion.testsets, retry: false });
  const prebuilts = useQuery({ queryKey: ["prebuilt"], queryFn: ingestion.prebuilt, retry: false });
  const [prebuilt, setPrebuilt] = useState<string>("");
  const [noPrebuilt, setNoPrebuilt] = useState(false);
  // "Reprocess failed" on the Documents page opens this page on the last run's folders.
  const [params] = useSearchParams();
  const again = { documents: params.get("documents"), tables: params.get("tables") };

  const [mode, setMode] = useState<Mode>("choose-for-me");
  const [useDocs, setUseDocs] = useState(again.tables === null || again.documents !== null);
  const [docs, setDocs] = useState<string | null>(again.documents ?? "");
  const [useTables, setUseTables] = useState(again.tables !== null);
  const [tables, setTables] = useState<string | null>(again.tables ?? "");
  const [docsRoot, setDocsRoot] = useState<"documents" | "uploads">("documents");
  const [overrides, setOverrides] = useState<Record<string, unknown>>({});
  const [tablesRoot, setTablesRoot] = useState<"tables" | "uploads">("tables");
  const [testset, setTestset] = useState<string>("");
  const [ontology, setOntology] = useState<"kept" | "core" | "folder" | "current" | "prebuilt">("core");
  const [folder, setFolder] = useState<string>("");
  const [keptConfirmed, setKeptConfirmed] = useState(false);
  const [choices, setChoices] = useState<Partial<RunOptions>>({});
  const [plan, setPlan] = useState<PlanAnswer | null>(null);
  const [planning, setPlanning] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [limit, setLimit] = useState<string>("");
  const [noLimit, setNoLimit] = useState(false);
  const [starting, setStarting] = useState(false);

  const stored = useMemo(
    () => Object.fromEntries((settings.data?.settings ?? []).map((s) => [s.key, s.value])),
    [settings.data],
  );
  const kept = stored["ingestion.keep_ontology"] as { folder: string; sha256: string } | null | undefined;
  const keptNow = kept ? ontologies.data?.find((o) => o.name === kept.folder) : undefined;
  const keptChanged = !!kept && !!ontologies.data && (!keptNow || keptNow.sha256 !== kept.sha256);
  const suggested = (stored["ingestion.max_cost_usd"] as number | null) ?? plan?.saved_limit ?? null;

  useEffect(() => {
    if (kept) setOntology("kept");
  }, [kept?.folder]); // eslint-disable-line react-hooks/exhaustive-deps

  const options: RunOptions = {
    mode,
    documents: useDocs ? docs ?? "" : null,
    tables: useTables ? tables ?? "" : null,
    documents_root: docsRoot,
    tables_root: tablesRoot,
    ontology: ontology === "kept" ? "folder" : ontology,
    ontology_folder: ontology === "kept" ? kept?.folder : ontology === "folder" ? folder : null,
    prebuilt: ontology === "prebuilt" ? prebuilt || null : null,
    ...(ontology === "core" && mode === "choose-for-me" && noPrebuilt ? { no_prebuilt: true } : {}),
    testset: testset || null,
    ...choices,
    // CHOOSE FOR ME uses a prebuilt ontology as it is; an answer given in GUIDED before does not count.
    ...(ontology === "prebuilt" && mode === "choose-for-me" ? { ontology_mode: null, corpus: null } : {}),
    ...(mode === "guided" && Object.keys(overrides).length ? { overrides } : {}),
  };
  // Any change makes the plan out of date: it is made again before a start.
  useEffect(() => setPlan(null), [JSON.stringify(options)]); // eslint-disable-line react-hooks/exhaustive-deps

  const makePlan = async () => {
    setPlanning(true);
    setProblem(null);
    try {
      const answer = await ingestion.plan(options);
      if (answer.error) setProblem(answer.error);
      setPlan(answer);
    } catch (e) {
      setProblem(errorText(e));
    } finally {
      setPlanning(false);
    }
  };

  const [anyway, setAnyway] = useState<string | null>(null);
  const start = async (startAnyway = false) => {
    setStarting(true);
    setProblem(null);
    setAnyway(null);
    try {
      const r = await ingestion.start({
        ...options,
        ...(startAnyway ? { start_anyway: true } : {}),
        ...(noLimit ? { no_cost_limit: true } : { max_cost_usd: Number(limit) }),
      });
      navigate(`/ingest/runs/${r.run}`);
    } catch (e) {
      // The server checked the limit against the plan's lowest working one.
      if (e instanceof ApiError && e.status === 409 && e.body.includes("below_lowest_limit")) setAnyway(errorText(e));
      else setProblem(errorText(e));
      setStarting(false);
    }
  };

  const ready = plan && !plan.error && !plan.questions?.length;
  const limitOk = noLimit ? mode === "guided" : Number(limit) > 0;
  // With no separate tables folder, its top is the documents folder: a subfolder must be chosen.
  const sharedTop =
    useTables && tablesRoot === "tables" && !!info.data && !info.data.tables_separate && !(tables ?? "");
  const lowest = plan?.lowest_limit ?? null;
  const belowLowest = !noLimit && !!lowest && Number(limit) > 0 && Number(limit) < lowest.usd;
  const blockedByKept = ontology === "kept" && keptChanged && !keptConfirmed;

  return (
    <div className="space-y-5 max-w-3xl">
      <h1 className="text-xl font-semibold">New run</h1>

      <section className="card space-y-3">
        <h2 className="font-semibold">How</h2>
        <div className="flex gap-2" role="radiogroup" aria-label="Mode">
          {(["choose-for-me", "guided"] as Mode[]).map((m) => (
            <button
              key={m}
              role="radio"
              aria-checked={mode === m}
              onClick={() => setMode(m)}
              className={mode === m ? "btn-primary" : "btn"}
            >
              {m === "choose-for-me" ? "CHOOSE FOR ME" : "GUIDED"}
            </button>
          ))}
        </div>
        <p className="text-sm text-stone-600">
          {mode === "choose-for-me"
            ? "YEGI chooses what it can by fixed rules and shows why. It still stops for every review, for a GPU rental and for its spending limit."
            : "You choose each step; YEGI shows what it would choose."}
        </p>
      </section>

      <section className="card space-y-3">
        <h2 className="font-semibold">What to read</h2>
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={useDocs} onChange={(e) => setUseDocs(e.target.checked)} /> Documents (PDF and
          text)
        </label>
        {useDocs && (
          <>
            <From
              what="documents"
              value={docsRoot}
              attached="documents"
              onChange={(r) => {
                setDocsRoot(r as "documents" | "uploads");
                setDocs("");
              }}
            />
            <FolderPicker root={docsRoot} value={docs} onChange={setDocs} />
          </>
        )}
        <label className="flex items-center gap-2 text-sm">
          <input type="checkbox" checked={useTables} onChange={(e) => setUseTables(e.target.checked)} /> Data tables (CSV,
          JSON, Parquet)
        </label>
        {useTables && (
          <>
            <From
              what="tables"
              value={tablesRoot}
              attached="tables"
              onChange={(r) => {
                setTablesRoot(r as "tables" | "uploads");
                setTables("");
              }}
            />
            {tablesRoot === "tables" && info.data && !info.data.tables_separate && (
              <p className={`text-xs ${sharedTop ? "text-rose-700" : "text-stone-500"}`}>
                No separate tables folder is attached (YEGI_TABLES), so this is the documents folder: choose the
                subfolder that holds the tables (such as <code>tables</code>), not the top folder.
              </p>
            )}
            <FolderPicker root={tablesRoot} value={tables} onChange={setTables} />
            <label className="flex items-center gap-2 text-xs text-stone-700">
              <input
                type="checkbox"
                checked={!!choices.tables_txt}
                onChange={(e) => setChoices({ ...choices, tables_txt: e.target.checked })}
              />
              Also read .txt files as tables (otherwise a .txt file is a document)
            </label>
          </>
        )}
      </section>

      <UploadPanel />

      {mode === "guided" && settings.data && (
        <ThisRun
          settings={settings.data.settings}
          values={overrides}
          onChange={setOverrides}
          ontologies={ontologies.data ?? []}
        />
      )}

      <section className="card space-y-2">
        <h2 className="font-semibold">Evaluate the finished graph (optional)</h2>
        <label className="block space-y-1">
          <span className="text-sm">Test set</span>
          <select className="input" value={testset} onChange={(e) => setTestset(e.target.value)} aria-label="Test set">
            <option value="">(none)</option>
            {(testsets.data?.testsets ?? []).map((t) => (
              <option key={t.path} value={t.path}>
                {t.name} — {t.questions} questions ({t.path})
              </option>
            ))}
          </select>
        </label>
        <p className="text-xs text-stone-500">
          A test set is a JSON file of questions, with the documents and text that should answer them, in{" "}
          <code>{testsets.data?.root ?? "the test sets folder"}</code>. After the build each question is asked once and
          answered (paid, counted in the estimate); the results are shown on the run's page.
          {testsets.data && testsets.data.testsets.length === 0 && " No test set was found there."}
        </p>
        {!!testsets.data?.skipped?.length && (
          <details className="text-xs text-stone-600" aria-label="JSON files skipped">
            <summary className="cursor-pointer">
              {testsets.data.skipped.length} JSON {testsets.data.skipped.length === 1 ? "file was" : "files were"} not
              listed: see why
            </summary>
            <ul className="mt-1 space-y-0.5">
              {testsets.data.skipped.map((f) => (
                <li key={f.path}>
                  <code>{f.path}</code>: {f.reason}
                </li>
              ))}
            </ul>
          </details>
        )}
      </section>

      <section className="card space-y-3">
        <h2 className="font-semibold">Ontology to start from</h2>
        {kept && (
          <label className="flex items-start gap-2 text-sm">
            <input type="radio" checked={ontology === "kept"} onChange={() => setOntology("kept")} />
            <span>
              The kept one: <code>{kept.folder}</code> <span className="text-stone-500">(Settings)</span>
            </span>
          </label>
        )}
        {ontology === "kept" && keptChanged && (
          <div className="rounded border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900 space-y-2">
            <p className="flex items-center gap-2">
              <AlertTriangle className="h-4 w-4" />
              {keptNow
                ? "This ontology was changed after you kept it (its merged.json is different)."
                : "This ontology folder is gone."}
            </p>
            {keptNow && (
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={keptConfirmed} onChange={(e) => setKeptConfirmed(e.target.checked)} />
                Use it as it is now
              </label>
            )}
          </div>
        )}
        <label className="flex items-center gap-2 text-sm">
          <input type="radio" checked={ontology === "core"} onChange={() => setOntology("core")} /> The core ontologies
          only
        </label>
        {ontology === "core" && mode === "choose-for-me" && (prebuilts.data ?? []).some((p) => p.approved) && (
          <div className="ml-6 space-y-1 text-xs text-stone-600">
            <p>
              When a sample of your documents clearly belongs to a domain that has a prebuilt ontology, CHOOSE FOR ME
              suggests that one instead, and the plan says why.
            </p>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={noPrebuilt} onChange={(e) => setNoPrebuilt(e.target.checked)} />
              Do not suggest a prebuilt ontology
            </label>
          </div>
        )}
        {(prebuilts.data ?? []).map((p) => (
          <div key={p.id} className="space-y-1">
            <label className="flex items-center gap-2 text-sm">
              <input
                type="radio"
                disabled={!p.approved || !!p.problem}
                checked={ontology === "prebuilt" && prebuilt === p.id}
                onChange={() => {
                  setOntology("prebuilt");
                  setPrebuilt(p.id);
                  // Never pruned: ask again instead of sending an answer it does not offer.
                  if (choices.ontology_mode === "prune-expand") setChoices({ ...choices, ontology_mode: null });
                }}
              />
              The {p.title.replace(/^Prebuilt /, "prebuilt ")}
              {!p.approved && <span className="text-stone-400">(not built yet)</span>}
            </label>
            {ontology === "prebuilt" && prebuilt === p.id && (
              <>
                <p className="ml-6 text-xs text-stone-600">
                  {mode === "choose-for-me"
                    ? "Used as it is: no ontology is built and there is no ontology cost. The run goes straight to your documents."
                    : "Choose below whether to use it as it is (recommended) or to expand it with your documents."}
                </p>
                <PrebuiltAbout p={p} />
              </>
            )}
            {p.problem && <p className="ml-6 text-xs text-rose-700">{p.problem}</p>}
          </div>
        ))}
        <label className="flex items-center gap-2 text-sm">
          <input type="radio" checked={ontology === "current"} onChange={() => setOntology("current")} /> The one the
          live graph uses (to add documents to it)
        </label>
        <label className="flex items-center gap-2 text-sm">
          <input type="radio" checked={ontology === "folder"} onChange={() => setOntology("folder")} /> Another reviewed
          ontology
        </label>
        {ontology === "folder" && (
          <select className="input" value={folder} onChange={(e) => setFolder(e.target.value)} aria-label="Ontology folder">
            <option value="">Choose…</option>
            {(ontologies.data ?? []).map((o) => (
              <option key={o.name}>{o.name}</option>
            ))}
          </select>
        )}
      </section>

      {mode === "guided" && (
        <section className="card space-y-3">
          <h2 className="font-semibold">Choices</h2>
          <Choice
            label="What happens to the ontology"
            value={choices.ontology_mode ?? ""}
            automatic={stored["ingestion.ontology_mode"] && ontology !== "prebuilt" ? `Settings: ${stored["ingestion.ontology_mode"]}` : "ask me"}
            options={
              ontology === "prebuilt"
                ? [
                    ["keep", "use it as it is (recommended)"],
                    ["expand-only", "expand-only with my documents"],
                  ]
                : [
                    ["keep", "keep: use it unchanged"],
                    ["expand-only", "expand-only: add classes, remove none"],
                    ["prune-expand", "prune-expand: also remove classes the documents do not use"],
                  ]
            }
            onChange={(v) => setChoices({ ...choices, ontology_mode: (v || null) as RunOptions["ontology_mode"] })}
            more={GUIDANCE.ontology_mode}
            help={
              ontology === "prebuilt"
                ? "Recommended: use it as it is. It is finished and reviewed, so there is no ontology cost. Expand-only " +
                  "adds the classes your documents need and keeps all of its own (paid)."
                : undefined
            }
          />
          {!(ontology === "prebuilt" && choices.ontology_mode === "keep") && (
            <Choice
              label="Documents new classes come from"
              value={choices.corpus ?? ""}
              automatic="ask me"
              options={[
                ["full", "all of them"],
                ["subset", "a chosen, representative part (cheaper)"],
              ]}
              onChange={(v) => setChoices({ ...choices, corpus: (v || null) as RunOptions["corpus"] })}
              more={GUIDANCE.corpus}
            />
          )}
          <Choice
            label="Tables inside PDFs"
            value={choices.pdf_tables === undefined || choices.pdf_tables === null ? "" : String(choices.pdf_tables)}
            automatic="automatic"
            options={[
              ["true", "read them (paid vision for complex tables)"],
              ["false", "skip them"],
            ]}
            onChange={(v) => setChoices({ ...choices, pdf_tables: v === "" ? null : v === "true" })}
            more={GUIDANCE.pdf_tables}
          />
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={!!choices.financial}
              onChange={(e) => setChoices({ ...choices, financial: e.target.checked })}
            />
            Financial documents (mine their tables)
          </label>
          <More guide={GUIDANCE.financial} />
        </section>
      )}

      <div className="flex items-center gap-3">
        <button className="btn-primary" onClick={makePlan} disabled={planning || blockedByKept || sharedTop}>
          {plan ? "Make the plan again" : "Make the plan"}
        </button>
        <span className="text-xs text-stone-500">Nothing is paid for or stored.</span>
      </div>
      {planning && <LoadingSpinner label="Counting the documents and estimating…" />}
      {problem && <p className="text-sm text-rose-700 whitespace-pre-wrap">{problem}</p>}

      {plan?.questions?.length ? (
        <section className="card space-y-3" aria-label="Questions">
          <h2 className="font-semibold">Before the plan, choose</h2>
          {plan.questions.map((q) => (
            <Choice
              key={q.key}
              label={q.text.split("\n")[0]}
              help={q.text.split("\n").slice(1).join("\n")}
              value={String((choices as Record<string, unknown>)[q.key] ?? "")}
              automatic="choose"
              options={q.options.map((o) => [o, o])}
              onChange={(v) =>
                setChoices({
                  ...choices,
                  [q.key]: q.key === "confirm_prune_from_subset" ? v === "yes" : v || null,
                })
              }
            />
          ))}
        </section>
      ) : null}

      {ready && plan.plan && (
        <section className="card space-y-4" aria-label="Plan">
          <h2 className="font-semibold">The plan</h2>
          <p className="text-sm">{plan.plan.files_count} files to read.</p>
          <Decisions decisions={plan.decisions ?? []} kept={ontology === "kept"} />
          {!!plan.estimate_lines?.length && (
            <pre className="text-sm bg-stone-50 rounded p-3 whitespace-pre-wrap">{plan.estimate_lines.join("\n")}</pre>
          )}
          {!!plan.concurrency_lines?.length && (
            <details className="text-sm" role="region" aria-label="Requests at a time">
              <summary className="cursor-pointer">
                Requests at a time: from your account's rate limits and this computer, adjusted while the run works
              </summary>
              <ul className="list-disc pl-5 text-xs mt-1">
                {plan.concurrency_lines.map((line) => (
                  <li key={line}>{line}</li>
                ))}
                {Object.entries(plan.not_measured ?? {}).map(([model, why]) => (
                  <li key={model} className="text-amber-800">
                    {model}: limits not read ({why}); starts at 1 and rises from the provider&apos;s replies
                  </li>
                ))}
              </ul>
            </details>
          )}
          {!!Object.keys(plan.this_run ?? {}).length && (
            <div className="text-sm" role="region" aria-label="Values for this run">
              <p className="font-medium">Values for this run only</p>
              <ul className="list-disc pl-5 text-xs">
                {Object.entries(plan.this_run ?? {}).map(([k, v]) => (
                  <li key={k}>
                    {k}: {v === null ? "the default" : typeof v === "object" ? JSON.stringify(v) : String(v)}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {!!plan.model_notes?.length && (
            <ul className="text-xs text-stone-700 list-disc pl-5" aria-label="Task models">
              {plan.model_notes.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          )}
          {!!plan.review_lines?.length && (
            <ul className="text-sm text-stone-700 list-disc pl-5" aria-label="Reviews">
              {plan.review_lines.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          )}
          {!!plan.warnings?.length && (
            <ul className="text-sm text-amber-800 list-disc pl-5">
              {plan.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          )}
          {!!plan.readiness?.length && (
            <details>
              <summary className="text-sm cursor-pointer">This computer</summary>
              <pre className="text-xs bg-stone-50 rounded p-3 whitespace-pre-wrap">{plan.readiness.join("\n")}</pre>
            </details>
          )}
          {!!plan.plan?.table_files?.length && (
            <details aria-label="Data tables">
              <summary className="text-sm cursor-pointer">
                {plan.plan.table_files.length} data {plan.plan.table_files.length === 1 ? "table" : "tables"}:{" "}
                {plan.plan.table_files.slice(0, 5).join(", ")}
                {plan.plan.table_files.length > 5 ? ", …" : ""}
                {plan.plan.tables_skipped?.length ? `; ${plan.plan.tables_skipped.length} files skipped (not tables)` : ""}
              </summary>
              <ul className="text-xs list-disc pl-5">
                {plan.plan.table_files.map((f) => (
                  <li key={f}>{f}</li>
                ))}
                {(plan.plan.tables_skipped ?? []).map((n) => (
                  <li key={n.path} className="text-stone-500">
                    skipped {n.path}: {n.reason}
                  </li>
                ))}
              </ul>
            </details>
          )}
          {!!plan.not_used?.length && (
            <details>
              <summary className="text-sm cursor-pointer">
                {plan.not_used.length} {plan.not_used.length === 1 ? "file" : "files"} skipped (not documents)
              </summary>
              <ul className="text-xs list-disc pl-5">
                {plan.not_used.map((n) => (
                  <li key={n.path}>
                    {n.path}: {n.reason}
                  </li>
                ))}
              </ul>
            </details>
          )}
          <details>
            <summary className="text-sm cursor-pointer">{plan.stages?.length} steps</summary>
            <ol className="text-xs list-decimal pl-5">
              {plan.stages?.map((s) => <li key={s}>{s}</li>)}
            </ol>
          </details>

          <div className="space-y-2 border-t border-stone-200 pt-4">
            <label className="block text-sm font-medium" htmlFor="limit">
              The most this run may cost (USD)
            </label>
            <div className="flex items-center gap-2">
              <input
                id="limit"
                type="number"
                min={0.01}
                step="any"
                className="input max-w-[10rem]"
                value={limit}
                disabled={noLimit}
                onChange={(e) => setLimit(e.target.value)}
              />
              {suggested !== null && (
                <button className="btn" onClick={() => setLimit(String(suggested))}>
                  Use ${suggested} (saved)
                </button>
              )}
              {mode === "guided" && (
                <label className="flex items-center gap-2 text-sm">
                  <input type="checkbox" checked={noLimit} onChange={(e) => setNoLimit(e.target.checked)} /> No limit
                </label>
              )}
            </div>
            <p className="text-xs text-stone-500">
              Asked for every run. The run pauses before it would spend more; GPU time is approved separately, per
              rental.
            </p>
          </div>
          {belowLowest && lowest && (
            <p className="text-sm text-amber-800" aria-label="Limit too low">
              ${Number(limit).toFixed(2)} is below the lowest limit that works, about ${lowest.usd.toFixed(2)}:{" "}
              {lowest.why}. The run would pause there.{" "}
              <button className="underline" onClick={() => setLimit(String(lowest.usd))}>
                Use ${lowest.usd.toFixed(2)}
              </button>
            </p>
          )}
          <button className="btn-primary" onClick={() => start()} disabled={!limitOk || starting}>
            Start
          </button>
          {anyway && (
            <div className="space-y-2 rounded border border-amber-300 bg-amber-50 p-3" role="alert">
              <p className="text-sm">{anyway}</p>
              <button className="btn" onClick={() => start(true)} disabled={starting}>
                Start anyway?
              </button>
            </div>
          )}
        </section>
      )}
    </div>
  );
}

export function More({ guide }: { guide: Guidance }) {
  return (
    <details className="group text-xs text-stone-700 bg-stone-50 rounded p-2">
      <summary className="cursor-pointer list-none inline-flex items-center gap-1 rounded border border-emerald-600 px-2 py-1 text-sm font-medium text-emerald-700 hover:bg-emerald-50">
        <span className="group-open:hidden">▸</span>
        <span className="hidden group-open:inline">▾</span>
        What each option buys and costs
      </summary>
      <div className="space-y-2 mt-2" role="region" aria-label={guide.title}>
        <p className="font-medium">{guide.title}</p>
        {guide.rows.length > 0 && (
          <table className="w-full">
            <thead>
              <tr className="text-left text-stone-500">
                <th className="pr-2">Option</th>
                <th className="pr-2">What it does</th>
                <th className="pr-2">Buys</th>
                <th>Costs</th>
              </tr>
            </thead>
            <tbody>
              {guide.rows.map((r) => (
                <tr key={r.option} className="align-top">
                  <td className="pr-2 font-medium">{r.option}</td>
                  <td className="pr-2">{r.what}</td>
                  <td className="pr-2">{r.buys}</td>
                  <td>{r.costs}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        <ul className="list-disc pl-4 space-y-1">
          {guide.points.map((p) => (
            <li key={p}>{p}</li>
          ))}
        </ul>
        <p className="text-stone-500">From the {guide.source}.</p>
      </div>
    </details>
  );
}

/** What a prebuilt ontology holds and what it was built on, in GUIDED. */
function PrebuiltAbout({ p }: { p: import("../../api/ingestTypes").Prebuilt }) {
  const b = p.built_on;
  return (
    <div className="ml-6 rounded border border-stone-200 bg-stone-50 p-3 text-xs text-stone-700 space-y-1">
      <p>{p.summary}</p>
      {b && (
        <>
          <p>
            Built on: {b.base.filter(Boolean).join("; ")}. Classes added from {b.corpora.filings} documents of{" "}
            {b.corpora.companies} companies ({b.corpora.sources.join(", ")}; {b.corpora.filing_types.join(", ")};{" "}
            {b.corpora.years.join(", ")}): {p.classes_added ?? "?"} classes, each proposed from the documents of at least
            two companies.
          </p>
          <p>
            Method: {b.method}. Checked against: {b.checks.join("; ")}. Models: {b.models.join(", ") || "—"}. YEGI{" "}
            {b.yegi_version}, {b.date}.
          </p>
        </>
      )}
      <p>{p.licence_statement || `Licences: ${p.licences.join("; ")}.`}</p>
    </div>
  );
}

function Choice({
  label,
  help,
  value,
  automatic,
  options,
  onChange,
  more,
}: {
  label: string;
  help?: string;
  value: string;
  automatic: string;
  options: [string, string][];
  onChange: (v: string) => void;
  more?: Guidance;
}) {
  return (
    <div className="space-y-1">
    <label className="block space-y-1">
      <span className="text-sm font-medium">{label}</span>
      <select className="input" value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">({automatic})</option>
        {options.map(([v, l]) => (
          <option key={v} value={v}>
            {l}
          </option>
        ))}
      </select>
      {help && <span className="block text-xs text-stone-500 whitespace-pre-wrap">{help}</span>}
    </label>
    {more && <More guide={more} />}
    </div>
  );
}

function Decisions({ decisions, kept }: { decisions: Decision[]; kept: boolean }) {
  const last = new Map(decisions.map((d) => [d.choice, d]));
  return (
    <table className="text-sm w-full">
      <thead>
        <tr className="text-left text-stone-500">
          <th className="font-normal">Choice</th>
          <th className="font-normal">Value</th>
          <th className="font-normal">From</th>
        </tr>
      </thead>
      <tbody>
        {kept && (
          <tr>
            <td>Ontology to start from</td>
            <td>the kept one</td>
            <td>Settings</td>
          </tr>
        )}
        {[...last.values()].map((d) => (
          <tr key={d.choice} title={d.why}>
            <td>{LABEL[d.choice] ?? d.choice}</td>
            <td>{String(d.value)}</td>
            <td className="flex items-center gap-1">
              <CheckCircle2 className="h-3 w-3 text-emerald-600" />
              <span>{SOURCE[d.source] ?? d.source}</span>
              <span className="text-xs text-stone-400">— {d.why}</span>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Read from the folder Docker attached, or from files uploaded in the browser. */
function From({ what, value, attached, onChange }: {
  what: string;
  value: string;
  attached: string;
  onChange: (root: string) => void;
}) {
  return (
    <div className="flex gap-4 text-xs text-stone-700" role="radiogroup" aria-label={`Where the ${what} are`}>
      {[
        [attached, "attached folder"],
        ["uploads", "uploaded files"],
      ].map(([r, label]) => (
        <label key={r} className="flex items-center gap-1">
          <input type="radio" name={`from-${what}`} checked={value === r} onChange={() => onChange(r)} /> {label}
        </label>
      ))}
    </div>
  );
}

/** GUIDED: ingestion settings changed for this run only. Settings stay as they
 * are; the plan lists what this run uses. */
function ThisRun({ settings, values, onChange, ontologies }: {
  settings: import("../../api/client").SettingInfo[];
  values: Record<string, unknown>;
  onChange: (v: Record<string, unknown>) => void;
  ontologies: { name: string; sha256: string }[];
}) {
  const sections = new Map<string, typeof settings>();
  for (const s of settings) sections.set(s.section, [...(sections.get(s.section) ?? []), s]);
  const n = Object.keys(values).length;
  return (
    <section className="card space-y-2" role="region" aria-label="Settings for this run">
      <details>
        <summary className="font-semibold cursor-pointer">
          Settings for this run only{n ? ` (${n} changed)` : ""}
        </summary>
        <p className="text-xs text-stone-600 my-2">
          Change any ingestion setting for this run; Settings keep their values for the next runs. Empty: the saved
          setting.
        </p>
        {n > 0 && (
          <button className="btn !py-0.5 mb-2" onClick={() => onChange({})}>
            Use the saved settings
          </button>
        )}
        {[...sections.entries()].map(([section, items]) => (
          <fieldset key={section} className="space-y-3 mb-3">
            <legend className="text-sm font-semibold text-stone-800">{section}</legend>
            {items.map((s) => (
              <SettingRow
                key={s.key}
                s={{ ...s, changed: s.key in values }}
                value={s.key in values ? values[s.key] : s.value}
                onChange={(v) => {
                  const next = { ...values };
                  if (v === null || v === s.value) delete next[s.key];
                  else next[s.key] = v;
                  onChange(next);
                }}
                onRestore={() => {
                  const next = { ...values };
                  delete next[s.key];
                  onChange(next);
                }}
                ontologies={ontologies}
              />
            ))}
          </fieldset>
        ))}
      </details>
    </section>
  );
}
