// Shapes of the INGESTION service's answers (backend/app/ingestion/api.py).

export interface Info {
  deployment: "local";
  roots: { documents: string; tables: string };
  tables_separate: boolean;
  keys_set: string[];
  presets: string[];
}

export interface FolderListing {
  root: "documents" | "tables";
  path: string;
  folders: { name: string; outside: boolean }[];
  files: { pdf: number; txt: number; tables: number; other: number };
}

export type Mode = "choose-for-me" | "guided";

export interface RunOptions {
  mode: Mode;
  documents?: string | null;
  tables?: string | null;
  documents_root?: "documents" | "uploads";
  overrides?: Record<string, unknown>;
  tables_root?: "tables" | "uploads";
  ontology: "core" | "folder" | "current" | "prebuilt";
  ontology_folder?: string | null;
  prebuilt?: string | null;
  no_prebuilt?: boolean;
  ontology_mode?: "keep" | "expand-only" | "prune-expand" | null;
  corpus?: "full" | "subset" | null;
  where?: "local" | "server" | null;
  confirm_prune_from_subset?: boolean;
  outlier_sigma?: number | null;
  pdf_tables?: boolean | null;
  financial?: boolean;
  accept_ontologies?: boolean;
  skip_unreadable?: boolean;
  start_anyway?: boolean;
  tables_txt?: boolean;
  testset?: string | null;
}

export interface StartRequest extends RunOptions {
  max_cost_usd?: number | null;
  no_cost_limit?: boolean;
}

export interface Question {
  key: string;
  flag: string;
  text: string;
  options: string[];
}

export interface Decision {
  choice: string;
  value: unknown;
  source: string;
  why: string;
}

export interface PlanAnswer {
  error?: string;
  questions?: Question[];
  plan?: Record<string, unknown> & {
    files_count: number;
    ontology_mode?: string;
    corpus?: string;
    estimate?: { expected: number; low: number; high: number; unknown?: boolean };
    /** The tables folder's files read as tables, and those skipped with the reason. */
    table_files?: string[];
    tables_skipped?: { path: string; reason: string }[];
  };
  /** The lowest spending limit that lets every step send its largest request. */
  lowest_limit?: { usd: number; why: string } | null;
  stages?: string[];
  /** Which reviews the run stops at, and which pass without a person (and why). */
  review_lines?: string[];
  warnings?: string[];
  decisions?: Decision[];
  estimate_lines?: string[];
  readiness?: string[];
  /** Requests at a time per setting, and what limited each ("class_proposal: 14, limited by gpt-x TPM 2M"). */
  concurrency_lines?: string[];
  /** Models whose rate limits could not be read, and why. */
  not_measured?: Record<string, string>;
  not_used?: { path: string; reason: string }[];
  no_copy?: string | null;
  saved_limit?: number | null;
  this_run?: Record<string, unknown>;
  model_notes?: string[];
  log?: string[];
}

export interface Problem {
  kind: string;
  message: string;
  stage?: string;
  [key: string]: unknown;
}

export interface RunRow {
  id: string;
  status: string;
  mode?: string;
  graph_database?: string;
  created_at?: string;
  finished_at?: string | null;
  problem?: Problem | null;
}

export interface Stage {
  name: string;
  status: string;
  attempts: number;
  result: Record<string, unknown> | null;
  problem: Problem | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface Budget {
  cap: number | null;
  held: number;
  spent?: number;
  uncertain: number;
  uncertain_calls: number;
  unknown_calls: number;
  unknown_models: string[];
  [key: string]: unknown;
}

export interface Gpu {
  state: string;
  provider: string;
  label?: string;
  usd_per_hour?: number;
  deadline?: string;
  usd?: number | null;
  so_far?: number | null;
}

export interface RunDetail extends RunRow {
  leased: boolean;
  plan: Record<string, unknown>;
  state: Record<string, unknown>;
  stages: Stage[];
  events: { stage: string | null; kind: string; message: string; at: string }[];
  budget: Budget;
  costs: {
    stage: string;
    model: string;
    calls: number;
    usd: number | null;
    unknown: boolean;
    input_tokens: number | null;
    output_tokens: number | null;
    cached_tokens: number | null;
    cached_unknown: boolean;
  }[];
  gpus: Gpu[];
  items: Record<string, number>;
  folder: string;
  /** Requests at a time: the run's values, and what the rate gates allow now while a step works. */
  requests?: RequestsNow;
}

export interface RequestsNow {
  values: Record<string, number>;
  now: {
    stage: string;
    at: number;
    models: Record<
      string,
      {
        in_flight: number;
        allowed: number | null;
        asked: number;
        /** The plan's start and the machine's ceiling; what the limits allow at 70% now. */
        start?: number | null;
        ceiling?: number | null;
        target?: number | null;
        reason: string;
        refusals: number;
        slowed: number;
        raised?: number;
        waiting_seconds: number;
        measured?: Record<string, { n: number; seconds: number; tokens_in: number; tokens_out: number }>;
      }
    >;
  } | null;
}

export interface OntologyClass {
  iri: string;
  label: string;
  new: boolean;
  comment: string;
  parents: { iri: string; label: string }[];
}

export interface OntologyPage {
  folder: string;
  total: number;
  new: number;
  matching: number;
  classes: OntologyClass[];
}

export interface Edit {
  op: "reject" | "rename" | "move";
  iri: string;
  label?: string;
  parent?: string;
  move_children_to?: string;
}

export interface DocumentRow {
  iri: string;
  title: string | null;
  status: string;
  version: number;
  created_at: string;
  chunks: number;
}

export interface DocumentsAnswer {
  documents: DocumentRow[];
  not_read: { path: string; status: string; reason: string | null }[];
  last_run: string | null;
  last_run_folders: { documents: string | null; tables: string | null } | null;
  run_unfinished: string | null;
}

export interface DeletionImpact {
  iri: string;
  title: string | null;
  status: string;
  mode: "SOFT" | "HARD";
  chunks: number;
  artifacts_only_here: number;
  artifacts_shared: number;
  tables: number;
  entities_removed: number;
  entities_kept: number;
  entities_kept_by: Record<string, number>;
  relationships_removed: number;
  relationships_kept: number;
  effects: string[];
}

export interface UploadsAnswer {
  root: string;
  folders: { name: string; size: number; files: { name: string; size: number }[] }[];
  largest_file: number;
  free: number | null;
}

export interface TableRow {
  name: string;
  source: string | null;
  rows: number | null;
  columns: number;
  queries: number;
  description: string;
  loaded: boolean;
  created_at: string | null;
}

export interface TableImpact {
  name: string;
  source: string | null;
  rows: number | null;
  queries: number;
  links: Record<string, number>;
  saved_answers: number;
  effects: string[];
}

export interface TestsetRow {
  path: string;
  name: string;
  questions: number;
  with_gold_documents: number;
  with_answers: number;
  use_structured_data: boolean;
}

export interface SubsetReview {
  kind: "subset";
  documents: number | null;
  chosen: { path: string; type: string | null; reasons: string[] }[];
  left_out: { path: string; type: string | null; distance_to_nearest_chosen: number | null }[];
  by_reason: Record<string, number>;
  clustering: { silhouette?: number | null; verdict?: string; meaning?: string; advice?: string };
  outlier_sigma: number | null;
  saving: {
    ontology_all_documents_usd: number;
    ontology_chosen_usd: number;
    saves_usd: number;
    chosen_share_of_tokens: number;
    time: string;
  } | null;
}

/** What a prebuilt ontology's review shows, and what approving it saves. */
export interface PrebuiltReview {
  kind: "prebuilt";
  title: string | null;
  kept: {
    iri: string;
    label: string;
    other_names: string[];
    parent: string;
    description: string;
    companies: string[];
    why: string;
  }[];
  dropped: { iri: string; label: string; why: string; companies: string[] }[];
  links: { a: string; a_iri: string; relation: string; b: string; b_iri: string }[];
  duplicates: string;
}

export interface TestReview {
  kind: "test";
  documents: string[];
  test_spent_usd: number;
  test_estimate_usd: number;
  rest_estimate_usd: number;
  rest_revised_usd: number;
  scaled_steps: { step: string; factor: number }[];
  spent_usd: number;
  projected_total_usd: number;
  limit_usd: number | null;
  unknown_prices: string[];
}

export interface Evaluation {
  testset: string;
  summary: {
    questions?: number;
    k?: number;
    cost_usd?: number | null;
    retrieval?: Record<string, number | null>;
    answers?: Record<string, number | null> | null;
  };
  questions: {
    id: string | null;
    question: string;
    answer: string;
    recall: number | null | undefined;
    gold_missed: string[];
    answer_in_reply: number | null | undefined;
    answer_found: number | null | undefined;
    cost_usd: number | null | undefined;
    seconds: number | null | undefined;
  }[];
}

/** A model preset in plain words (backend/app/services/presets.py). */
export interface PresetInfo {
  name: string;
  title: string;
  text: string;
  cost: string;
  speed: string;
  gpu: boolean | null;
  recommended: boolean;
  keys: string[];
  optional_keys: string[];
  providers: string[];
  measured?: { usd: number; expand_seconds: number; test: string; note?: string };
}

export interface PresetsAnswer {
  chosen: string | null;
  recommended: string;
  measured_on: string;
  presets: PresetInfo[];
}

/** A provider key's last check: never the key itself. */
export interface KeyCheck {
  provider: string;
  status: "missing" | "refused" | "no_access" | "unreachable" | "ok";
  message: string;
  models: string[];
  not_offered: string[];
  checked_at: string;
}

export interface KeysAnswer {
  preset: string | null;
  checks: KeyCheck[];
  fix: string;
}

/** Publish to a server: the dry run's report, or that it started. Never the address. */
export interface PublishAnswer {
  text: string;
  refusals: string[];
  started: boolean;
  ocre_classes?: number;
}

export interface ServerState {
  configured: boolean;
  error?: string;
  documents?: number | null;
  previous?: boolean;
  previous_note?: string | null;
  publishing?: boolean;
}

/** Settings -> Ingestion -> Server: the server's state and exactly what to do. Never the address. */
export interface ServerCheck {
  state:
    | "no_address" | "bad_address" | "transaction_pooler" | "cannot_connect" | "password_refused" | "not_encrypted"
    | "missing_extensions" | "not_migrated" | "older" | "newer" | "ok";
  fix: string;
  checked_at: string;
  documents?: number | null;
  extensions?: Record<string, string>;
  migration?: { server: string | null; yegi: string | null };
  missing?: string[];
}

/** A prebuilt domain ontology (GET /prebuilt). */
export interface Prebuilt {
  id: string;
  title: string;
  summary: string;
  approved: boolean;
  classes_added: number | null;
  built_on: {
    base: (string | null)[];
    corpora: { sources: string[]; filing_types: string[]; companies: number; filings: number; years: string[] };
    checks: string[];
    method: string | null;
    models: string[];
    yegi_version: string;
    date: string;
  } | null;
  licences: string[];
  licence_statement: string;
  problem: string | null;
}
