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
  ontology: "core" | "folder" | "current";
  ontology_folder?: string | null;
  ontology_mode?: "keep" | "expand-only" | "prune-expand" | null;
  corpus?: "full" | "subset" | null;
  confirm_prune_from_subset?: boolean;
  outlier_sigma?: number | null;
  pdf_tables?: boolean | null;
  financial?: boolean;
  accept_ontologies?: boolean;
  skip_unreadable?: boolean;
  start_anyway?: boolean;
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
  };
  stages?: string[];
  warnings?: string[];
  decisions?: Decision[];
  estimate_lines?: string[];
  readiness?: string[];
  not_used?: { path: string; reason: string }[];
  no_copy?: string | null;
  saved_limit?: number | null;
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
  costs: { stage: string; model: string; calls: number; usd: number | null; unknown: boolean }[];
  gpus: Gpu[];
  items: Record<string, number>;
  folder: string;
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
  run_unfinished: string | null;
}
