// The trade-offs behind each GUIDED choice, as the run-prune-expand skill states
// them (Steps 1e and 1f, and Step 2 for tables). backend/tests/unit/
// test_guidance_text.py checks that every sentence marked `skill` still appears
// in .claude/skills/run-prune-expand/SKILL.md, so the two cannot drift apart.

export type Guidance = {
  title: string;
  source: string;
  rows: { option: string; what: string; buys: string; costs: string }[];
  points: string[];
  // Sentences copied word for word from the skill (checked by the test).
  skill: string[];
};

export const GUIDANCE: Record<"ontology_mode" | "corpus" | "pdf_tables" | "financial", Guidance> = {
  corpus: {
    title: "Full corpus, or a representative subset?",
    source: "run-prune-expand skill, Step 1e",
    rows: [
      {
        option: "All of them (full corpus)",
        what: "Every document shapes the ontology.",
        buys: "Highest fidelity — nothing can be missed.",
        costs: "Full price. Stage 2+3 scale with document count.",
      },
      {
        option: "A representative part (subset)",
        what: "Profiles + clusters the corpus, then builds from a chosen sample.",
        buys: "Several-fold cheaper and faster; guarantees one document per type plus every outlier.",
        costs: "A concept appearing in exactly ONE ordinary (non-outlier) document can be missed.",
      },
    ],
    points: [
      "How the subset is chosen: every document is summarized, labelled with its type and embedded; the document closest to the centre of each cluster is kept; every document type contributes at least one document; every outlier (a document least like anything already chosen) is kept.",
      "Ingestion is unaffected: the whole corpus is still loaded into the graph. Only the ontology is built from the subset.",
      "The summaries are not wasted: the full ingestion reads the same cache, so those documents are summarized once for both steps.",
      "You see the chosen documents before anything else is paid for, and can choose again with another outlier setting.",
    ],
    skill: [
      "Highest fidelity — nothing can be missed.",
      "Several-fold cheaper and faster; guarantees one document per type plus every outlier.",
      "A concept appearing in exactly ONE ordinary (non-outlier) document can be missed.",
      "**Every outlier is kept**",
    ],
  },
  ontology_mode: {
    title: "Keep, expand-only or prune-expand?",
    source: "run-prune-expand skill, Step 1f",
    rows: [
      {
        option: "Keep",
        what: "The ontology is used as it is; no classes are proposed.",
        buys: "No ontology cost, and the ontology you approved stays exactly as it is.",
        costs: "Documents can only use classes that already exist.",
      },
      {
        option: "Expand-only",
        what: "Kept. Nothing from the source ontology is removed; new classes are added.",
        buys: "Full source ontology + corpus additions.",
        costs: "Larger: more classes are embedded and the database grows.",
      },
      {
        option: "Prune-expand",
        what: "Classes the corpus never mentions are dropped (everything outside the matched classes' IS-A hierarchy, relationship partners and protected prefixes).",
        buys: "Smaller, corpus-shaped ontology.",
        costs: "Later documents may have no classes to land on.",
      },
    ],
    points: [
      "With a prebuilt ontology: keep is recommended. It is finished and reviewed, so the run goes straight to your documents with no ontology cost. Choose expand-only only to add classes from your own documents (paid). It is never pruned.",
      "Expand-only and prune-expand cost the same and run the same stages; the only difference is whether unused classes are removed at the end.",
      "Expand-only is recommended for a very small corpus (a handful of documents mention only a sliver of the ontology, so pruning would throw most of it away on thin evidence), for a source ontology you trust and want to keep (a curated standard or your own), and when the subset was chosen (pruning on a sample drops classes the other documents need).",
      "Otherwise — a large, representative corpus and a broad source ontology you do not need in full — prune-expand is recommended.",
    ],
    skill: [
      "Full source ontology + corpus additions.",
      "Smaller, corpus-shaped ontology.",
      "**Recommend expand-only in these three scenarios**",
    ],
  },
  pdf_tables: {
    title: "Tables inside PDFs",
    source: "run-prune-expand skill, Step 2",
    rows: [
      {
        option: "Skip them",
        what: "Tables are read as text.",
        buys: "Faster and free.",
        costs: "Tables inside PDFs get read as run-on text and lose their row/column structure.",
      },
      {
        option: "Read them",
        what: "Extracts structured tables from PDFs so their rows/columns become retrievable.",
        buys: "Worth it for data-heavy corpora — financial filings, spec sheets, anything numeric.",
        costs: "About $0.02–0.04 per typical annual report; vision is used only when the table cannot be read without it.",
      },
    ],
    points: ["Only matters for PDFs: plain text has no tables to read."],
    skill: [
      "faster and free; tables inside PDFs get read as",
      "extracts structured tables from PDFs so their rows/columns",
    ],
  },
  financial: {
    title: "Financial documents: classes from their tables",
    source: "run-prune-expand skill, Step 2 (--table-mining)",
    rows: [],
    points: [
      "Reading tables does not add their labels to the ontology; this is a second choice, and needs the tables to be read.",
      "Ask for it only when the corpus is financial: filings, annual reports, statements. Its classes (measures, metrics, periods, financial observations) are financial by definition.",
      "Each table is judged on its own, so a mixed corpus is safe: financial tables are mined and the rest are skipped.",
      "Classes added here stay in the ontology until it is built again.",
    ],
    skill: ["Ask for it **only when the corpus is financial**"],
  },
};
