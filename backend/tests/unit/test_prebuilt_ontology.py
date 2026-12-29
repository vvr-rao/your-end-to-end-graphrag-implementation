"""The prebuilt Finance ontology (M9): sources, statement set, column matching,
the generalization rule, the copy and name check, provenance, detection, and the
engine's rules. No network, no model, no database."""
from __future__ import annotations

import asyncio
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from rdflib import OWL, RDF, RDFS, Graph, URIRef
from rdflib.namespace import DCTERMS

from backend.app.core.config import REPO_ROOT
from backend.app.ingestion import estimates, rules
from backend.app.ingestion.stages import PREBUILT_STEPS, stage_names
from backend.app.prebuilt import build, catalog, copycheck, describe, detect, statements, support
from backend.app.services.structured import class_names
from backend.app.services.structured.profiler import ClassIndex

FIN = "https://veerla-ramrao.ai/ontology/finance#"
DC = "https://veerla-ramrao.ai/ontology/domain-concepts#"


@pytest.fixture(scope="module")
def finance() -> catalog.Prebuilt:
    return catalog.load("finance")


# --- the domain folder ------------------------------------------------------------

def test_the_finance_sources_are_the_pinned_ones(finance):
    assert catalog.verify_sources(finance) == []


def test_the_fibo_selection_leaves_out_code_lists_and_examples(finance):
    files = catalog.fibo_files(finance)
    assert 100 < len(files) < 140
    assert not [f for f in files if re.search(r"Individuals|ISO4217|Example|Metadata|About", f.rsplit("/", 1)[-1])]
    assert {f.split("/")[f.split("/").index(m)] for f in files for m in ("FND", "BE", "FBC", "SEC", "IND", "LOAN")
            if m in f.split("/")} == {"FND", "BE", "FBC", "SEC", "IND", "LOAN"}
    assert not [f for f in files if "/SEC/Funds/" in f or "/LOAN/LoansSpecific/" in f]


def test_a_changed_source_is_refused(tmp_path, finance, monkeypatch):
    copy = tmp_path / "commons"
    shutil.copytree(finance.path(finance.manifest["base"]["commons"]["folder"]), copy)
    (copy / "Organizations.rdf").write_text("changed", encoding="utf-8")
    manifest = json.loads(json.dumps(finance.manifest))
    manifest["base"]["commons"]["folder"] = str(copy)
    p = catalog.Prebuilt("finance", finance.folder, manifest)
    monkeypatch.setattr(catalog, "REPO_ROOT", Path("/"))
    assert any("not the pinned copy" in x for x in catalog.verify_sources(p))


def test_every_copyright_holder_of_the_shipped_sources_is_in_licenses_txt(finance):
    text = (finance.folder / "LICENSES.txt").read_text(encoding="utf-8")
    holders = set()
    for f in (finance.folder / "sources" / "commons").glob("*.rdf"):
        for block in re.findall(r"copyright>([^<]*)<", f.read_text(encoding="utf-8")):
            for line in block.splitlines():
                if m := re.search(r"\d{4}(?:-\d{4})?\s+(.+)", line.replace("Copyright (c)", "")):
                    holders.add(m.group(1).split(",")[0].split(" U")[0].strip())
    assert holders
    assert [h for h in holders if h.split()[0] not in text] == []
    assert text.count("Permission is hereby granted") == 2  # FIBO and Commons, MIT
    assert "Creative Commons Attribution 4.0" in text
    assert "prebuilt_ontologies/finance/LICENSES.txt" in (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")


# --- the core statement set ----------------------------------------------------------

def test_the_statement_set_is_grouped_and_typed(finance):
    concepts = finance.statements()["concepts"]
    assert 50 <= len(concepts) <= 100
    assert {c["group"] for c in concepts} == {"IncomeStatementItem", "BalanceSheetItem", "CashFlowStatementItem"}
    for c in concepts:
        assert c["period_type"] in ("duration", "instant")
        assert c["unit_kind"] in ("monetary", "shares", "per share", "ratio")
        assert c["balance"] in ("debit", "credit", "none")
        assert c["alternative_names"] and c["description"]
        assert c["period_type"] == ("instant" if c["group"] == "BalanceSheetItem" else "duration")
        assert c.get("broader") is None or c["broader"] in {x["id"] for x in concepts}


def test_no_taxonomy_element_name_or_definition_is_stored(finance):
    """IFRS terms forbid it; US GAAP's do not say: no link to a tag is stored, and
    what a person reads (labels, descriptions, other names) is plain English. Ids
    are our own CamelCase names; plain terms like Goodwill match a tag by nature."""
    text = (finance.folder / "statements.yaml").read_text(encoding="utf-8")
    assert "us-gaap" not in text.lower() and "ifrs-full" not in text.lower()
    for c in finance.statements()["concepts"]:
        for words in (c["label"], c["description"], *c["alternative_names"]):
            assert not re.search(r"[a-z][A-Z]", words), words  # no element-style name


def test_statement_concepts_reuse_the_core_classes(finance):
    iris = statements.statement_iris(finance)
    assert iris["Revenue"] == DC + "Revenue"
    assert iris["NetIncome"] == DC + "NetIncome"
    assert iris["EarningsPerShareBasic"] == FIN + "EarningsPerShareBasic"  # two concepts share the core EPS class


def test_the_statements_file(tmp_path, finance):
    path = tmp_path / "s.owl"
    statements.write_statements(finance, path)
    g = Graph().parse(path)
    revenue = URIRef(DC + "Revenue")
    assert (revenue, RDFS.subClassOf, URIRef(FIN + "IncomeStatementItem")) in g
    alts = {str(o) for o in g.objects(revenue, URIRef("http://www.w3.org/2004/02/skos/core#altLabel"))}
    assert {"net sales", "turnover", "total revenues"} <= alts
    parent = URIRef(FIN + "NetIncomeAttributableToParent")
    assert (parent, RDFS.subClassOf, URIRef(DC + "NetIncome")) in g
    assert str(g.value(parent, URIRef(FIN + "origin"))) == statements.STATEMENT_SET
    assert str(g.value(revenue, URIRef(FIN + "origin"))) == statements.CORE
    assert str(g.value(revenue, URIRef(FIN + "periodType"))) == "duration"


# --- tables in other formats -----------------------------------------------------------

@pytest.mark.parametrize("column, concept", [
    ("Total net sales", "Revenue"), ("Turnover", "Revenue"), ("total_revenues", "Revenue"),
    ("Net income", "NetIncome"), ("Profit for the year", "NetIncome"),
    ("Net income attributable to shareholders", "NetIncomeAttributableToParent"),
    ("Net income attributable to shareholders of the parent", "NetIncomeAttributableToParent"),
    ("Gross profit (loss)", "GrossProfit"), ("Capex", "CapitalExpenditure"), ("Total assets", "TotalAssets"),
    ("Basic EPS", "EarningsPerShareBasic"), ("Diluted earnings (loss) per share", "EarningsPerShareDiluted"),
])
def test_a_differently_named_column_reaches_its_statement_class(finance, column, concept):
    iris = statements.statement_iris(finance)
    assert statements.match_column(column, statements.name_index(finance)) == iris[concept]


def test_net_income_attributable_to_shareholders_is_a_kind_of_net_income(tmp_path, finance):
    """The user's test: the column reaches NetIncome (as its part for the parent's owners)."""
    path = tmp_path / "s.owl"
    statements.write_statements(finance, path)
    g = Graph().parse(path)
    hit = URIRef(statements.match_column("Net income attributable to shareholders", statements.name_index(finance)))
    assert URIRef(DC + "NetIncome") in set(g.transitive_objects(hit, RDFS.subClassOf))
    assert statements.match_column("Total net sales", statements.name_index(finance)) == DC + "Revenue"


def test_table_loading_uses_alternative_names_and_labels_win():
    alt = class_names.ALT_LABEL
    classes = {
        "x:Revenue": {"labels": ["Revenue"], "annotations": {alt: ["net sales", "turnover"]}},
        "x:Assets": {"labels": ["Assets"]},
        "x:TotalAssets": {"labels": ["Total Assets"]},  # never takes "Assets"' key
        "x:A": {"labels": ["A"], "annotations": {alt: ["shared name"]}},
        "x:B": {"labels": ["B"], "annotations": {alt: ["shared name"]}},
    }
    idx = ClassIndex(classes)
    assert idx.resolve_label("Total net sales") == "x:Revenue"
    assert idx.resolve_label("Assets") == "x:Assets"
    assert idx.resolve_label("Total Assets") == "x:TotalAssets"
    assert idx.resolve_label("shared name") is None  # ambiguous: left to the model
    assert idx.resolve_label("Weird column") is None


# --- generalization ------------------------------------------------------------------------

def _expand_only_folder(tmp_path: Path) -> Path:
    """A small expand-only output: who proposed what, and the dedup renames."""
    folder = tmp_path / "v1-expand-only"
    folder.mkdir()
    classes = {
        "Thing": {"iri": "http://x/Thing", "labels": ["Thing"], "superclasses": []},
        "Segment": {"iri": "http://x/OperatingSegment", "labels": ["Operating segment"], "superclasses": ["http://x/Thing"]},
        "Royalty": {"iri": "http://x/Royalty", "labels": ["Royalty"], "superclasses": ["http://x/Thing"]},
        "Mine": {"iri": "http://x/OneMine", "labels": ["Escondida"], "superclasses": ["http://x/Thing"]},
        "Chinese": {"iri": "http://x/Zh", "labels": ["营业收入"], "superclasses": ["http://x/Thing"]},
        "Profit": {"iri": "http://x/PBT", "labels": ["Profit before tax"], "superclasses": ["http://x/Thing"]},
        "Lease": {"iri": "http://x/LeaseArrangement", "labels": ["Lease arrangement"], "superclasses": ["http://x/Royalty"]},
        "Hedge": {"iri": "http://x/Hedge", "labels": ["Hedge"], "superclasses": ["http://x/Thing"]},
    }
    (folder / "merged.json").write_text(json.dumps({"classes_dict": classes, "instances_dict": {
        "i1": {"labels": ["Escondida"]}}}), encoding="utf-8")
    created = [c["iri"] for k, c in classes.items() if k != "Thing"]
    (folder / "stats.json").write_text(json.dumps({"created_classes": created}), encoding="utf-8")

    def rec(source: str, *labels: str) -> str:
        return json.dumps({"chunk_idx": 0, "task": "class_proposal", "source": source,
                           "payload": {"MATCH NOT FOUND": [{"LABEL": x} for x in labels]}})
    (folder / "llm_audit.jsonl").write_text("\n".join([
        rec("Tesla_10-K_FY2025.pdf", "Operating segments", "Hedge", "Lease arrangement"),
        rec("Tesla_10-K_FY2024.pdf", "Royalty"),  # same company twice: still one
        rec("BYD_Annual_Report_2025.pdf", "Segment", "Profit before tax", "Escondida", "营业收入", "Lease arrangement"),
        rec("BHP_Annual_Report_2025.pdf", "Hedges", "Lease arrangement"),
    ]) + "\n", encoding="utf-8")
    # dedup merged "Segment" into "Operating segment"
    (folder / "proposal_renames.json").write_text(json.dumps({"segment": "Operating segment"}), encoding="utf-8")
    return folder


def test_a_class_needs_the_filings_of_two_companies(tmp_path, finance):
    folder = _expand_only_folder(tmp_path)
    v = {x.label: x for x in support.judge(folder, finance, names={"Escondida"})}
    assert v["Operating segment"].kept and v["Operating segment"].companies == ["BYD", "Tesla"]  # via the rename
    assert v["Hedge"].kept  # "Hedges" folds to the same key
    assert v["Lease arrangement"].kept and set(v["Lease arrangement"].sources) == {"EDGAR", "HKEX", "company site"}
    assert not v["Royalty"].kept and "1 company" in v["Royalty"].reason  # Tesla twice is one company
    assert not v["Escondida"].kept and "names a specific" in v["Escondida"].reason
    assert not v["营业收入"].kept and v["营业收入"].reason == "not English"
    assert not v["Profit before tax"].kept and "core statement set" in v["Profit before tax"].reason
    # a kept class under a dropped one moves up
    assert v["Lease arrangement"].parent == "http://x/Thing"


def test_over_the_target_the_widest_support_stays(tmp_path, finance):
    folder = _expand_only_folder(tmp_path)
    manifest = json.loads(json.dumps(finance.manifest))
    manifest["build"]["target_classes"] = 1
    p = catalog.Prebuilt("finance", finance.folder, manifest)
    kept = [x.label for x in support.judge(folder, p, names=set()) if x.kept]
    assert kept == ["Lease arrangement"]  # 3 companies, EDGAR and HKEX


def test_a_class_removed_in_the_review_is_dropped(tmp_path, finance):
    folder = _expand_only_folder(tmp_path)
    reviewed = tmp_path / "reviewed"
    reviewed.mkdir()
    data = json.loads((folder / "merged.json").read_text(encoding="utf-8"))
    del data["classes_dict"]["Hedge"]
    (reviewed / "merged.json").write_text(json.dumps(data), encoding="utf-8")
    v = {x.iri: x for x in support.judge(folder, finance, names=set(), reviewed=reviewed)}
    assert v["http://x/Hedge"].reason == "removed in the review" and not v["http://x/Hedge"].kept


# --- the copy and name check, and the saved file ------------------------------------------

def test_a_missing_check_source_stops_the_build(finance):
    manifest = json.loads(json.dumps(finance.manifest))
    manifest["build"]["check_sources"] = {"definitions": ["nowhere/*/concepts.csv"]}
    with pytest.raises(catalog.PrebuiltError, match="nowhere"):
        copycheck.build_index([], manifest, {})


def test_eight_words_in_a_row_is_a_copy():
    idx = copycheck.Index()
    idx.add_text("The Group recognises revenue when control of the goods passes to the customer at delivery.")
    idx.add_name("Contemporary Amperex Technology Co., Limited")
    assert copycheck.problem(idx, "Revenue recognition", "Revenue is recognised when control of the goods passes "
                                                         "to the customer at delivery.")
    assert copycheck.problem(idx, "Revenue recognition", "Revenue is recorded once the buyer obtains control.") is None
    assert "name of a company" in copycheck.problem(idx, "Contemporary Amperex Technology Co Limited", "x")


@dataclass
class _Reply:
    text: str


class _Writer:
    """A fake class_definition_writer: copies a source sentence for one class
    the first time (the check must catch it), writes fresh text otherwise."""

    def __init__(self, copy_once: str | None = None) -> None:
        self.copy_once, self.calls = copy_once, []

    async def chat(self, task: str, *, system: str, user: str, **_: object) -> _Reply:
        assert task == describe.TASK and "Escondida" not in user
        assert "passage" not in user  # only names and parents are sent
        self.calls.append(user)
        out = []
        for line in user.splitlines()[1:]:
            iri = line.split("id: ", 1)[1].split(" |", 1)[0]
            if self.copy_once and iri == self.copy_once and "refused" not in line:
                text = "Leases are recognised when the lessee obtains control of the underlying asset in full."
            else:
                text = f"A general kind of {line.split('class: ', 1)[1].split(' |', 1)[0].lower()}."
            out.append({"id": iri, "description": text})
        return _Reply(json.dumps({"results": out}))


def test_the_build_steps_write_additions_with_their_provenance(tmp_path, finance, monkeypatch):
    expanded = _expand_only_folder(tmp_path)
    (expanded / "manifest.json").write_text(json.dumps({"models": {"class_proposal": "gpt-6.1-terra"}}), encoding="utf-8")
    doc = tmp_path / "docs" / "a.txt"
    doc.parent.mkdir()
    doc.write_text("Leases are recognised when the lessee obtains control of the underlying asset in full.",
                   encoding="utf-8")
    monkeypatch.setitem(finance.manifest["build"], "check_sources", {})
    out = tmp_path / "prebuilt-finance"
    assert build.generalize(finance, expanded, out)["kept"] == 3
    writer = _Writer(copy_once="http://x/LeaseArrangement")
    assert asyncio.run(build.describe_kept(writer, out))["described"] == 3
    result = asyncio.run(build.check(finance, writer, out, [doc]))
    assert result["kept"] == 3 and result["copy_check_failed"] == 0  # rewritten once, then it passed
    assert any("refused" in c for c in writer.calls)
    g = Graph().parse(out / "additions.owl")
    onto = next(g.subjects(RDF.type, OWL.Ontology))
    assert g.value(onto, DCTERMS.license) == URIRef(build.CC_BY)
    assert "3 financial filings" not in str(g.value(onto, DCTERMS.description))
    assert "gpt-6.1-terra" in str(g.value(onto, DCTERMS.description))
    assert {str(s) for s in g.objects(onto, DCTERMS.source)} >= {"YEGI core ontologies"}
    assert g.value(onto, URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")) is not None
    lease = URIRef("http://x/LeaseArrangement")
    assert str(g.value(lease, URIRef(FIN + "origin"))) == statements.FILINGS
    assert int(g.value(lease, URIRef(FIN + "supportingCompanies"))) == 3
    assert "Escondida" not in (out / "additions.owl").read_text(encoding="utf-8")
    md = (out / "classes.md").read_text(encoding="utf-8")
    assert "# Kept classes (3)" in md and "# Dropped classes (4)" in md


def test_a_description_that_stays_copied_is_dropped(tmp_path, finance, monkeypatch):
    expanded = _expand_only_folder(tmp_path)
    doc = tmp_path / "a.txt"
    doc.write_text("A general kind of hedge.", encoding="utf-8")  # too short to count
    monkeypatch.setitem(finance.manifest["build"], "check_sources", {})
    out = tmp_path / "out"
    build.generalize(finance, expanded, out)

    class Copier(_Writer):
        async def chat(self, task, *, system, user, **_):
            out_ = [{"id": line.split("id: ", 1)[1].split(" |", 1)[0],
                     "description": "Leases are recognised when the lessee obtains control of the underlying asset."}
                    for line in user.splitlines()[1:]]
            return _Reply(json.dumps({"results": out_}))
    doc.write_text("Leases are recognised when the lessee obtains control of the underlying asset.", encoding="utf-8")
    asyncio.run(build.describe_kept(Copier(), out))
    r = asyncio.run(build.check(finance, Copier(), out, [doc]))
    assert r["kept"] == 0 and r["copy_check_failed"] == 3


def test_approve_fixes_the_hash_and_a_changed_file_is_refused(tmp_path, finance):
    domain = tmp_path / "finance"
    shutil.copytree(finance.folder, domain, ignore=shutil.ignore_patterns("sources"))
    p = catalog.Prebuilt("finance", domain, yaml.safe_load((domain / "manifest.yaml").read_text(encoding="utf-8")))
    out = tmp_path / "out"
    out.mkdir()
    (out / "additions.owl").write_text("<rdf:RDF/>", encoding="utf-8")
    (out / "verdicts.json").write_text(json.dumps([{"kept": True}, {"kept": False}]), encoding="utf-8")
    a = build.approve(p, out)
    assert a["classes_added"] == 1
    p = catalog.Prebuilt("finance", domain, yaml.safe_load((domain / "manifest.yaml").read_text(encoding="utf-8")))
    assert build.verify_approved(p) is None
    (domain / "additions.owl").write_text("<rdf:RDF><x/></rdf:RDF>", encoding="utf-8")
    assert "changed after it was approved" in build.verify_approved(p)


# --- detection ----------------------------------------------------------------------------

def test_choose_for_me_suggests_it_only_for_clearly_financial_documents(tmp_path, finance):
    fin, news = tmp_path / "fin", tmp_path / "news"
    fin.mkdir()
    news.mkdir()
    for i in range(4):
        (fin / f"r{i}.txt").write_text("FORM 10-K annual report. Consolidated balance sheet; statements of cash flows; "
                                       "earnings per share; total assets.", encoding="utf-8")
        (news / f"n{i}.txt").write_text("A new battery plant opened this week, the company said.", encoding="utf-8")
    (news / "one.txt").write_text("Annual report: revenue and dividend rose.", encoding="utf-8")
    assert detect.check(finance, sorted(fin.glob("*.txt"))).matches
    found = detect.check(finance, sorted(news.glob("*.txt")))
    assert not found.matches and found.hits == 1


# --- the engine --------------------------------------------------------------------------

def _decide(mode: str, told: rules.Choices, saved: dict | None = None, prebuilt: str | None = None) -> rules.Decisions:
    facts = rules.Facts(documents=10, tokens_high=100_000, pdfs=10, prebuilt=prebuilt, source_classes=2_500)
    return rules.decide(mode, facts, told, {"ingestion": saved or {}})


def test_choose_for_me_never_prunes():
    with pytest.raises(ValueError, match="never prunes"):
        _decide(rules.CHOOSE_FOR_ME, rules.Choices(ontology_mode=rules.PRUNE))
    d = _decide(rules.CHOOSE_FOR_ME, rules.Choices(), saved={"ontology_mode": rules.PRUNE})
    assert d.values["ontology_mode"] == rules.EXPAND
    assert _decide(rules.GUIDED, rules.Choices(ontology_mode=rules.PRUNE)).values["ontology_mode"] == rules.PRUNE


def test_choose_for_me_uses_a_prebuilt_ontology_with_expand_only():
    title = "Prebuilt Finance ontology"
    d = _decide(rules.CHOOSE_FOR_ME, rules.Choices(), saved={"ontology_mode": rules.KEEP}, prebuilt=title)
    assert d.values["ontology_mode"] == rules.EXPAND
    with pytest.raises(ValueError):
        _decide(rules.CHOOSE_FOR_ME, rules.Choices(ontology_mode=rules.PRUNE), prebuilt=title)
    assert "ontology_mode" in _decide(rules.GUIDED, rules.Choices(), prebuilt=title).questions  # GUIDED asks


def test_the_size_warning_counts_the_quota_for_a_prebuilt_ontology():
    small = rules.Facts(source_classes=2_500, quota_bytes=500 * 10**6, prebuilt="Prebuilt Finance ontology")
    assert rules.large_ontology(small, {}) == []  # 2,500 classes, 38 MB: fine on a 500 MB server
    tight = rules.Facts(source_classes=2_500, quota_bytes=100 * 10**6, prebuilt="Prebuilt Finance ontology")
    assert "Prebuilt Finance ontology has 2,500 classes" in rules.large_ontology(tight, {})[0]


def _plan(**kw) -> dict:
    plan = {"ontology": {"source": "prebuilt", "build": True, "domain": "finance"}, "ontology_mode": rules.EXPAND,
            "corpus": rules.SUBSET, "test_run": False, "classes_from_tables": False, "documents": "/d",
            "pdf_tables": False, "data_tables": 0, "test_documents": 5, "testset": None, "prebuilt_target_classes": 300}
    return plan | kw


def test_a_prebuilt_build_changes_no_graph():
    names = stage_names(_plan())
    assert names[-len(PREBUILT_STEPS):] == PREBUILT_STEPS
    assert "copy-database" not in names and "publish" not in names and "review-prebuilt" in names
    assert names[:2] == ["merge", "review-merged-ontology"] and "preview-subset" in names
    using = stage_names(_plan(ontology={"source": "prebuilt", "build": False, "domain": "finance"}, corpus=rules.FULL))
    assert using[:2] == ["merge", "review-merged-ontology"] and "publish" in using


def test_the_build_estimate_has_only_the_paid_steps():
    models = yaml.safe_load((REPO_ROOT / "config" / "models.openai.example.yaml").read_text(encoding="utf-8"))
    items = [{"status": "eligible", "kind": "pdf", "tokens_low": 90_000, "tokens_high": 110_000, "path": "a.pdf"}]
    e = estimates.estimate(_plan(corpus=rules.FULL), items, models)
    assert set(e["stages"]) == {"expand-ontology", "prebuilt-describe"}
    assert 0 < e["stages"]["prebuilt-describe"]["expected"] < 1


@pytest.mark.parametrize("preset", sorted((REPO_ROOT / "config").glob("models*.example.yaml")), ids=lambda p: p.name)
def test_every_preset_can_write_the_descriptions(preset):
    from backend.app.services.prices import price_of

    spec = yaml.safe_load(preset.read_text(encoding="utf-8"))["tasks"][describe.TASK]
    assert spec["response_format"] == "json_object"
    assert price_of(spec["model"]) is not None
