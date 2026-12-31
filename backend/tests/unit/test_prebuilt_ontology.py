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
from rdflib import OWL, RDF, RDFS, SKOS, Graph, Literal, URIRef
from rdflib.namespace import DCTERMS

from backend.app.core.config import REPO_ROOT
from backend.app.ingestion import estimates, rules
from backend.app.ingestion.stages import COMMANDS, PREBUILT_STEPS, Context, stage_names
from backend.app.prebuilt import build, catalog, copycheck, describe, detect, spelling, statements, support
from backend.app.services.structured import class_names
from backend.app.services.structured.profiler import ClassIndex

FIN = "https://veerla-ramrao.ai/ontology/finance#"
DC = "https://veerla-ramrao.ai/ontology/domain-concepts#"


@pytest.fixture(scope="module")
def finance() -> catalog.Prebuilt:
    p = catalog.load("finance")
    p.manifest["build"]["wide_support"] = 2  # the small folders below have two or three companies
    return p


@pytest.fixture(autouse=True)
def _no_reported_concepts(finance, monkeypatch):
    """The SEC concepts files are not in the repository; one test brings its own."""
    monkeypatch.setitem(finance.manifest["build"], "domain_taxonomies", [])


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
    assert "THIRD_PARTY_NOTICES" in (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")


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


def test_the_licence_is_said_the_same_way_everywhere(tmp_path, finance):
    """The owner's statement, verbatim (line breaks aside)."""
    text = " ".join(catalog.ADDITIONS_LICENCE.split())
    assert " ".join(str(finance.manifest["licence_statement"]).split()) == text
    for path in (REPO_ROOT / "NOTICE", REPO_ROOT / "README.md"):
        flat = " ".join(path.read_text(encoding="utf-8").split())
        assert text in flat, path.name
    statements.write_statements(finance, tmp_path / "s.owl")
    statements.write_links(finance, tmp_path / "l.owl")
    for f in ("s.owl", "l.owl"):
        g = Graph().parse(tmp_path / f)
        onto = next(g.subjects(RDF.type, OWL.Ontology))
        assert str(g.value(onto, DCTERMS.rights)) == catalog.ADDITIONS_LICENCE
        assert str(g.value(onto, DCTERMS.creator)) == catalog.AUTHOR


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
    assert statements.match_column(column, statements.name_index(finance), finance) == iris[concept]


def test_net_income_attributable_to_shareholders_is_a_kind_of_net_income(tmp_path, finance):
    """The user's test: the column reaches NetIncome (as its part for the parent's owners)."""
    path = tmp_path / "s.owl"
    statements.write_statements(finance, path)
    g = Graph().parse(path)
    hit = URIRef(statements.match_column("Net income attributable to shareholders", statements.name_index(finance), finance))
    assert URIRef(DC + "NetIncome") in set(g.transitive_objects(hit, RDFS.subClassOf))
    assert statements.match_column("Total net sales", statements.name_index(finance), finance) == DC + "Revenue"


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
        "Thing": {"iri": "http://x/Thing", "labels": ["Financial thing"], "superclasses": [],
                  "descriptions": ["Appended by a loose match: copied from the filing word for word."]},
        "Segment": {"iri": "http://x/OperatingSegment", "labels": ["Operating segment"], "superclasses": ["http://x/Thing"]},
        "Royalty": {"iri": "http://x/Royalty", "labels": ["Royalty"], "superclasses": ["http://x/Thing"]},
        "Mine": {"iri": "http://x/OneMine", "labels": ["Escondida"], "superclasses": ["http://x/Thing"]},
        "Chinese": {"iri": "http://x/Zh", "labels": ["营业收入"], "superclasses": ["http://x/Thing"]},
        "Profit": {"iri": "http://x/PBT", "labels": ["Profit before tax"], "superclasses": ["http://x/Thing"]},
        "Lease": {"iri": "http://x/LeaseArrangement", "labels": ["Lease arrangement"], "superclasses": ["http://x/Royalty"],
                  "descriptions": ["The model's text, copied from the filing."]},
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
        rec("BYD_Annual_Report_2025.pdf", "Profit before tax", "Escondida", "营业收入", "Lease arrangement"),
        rec("BHP_Annual_Report_2025.pdf", "Segment", "Hedges", "Lease arrangement"),
    ]) + "\n", encoding="utf-8")
    # dedup merged "Segment" into "Operating segment"
    (folder / "proposal_renames.json").write_text(json.dumps({"segment": "Operating segment"}), encoding="utf-8")
    return folder


def test_a_class_needs_the_filings_of_two_companies(tmp_path, finance, smoke_corpus):
    folder = _expand_only_folder(tmp_path)
    v = {x.label: x for x in support.judge(folder, finance, names={"Royalties"})}
    assert v["Operating segment"].kept and v["Operating segment"].companies == ["BHP", "Tesla"]  # via the rename
    assert v["Hedge"].kept  # "Hedges" folds to the same key
    assert v["Lease arrangement"].kept and set(v["Lease arrangement"].sources) == {"EDGAR", "HKEX", "company site"}
    assert not v["Royalty"].kept and "names a specific person" in v["Royalty"].reason
    assert not v["Escondida"].kept and "1 company" in v["Escondida"].reason
    assert not v["营业收入"].kept and v["营业收入"].reason == "not English"
    assert not v["Profit before tax"].kept and "core statement set" in v["Profit before tax"].reason
    # a kept class under a dropped one moves up
    assert v["Lease arrangement"].parent == "http://x/Thing"


@pytest.mark.parametrize(("companies", "kept"), [
    (["Tesla", "NIO", "Albemarle", "BHP", "TSMC"], "wide support (5 companies or more)"),
    (["KeyCorp", "Huntington Bancshares"], "2 or more companies of a financial sector (banking)"),
    (["Manulife", "Sun Life", "Tesla"], "2 or more companies of a financial sector (insurance)"),
    (["KeyCorp", "Manulife"], None),  # one bank and one insurer: not two of one sector
    (["Tesla", "NIO", "XPeng", "BHP"], None),
])
def test_wide_support_or_two_companies_of_one_financial_sector(tmp_path, companies, kept):
    """The finance manifest and corpus as they are: no fixed number of classes."""
    p = catalog.load("finance")
    file_of = {f["company"]: f["file"] for f in p.corpus()["files"]}
    folder = _expand_only_folder(tmp_path)
    (folder / "llm_audit.jsonl").write_text("".join(json.dumps(
        {"task": "class_proposal", "source": file_of[c], "payload": {"MATCH NOT FOUND": [{"LABEL": "Hedge"}]}}) + "\n"
        for c in companies), encoding="utf-8")
    v = {x.label: x for x in support.judge(folder, p, names=set())}["Hedge"]
    assert v.companies == sorted(companies) and v.kept is bool(kept)
    assert (kept or "too few companies") in v.reason
    assert "target_classes" not in p.manifest["build"]
    assert set(p.corpus()["domain_sectors"]) <= {f["sector"] for f in p.corpus()["files"]}


def test_a_link_in_the_manifest_wins_over_the_judge(tmp_path, finance):
    """FIBO's retained earnings are YEGI's: judged narrower in the build, that link
    must not be saved beside the manifest's `equivalent`."""
    fibo = "https://spec.edmcouncil.org/fibo/ontology/FND/Accounting/AccountingEquity/RetainedEarnings"
    links = finance.manifest["core_links"]
    assert [fibo, FIN + "RetainedEarnings"] in links
    (tmp_path / "merged.json").write_text(json.dumps({"classes_dict": {
        i: {"iri": i} for i in (fibo, FIN + "RetainedEarnings", "http://x/A", "http://x/B")}}), encoding="utf-8")
    (tmp_path / "source_class_relations.json").write_text(json.dumps({"subclass_added": [
        {"child": fibo, "parent": FIN + "RetainedEarnings"}, {"child": "http://x/A", "parent": "http://x/B"}]}), encoding="utf-8")
    gen = {"expanded": str(tmp_path), "reviewed": str(tmp_path)}
    assert build.judged_links(gen, links) == [{"a": "http://x/A", "relation": "a kind of", "b": "http://x/B"}]


def test_a_class_removed_in_the_review_is_dropped(tmp_path, finance):
    folder = _expand_only_folder(tmp_path)
    reviewed = tmp_path / "reviewed"
    reviewed.mkdir()
    data = json.loads((folder / "merged.json").read_text(encoding="utf-8"))
    del data["classes_dict"]["Hedge"]
    (reviewed / "merged.json").write_text(json.dumps(data), encoding="utf-8")
    v = {x.iri: x for x in support.judge(folder, finance, names=set(), reviewed=reviewed)}
    assert v["http://x/Hedge"].reason == "removed in the review" and not v["http://x/Hedge"].kept


# --- the same rules on classes as the smoke build stored them ----------------------------

REAL = json.loads((REPO_ROOT / "backend/tests/fixtures/prebuilt/finance_expansion.json").read_text(encoding="utf-8"))


@pytest.fixture
def smoke_corpus(monkeypatch) -> None:
    """The companies of the test files below, which are not in the real corpus.yaml."""
    rows = [("Tesla_10-K_FY2025.pdf", "Tesla", "automotive", "EDGAR"), ("Tesla_10-K_FY2024.pdf", "Tesla", "automotive", "EDGAR"),
            ("BYD_Annual_Report_2025.pdf", "BYD", "automotive", "HKEX"),
            ("BHP_Annual_Report_2025.pdf", "BHP", "mining", "company site"),
            ("Albemarle_10-K-A_FY2025.pdf", "Albemarle", "chemicals", "EDGAR"),
            ("Samsung_SDI_Consolidated_Financial_Statements_2024.pdf", "Samsung SDI", "batteries", "company site"),
            ("LG_Energy_Solution_Interim_Financial_Statements_2025Q1.pdf", "LG Energy Solution", "batteries", "company site")]
    files = [{"file": f, "company": c, "sector": s, "source": x, "filing": "annual report", "year": 2025, "standard": "IFRS"}
             for f, c, s, x in rows]
    monkeypatch.setattr(catalog.Prebuilt, "corpus", lambda self: {"files": files})


@pytest.fixture
def real_folder(tmp_path: Path, smoke_corpus: None) -> Path:
    """Classes of the smoke run's merged.json in its own format (parents are records,
    not addresses): names and parents only, no text from a filing."""
    folder = tmp_path / "v2-expand-only"
    folder.mkdir()
    (folder / "merged.json").write_text(json.dumps(REAL["merged"]), encoding="utf-8")
    (folder / "stats.json").write_text(json.dumps({"created_classes": REAL["created_classes"]}), encoding="utf-8")
    (folder / "llm_audit.jsonl").write_text("".join(
        json.dumps({"task": "class_proposal", "source": source,
                    "payload": {"MATCH NOT FOUND": [{"LABEL": x} for x in labels]}}) + "\n"
        for source, labels in REAL["proposed"].items()), encoding="utf-8")
    return folder


def _real(folder: Path, finance: catalog.Prebuilt) -> dict[str, support.Verdict]:
    names = set(copycheck.person_names(folder / "merged.json"))
    return {x.label: x for x in support.judge(
        folder, finance, names=names, reported=support.ReportedConcepts(["FinancialAssetsAtAmortisedCost"]))}


def test_every_kept_class_has_its_real_parent(real_folder, finance):
    assert all(isinstance(s, dict) for c in REAL["merged"]["classes_dict"].values() for s in c["superclasses"])
    v = _real(real_folder, finance)
    assert v["DepreciationExpense"].parent == DC + "Expense"
    assert [x.label for x in v.values() if x.kept and not x.parent] == []
    # its parent repeats a class of the base: it moves to that one
    assert v["FinancialStatement"].reason == "already in the base as 'FinancialStatements'"
    assert v["ConsolidatedFinancialStatement"].kept
    assert v["ConsolidatedFinancialStatement"].parent == DC + "FinancialStatements"


@pytest.mark.parametrize(("label", "others"), [
    ("AccumulatedAmortization", ["AccumulatedAmortisation"]), ("AmortizedCost", ["AmortisedCost"]),
    ("ShareholderMeeting", ["ShareholdersMeeting"]), ("AccountingStandard", ["AccountingStandards"]),
    ("ConsolidatedFinancialStatement", ["ConsolidatedFinancialStatements"])])
def test_spellings_are_one_class_and_their_companies_count_together(real_folder, finance, label, others):
    v = _real(real_folder, finance)
    assert v[label].alternative_names == others and len(v[label].companies) >= 2
    assert v[label].kept
    for other in others:
        assert not v[other].kept and v[other].reason == f"another spelling of '{label}'"


def test_only_finance_and_business_concepts_are_kept(real_folder, finance):
    """However many companies or sectors: products and physical things are not finance."""
    v = _real(real_folder, finance)
    for label in ("Battery", "AutomotiveBattery", "EnergyStorageSystem", "Vehicle", "GreenhouseGasEmission"):
        assert len(v[label].companies) == 2
        assert not v[label].kept and v[label].reason.startswith("not a finance or business concept"), label
    # a liability, an expense, a statement item, a business entity
    for label in ("EmissionProvision", "DepreciationExpense", "ConstructionInProgress", "AuditFirm"):
        assert v[label].kept and "under the finance or business parent" in v[label].reason, label
    assert not v["ParValue"].kept and len(v["ParValue"].sectors) == 2  # two sectors alone are not enough


def test_a_reported_concept_is_finance_whatever_its_parent(real_folder, finance, tmp_path, monkeypatch):
    """Single words count only as a whole tag; the tag names are stored nowhere."""
    tags = ["ExpenseForRelatedPartyTransactions", "SubsequentEventAmount", "Buildings", "InsuranceExpense",
            "TransfersIntoLevel3OfFairValueHierarchyAssets"]
    rc = support.ReportedConcepts(tags)
    assert all(x in rc for x in ("RelatedParty", "Related parties", "SubsequentEvent", "FairValueHierarchy", "Building"))
    assert not any(x in rc for x in ("Insurance", "Battery", "EnergyStorageSystem", "PartyTransactionAmount", "Event", ""))
    v = {x.label: x for x in support.judge(real_folder, finance, reported=rc)}
    assert v["Building"].kept and "reported in filings as a US GAAP or IFRS concept" in v["Building"].reason
    assert not v["Battery"].kept and not v["Vehicle"].kept
    # From the files, in the step itself.
    monkeypatch.setitem(finance.manifest["build"], "domain_taxonomies", ["us-gaap", "ifrs-full"])
    root = tmp_path / "check-sources"
    (root / "sec" / "main").mkdir(parents=True)
    (root / "sec" / "main" / "concepts.csv").write_text(
        "taxonomy,tag,label,description\nus-gaap,Buildings,x,y\nus-gaap,XyzSecretTagBuildings,x,y\ndei,Vehicles,x,y\n",
        encoding="utf-8")
    assert copycheck.reported_tags(finance.manifest, root) == ["Buildings", "XyzSecretTagBuildings"]
    out = tmp_path / "out"
    build.generalize(finance, real_folder, out, check_root=root)
    assert "XyzSecretTag" not in "".join(f.read_text(encoding="utf-8") for f in out.iterdir())
    kept = {x["label"] for x in json.loads((out / "verdicts.json").read_text(encoding="utf-8")) if x["kept"]}
    assert "Building" in kept and "Vehicle" not in kept
    with pytest.raises(catalog.PrebuiltError, match="check-sources"):
        build.generalize(finance, real_folder, out)


def test_an_ordinary_word_is_not_a_name(real_folder, finance):
    """The ontology has individuals called 'par value' and 'building'; only people count."""
    assert copycheck.person_names(real_folder / "merged.json") == ["Alex Example"]
    v = _real(real_folder, finance)
    for label in ("ParValue", "Building", "SupplierFinanceArrangement"):
        assert "names a specific" not in v[label].reason


def test_every_listed_company_has_a_sector(finance):
    corpus = finance.corpus()
    assert [f for f in [*corpus["files"], *(corpus.get("folders") or [])] if not f.get("sector")] == []


@pytest.mark.parametrize(("a", "b"), [
    ("AccumulatedAmortisation", "Accumulated amortization"), ("Shareholders' meeting", "ShareholderMeeting"),
    ("Labour cost", "LaborCosts"), ("Cancelled lease", "Canceled leases"), ("SubsidiaryCompanies", "Subsidiary company"),
    ("Analysed segment", "AnalyzedSegment"), ("Centre", "Center"), ("Recognised loss", "RecognizedLosses")])
def test_spelling_variants_have_one_key(a, b):
    assert spelling.spelling_key(a) == spelling.spelling_key(b)


@pytest.mark.parametrize(("a", "b"), [("Exercise price", "Exercize price"), ("Lease", "Leasing"), ("Basis", "Base"),
                                      ("Current asset", "Noncurrent asset"), ("Hour", "Hor")])
def test_other_words_keep_their_own_key(a, b):
    assert spelling.spelling_key(a) != spelling.spelling_key(b)


def test_us_spelling_keeps_the_labels_form():
    assert spelling.us_label("AmortisedCost") == "AmortizedCost"
    assert spelling.us_label("Labour and exercise programme") == "Labor and exercise program"
    assert spelling.us_label("IFRS disclosure") == "IFRS disclosure"


def test_synonyms_become_one_class_described_with_its_parent(real_folder, finance, tmp_path):
    out = tmp_path / "out"
    build.generalize(finance, real_folder, out)
    assert "| DepreciationExpense |  | Expense |" in (out / "classes.md").read_text(encoding="utf-8")  # before any payment
    (out / "descriptions.json").write_text(json.dumps({DC + "x": "old"}), encoding="utf-8")
    writer = _Writer()
    writer.names = [("AuditFirm", "AccountingFirm")]
    r = asyncio.run(build.describe_kept(writer, out))
    assert r["synonyms_merged"] == 1 and r["described"] == r["kept"]
    v = {x["label"]: x for x in json.loads((out / "verdicts.json").read_text(encoding="utf-8"))}
    top, gone = (v[x] for x in (("AuditFirm", "AccountingFirm") if v["AuditFirm"]["kept"] else ("AccountingFirm", "AuditFirm")))
    assert top["kept"] and gone["label"] in top["alternative_names"]
    assert not gone["kept"] and gone["reason"] == f"a synonym of '{top['label']}'"
    assert any("class: DepreciationExpense | parent: Expense" in c for c in writer.calls)
    # Run again: the same synonyms and descriptions, nothing asked twice.
    calls, writer.asked_synonyms = len(writer.calls), None
    build.generalize(finance, real_folder, out)
    assert asyncio.run(build.describe_kept(writer, out)) == r
    assert len(writer.calls) == calls and writer.asked_synonyms is None
    # A class whose parent changed is described again.
    was = json.loads((out / "described_as.json").read_text(encoding="utf-8"))
    was[v["DepreciationExpense"]["iri"]][1] = ""
    (out / "described_as.json").write_text(json.dumps(was), encoding="utf-8")
    asyncio.run(build.describe_kept(writer, out))
    assert len(writer.calls) == calls + 1 and writer.calls[-1].count("- id:") == 1


def test_a_class_is_never_merged_into_its_own_ancestor():
    by_iri = {"x:Lease": {"superclasses": [{"iri": "x:Contract"}]}, "x:Contract": {"superclasses": []}}
    vs = [support.Verdict("x:Lease", "Lease", "x:Contract", kept=True), support.Verdict("x:Contract", "Contract", None, kept=True)]
    assert build.merge_synonyms(vs, [["x:Lease", "x:Contract"]], by_iri) == 0
    assert all(v.kept for v in vs)


def test_the_saved_file_has_parents_and_alternative_names(real_folder, finance, tmp_path, monkeypatch):
    monkeypatch.setitem(finance.manifest["build"], "check_sources", {})
    out, doc = tmp_path / "out", tmp_path / "a.txt"
    doc.write_text("Nothing in common.", encoding="utf-8")
    build.generalize(finance, real_folder, out)
    asyncio.run(build.describe_kept(_Writer(), out))
    asyncio.run(build.check(finance, _Writer(), out, [doc]))
    g = Graph().parse(out / "additions.owl")
    classes = set(g.subjects(RDFS.label, None)) & set(g.subjects(RDF.type, OWL.Class))
    assert classes and all(g.value(c, RDFS.subClassOf) is not None for c in classes)
    cost = next(c for c in classes if str(g.value(c, RDFS.label)) == "AccumulatedAmortization")
    assert [str(x) for x in g.objects(cost, SKOS.altLabel)] == ["AccumulatedAmortisation"]
    # The same, for the run's page.
    page = json.loads((out / "review.json").read_text(encoding="utf-8"))
    row = next(c for c in page["kept"] if c["label"] == "AccumulatedAmortization")
    assert row["other_names"] == ["AccumulatedAmortisation"] and row["parent"] and row["description"] and row["companies"]
    assert len(page["kept"]) == len(classes) and all(c["why"] for c in page["dropped"])
    from fastapi import HTTPException

    from backend.app.ingestion.api import _prebuilt_details

    (tmp_path / "prebuilt-finance").symlink_to(out)
    run = {"plan": _plan(output=str(tmp_path)), "state": {}}
    assert _prebuilt_details(run)["kept"] == page["kept"] and _prebuilt_details(run)["kind"] == "prebuilt"
    with pytest.raises(HTTPException):  # another kind of run
        _prebuilt_details({"plan": _plan(output=str(tmp_path), ontology={"source": "files"}), "state": {}})


def test_links_judged_in_the_build_are_saved_and_reach_a_run_that_uses_it_as_it_is(tmp_path, finance, monkeypatch):
    """`keep` runs no judge, so what the build judged between the base's own classes
    must come with the file, and the merge must make the equivalent ones one group."""
    from backend.app.services.pipeline import run_merge

    monkeypatch.setitem(finance.manifest["build"], "check_sources", {})
    expanded = _expand_only_folder(tmp_path)
    thing, debt, bond = "http://x/Thing", "http://x/Debt", "http://x/Bond"
    data = json.loads((expanded / "merged.json").read_text(encoding="utf-8"))
    data["classes_dict"] |= {i: {"iri": i, "labels": [i[9:]], "superclasses": []} for i in (debt, bond)}
    (expanded / "merged.json").write_text(json.dumps(data), encoding="utf-8")
    (expanded / "source_class_relations.json").write_text(json.dumps({
        "declared_equivalent": [], "subclass_added": [{"child": bond, "parent": debt}],
        "groups": [{"primary": thing, "members": [{"iri": thing, "label": "t"}, {"iri": debt, "label": "d"},
                                                   {"iri": "http://x/gone", "label": "removed in the review"}]}]}),
        encoding="utf-8")
    out, doc = tmp_path / "out", tmp_path / "a.txt"
    doc.write_text("Nothing in common.", encoding="utf-8")
    build.generalize(finance, expanded, out)
    asyncio.run(build.describe_kept(_Writer(), out))
    asyncio.run(build.check(finance, _Writer(), out, [doc]))
    links = json.loads((out / "review.json").read_text(encoding="utf-8"))["links"]
    assert [(x["a_iri"], x["relation"], x["b_iri"]) for x in links] == [
        (debt, "equivalent", thing), (bond, "a kind of", debt)]

    base = tmp_path / "base.owl"
    g = Graph()
    for iri in (thing, debt, bond):
        g.add((URIRef(iri), RDF.type, OWL.Class))
        g.add((URIRef(iri), RDFS.label, Literal(iri[9:])))
    g.serialize(destination=str(base), format="xml")
    folder = run_merge(input_ontologies=[base, out / "additions.owl"], output_root=tmp_path / "o", link_equivalents=True)
    merged = {c["iri"]: c for c in json.loads((folder / "merged.json").read_text(encoding="utf-8"))["classes_dict"].values()}
    assert merged[debt]["primary_class_iri"] == merged[thing]["primary_class_iri"]
    assert merged[debt]["labels"] == ["Debt"]
    assert debt in str(merged[bond]["superclasses"])
    # Its own classes are read too, under YEGI's namespace, with their parent.
    assert thing in str(merged[FIN + "LeaseArrangement"]["superclasses"])
    from backend.app.services.source_class_relations import source_groups

    groups = source_groups(merged)  # the additions mention `debt`, the base defines it
    assert groups[debt] == {"base.owl"} and groups[FIN + "LeaseArrangement"] == {"additions.owl"}


def test_a_class_is_saved_under_yegis_namespace_whatever_the_run_called_it():
    fibo = "https://spec.edmcouncil.org/fibo/ontology/FND/x/"
    rows = [{"iri": fibo + "auditfirm", "label": "AuditFirm", "kept": True},
            {"iri": "https://example.com/ontology/merged#leaseterm", "label": "Lease term", "kept": True},
            {"iri": fibo + "goodwill", "label": "Goodwill", "kept": True}, {"iri": fibo + "no", "label": "No", "kept": False}]
    assert build.saved_iris(rows, [FIN + "Goodwill"]) == {
        fibo + "auditfirm": FIN + "AuditFirm", "https://example.com/ontology/merged#leaseterm": FIN + "LeaseTerm",
        fibo + "goodwill": FIN + "Goodwill2"}


def test_the_real_classes_can_be_merged_whatever_their_parents(real_folder, finance, tmp_path, monkeypatch):
    """The merge once refused a saved file: a parent that was only mentioned, not declared."""
    from backend.app.services.pipeline import run_merge

    monkeypatch.setitem(finance.manifest["build"], "check_sources", {})
    out, doc = tmp_path / "out", tmp_path / "a.txt"
    doc.write_text("Nothing in common.", encoding="utf-8")
    build.generalize(finance, real_folder, out)
    asyncio.run(build.describe_kept(_Writer(), out))
    asyncio.run(build.check(finance, _Writer(), out, [doc]))
    folder = run_merge(input_ontologies=[out / "additions.owl"], output_root=tmp_path / "o", link_equivalents=True)
    merged = json.loads((folder / "merged.json").read_text(encoding="utf-8"))["classes_dict"].values()
    page = json.loads((out / "review.json").read_text(encoding="utf-8"))["kept"]
    assert page and {c["iri"] for c in page} <= {c["iri"] for c in merged if c.get("superclasses")}
    g = Graph().parse(out / "additions.owl")
    for prop in (RDFS.subClassOf, OWL.equivalentClass):
        assert all((b, RDF.type, OWL.Class) in g for b in g.objects(None, prop))


def test_a_saved_file_that_names_a_company_or_holds_more_than_it_may_is_refused(tmp_path, finance):
    path, cls = tmp_path / "additions.owl", URIRef("http://x/A")

    def saved(*extra) -> Path:
        g = Graph()
        for t in ((cls, RDF.type, OWL.Class), (cls, RDFS.label, Literal("Lease")), *extra):
            g.add(t)
        g.serialize(destination=str(path), format="xml")
        return path

    idx = copycheck.Index()
    build._final_gate(idx, saved(), {str(cls)}, set(), finance)
    for bad, why in (((cls, RDFS.comment, Literal("A lease of Tesla.")), "names companies"),
                     ((cls, RDFS.seeAlso, Literal("page 3")), "more about its classes"),
                     ((URIRef("http://x/i"), RDF.type, OWL.NamedIndividual), "individuals"),
                     ((URIRef("http://x/B"), RDF.type, OWL.Class), "not kept"),
                     ((URIRef("http://x/base"), RDFS.comment, Literal("New text.")), "text to classes of the base")):
        with pytest.raises(RuntimeError, match=why):
            build._final_gate(idx, saved(bad, (URIRef("http://x/base"), RDF.type, OWL.Class)), {str(cls)},
                              {"http://x/base"}, finance)


def test_the_approved_file_is_committed_and_shipped_unchanged():
    """Everyone gets additions.owl from the repository and the image: git must not
    ignore it or convert its line endings (its hash is checked), nor Docker leave it out."""
    assert "prebuilt_ontologies/**/additions.owl -text" in (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    for name in (".gitignore", ".dockerignore"):
        path = REPO_ROOT / name
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        assert not [x for x in lines if x.startswith(("prebuilt_ontologies", "*.owl", "**/*.owl", "additions"))]
    assert "COPY prebuilt_ontologies ./prebuilt_ontologies" in (REPO_ROOT / "backend/Dockerfile").read_text(encoding="utf-8")


@pytest.mark.parametrize(("label", "word"), [
    ("LeaseAgreement", "lease"), ("AmortisedAmount", None), ("Shareholders' meeting", "shareholder"),
    ("GoingConcern", "going concern"), ("Taxes paid", "tax"), ("Foreign exchange loss", "foreign exchange"),
    ("AuditorIndependence", "auditor"), ("PressRelease", None), ("Taxonomy", None), ("Exchange", None),
    ("ConcernGoing", None), ("SharedService", None), ("Battery", None), ("Vehicle", None)])
def test_a_finance_word_in_the_name_counts_as_whole_words(finance, label, word):
    assert support.domain_word(label, finance.manifest["build"]["domain_names"]) == word


def test_nothing_kept_is_not_a_crash(tmp_path, finance):
    folder = _expand_only_folder(tmp_path)
    data = json.loads((folder / "merged.json").read_text(encoding="utf-8"))
    data["classes_dict"]["Thing"]["labels"] = ["Thing"]  # no finance parent left
    data["classes_dict"]["Lease"]["labels"], data["classes_dict"]["Hedge"]["labels"] = ["Arrangement"], ["Fence"]
    (folder / "merged.json").write_text(json.dumps(data), encoding="utf-8")
    assert build.generalize(finance, folder, tmp_path / "out")["kept"] == 0
    assert asyncio.run(build.describe_kept(_Writer(), tmp_path / "out"))["described"] == 0


# --- the copy and name check, and the saved file ------------------------------------------

def test_a_missing_check_source_stops_the_build(tmp_path, finance):
    manifest = json.loads(json.dumps(finance.manifest))
    manifest["build"]["check_sources"] = {"definitions": ["nowhere/*/concepts.csv"]}
    with pytest.raises(catalog.PrebuiltError, match="nowhere"):
        copycheck.build_index([], manifest, {}, check_root=tmp_path)
    with pytest.raises(catalog.PrebuiltError, match="check-sources"):
        copycheck.build_index([], manifest, {})  # no folder found at all


def test_the_check_files_are_found_beside_the_documents_inside_the_mount(tmp_path, finance):
    """In the container the build's documents and the check files are both under
    the read-only documents mount: <mount>/smoke and <mount>/check-sources."""
    mount = tmp_path / "data" / "documents"
    (mount / "smoke").mkdir(parents=True)
    assert catalog.check_folder(mount / "smoke") is None
    root = mount / "check-sources"
    for pattern, header in (("sec/main/concepts.csv", "label,description"), ("gleif/entities.csv", "entity__legalName__name"),
                            ("gleif/entities__entity__otherNames.csv", "name"),
                            ("gleif/entities__entity__transliteratedOtherNames.csv", "name"),
                            ("companies/companies.csv", "company")):
        (root / pattern).parent.mkdir(parents=True, exist_ok=True)
        (root / pattern).write_text(header + "\n", encoding="utf-8")
    assert catalog.check_folder(mount / "smoke") == root
    assert catalog.missing_check_files(finance, root) == []
    (root / "companies" / "companies.csv").unlink()
    assert catalog.missing_check_files(finance, root) == ["companies/companies.csv"]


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
        self.names: list[tuple[str, ...]] = []  # groups of labels it calls synonyms

    def synonyms(self, user: str) -> list[list[int]]:
        number = {m[2]: int(m[1]) for m in re.finditer(r"^(\d+)\. (.+?) \|", user, re.M)}
        return [[number[x] for x in g] for g in self.names]

    async def chat(self, task: str, *, system: str, user: str, **_: object) -> _Reply:
        assert task == describe.TASK and "Escondida" not in user
        if system == describe.SYNONYMS:
            self.asked_synonyms = user
            return _Reply(json.dumps({"groups": self.synonyms(user)}))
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
    assert g.value(onto, DCTERMS.license) == URIRef(catalog.CC_BY)
    assert str(g.value(onto, DCTERMS.creator)) == str(g.value(onto, DCTERMS.rightsHolder)) == catalog.AUTHOR
    assert str(g.value(onto, DCTERMS.rights)) == catalog.ADDITIONS_LICENCE
    assert "1 financial filings of 1 companies" in str(g.value(onto, DCTERMS.description))  # what it read
    assert "gpt-6.1-terra" in str(g.value(onto, DCTERMS.description))
    assert {str(s) for s in g.objects(onto, DCTERMS.source)} >= {"YEGI core ontologies"}
    assert g.value(onto, URIRef("http://www.w3.org/ns/prov#wasDerivedFrom")) is not None
    lease = URIRef(FIN + "LeaseArrangement")
    assert str(g.value(lease, URIRef(FIN + "origin"))) == statements.FILINGS
    assert int(g.value(lease, URIRef(FIN + "supportingCompanies"))) == 3
    saved = (out / "additions.owl").read_text(encoding="utf-8")
    assert "Escondida" not in saved
    # Text the expand-only run read from a filing (a proposal's description, or one
    # appended to an existing class it matched loosely) never reaches the file.
    assert "copied from the filing" not in saved and "Appended by a loose match" not in saved
    md = (out / "classes.md").read_text(encoding="utf-8")
    assert "# Kept classes (3)" in md and "# Dropped classes (4)" in md


def test_the_description_lists_the_edgar_filings_and_no_class_names_a_company(finance, tmp_path):
    files = finance.corpus()["files"]
    assert {f["source"] for f in files} == {"EDGAR"}
    documents = [tmp_path / f["file"] for f in files]
    (tmp_path / "x").mkdir()
    path = build.write_additions(finance, tmp_path, [], {}, {}, {"expanded": str(tmp_path / "x")}, documents)
    g = Graph().parse(path)
    onto = next(g.subjects(RDF.type, OWL.Ontology))
    said = str(g.value(onto, DCTERMS.description))
    assert f"from {len(files)} public SEC EDGAR filings of {len({f['company'] for f in files})} companies" in said
    assert all(f"{f['company']} {f['filing']} {f['year']} ({f['standard']})" in said for f in files)
    idx = copycheck.Index()
    build._final_gate(idx, path, set(), set(), finance)
    g.add((onto, DCTERMS.title, Literal(f"Built from {files[0]['file']}.")))  # a file name is refused even there
    g.serialize(path, format="xml")
    with pytest.raises(RuntimeError, match="names companies"):
        build._final_gate(idx, path, set(), set(), finance)


def test_corrections_made_in_the_review_are_applied(real_folder, finance, tmp_path, monkeypatch):
    """A parent, a synonym merge and a link a person corrected; what is kept does not change."""
    before = _real(real_folder, finance)
    monkeypatch.setitem(finance.manifest["build"], "corrections", {
        "parents": {DC + "FinancialStatements": ["DepreciationExpense", "NotKeptInThisBuild"]},
        "not_synonyms": [["AccountingFirm", "AuditFirm"]], "not_links": [["http://x/A", "http://x/B"]]})
    after = _real(real_folder, finance)
    assert after["DepreciationExpense"].parent == DC + "FinancialStatements" != before["DepreciationExpense"].parent
    assert {k for k, v in after.items() if v.kept} == {k for k, v in before.items() if v.kept}
    out = tmp_path / "out"
    build.generalize(finance, real_folder, out)
    writer = _Writer()
    writer.names = [("AuditFirm", "AccountingFirm")]
    assert asyncio.run(build.describe_kept(writer, out, p=finance))["synonyms_merged"] == 0
    v = {x["label"]: x for x in json.loads((out / "verdicts.json").read_text(encoding="utf-8"))}
    assert v["AuditFirm"]["kept"] and v["AccountingFirm"]["kept"]
    assert any("class: DepreciationExpense | parent: FinancialStatements" in c for c in writer.calls)

    folder = tmp_path / "links"
    folder.mkdir()
    (folder / "merged.json").write_text(json.dumps({"classes_dict": {i: {"iri": i} for i in ("http://x/A", "http://x/B")}}),
                                        encoding="utf-8")
    (folder / "source_class_relations.json").write_text(json.dumps(
        {"groups": [{"primary": "http://x/B", "members": [{"iri": "http://x/A"}]}]}), encoding="utf-8")
    gen = {"expanded": str(folder), "reviewed": str(folder)}
    assert len(build.judged_links(gen)) == 1 and build.judged_links(gen, not_links=[["http://x/A", "http://x/B"]]) == []

    monkeypatch.setitem(finance.manifest["build"], "corrections", {"parents": {"http://x/None": ["DepreciationExpense"]}})
    with pytest.raises(ValueError, match="not a class of the base"):
        _real(real_folder, finance)


def test_the_description_says_what_the_ontology_covers(finance, tmp_path):
    path = build.write_additions(finance, tmp_path, [], {}, {}, {"expanded": str(tmp_path)}, [])
    g = Graph().parse(path)
    said = str(g.value(next(g.subjects(RDF.type, OWL.Ontology)), DCTERMS.description))
    for x in ("corporate disclosure", "risk, cybersecurity, climate, human capital, legal", "not only accounting"):
        assert x in said
    assert "corporate disclosure" in finance.manifest["summary"]
    version = re.search(r'^version = "(.+)"', (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    assert f"YEGI {version}, " in said and "unknown" not in said


def test_the_description_and_the_manifest_name_the_models_of_the_ledger(real_folder, finance, tmp_path, monkeypatch):
    async def asked() -> dict[str, list[str]]:
        return {"m-big": ["class_proposal", "class_definition_writer"], "m-other": [build.PROBE]}

    monkeypatch.setattr(build.budget, "models_used", asked)
    monkeypatch.setitem(finance.manifest["build"], "check_sources", {})
    out, doc = tmp_path / "out", tmp_path / "a.txt"
    doc.write_text("Nothing in common.", encoding="utf-8")
    build.generalize(finance, real_folder, out)
    asyncio.run(build.describe_kept(_Writer(), out))
    asyncio.run(build.check(finance, _Writer(), out, [doc]))
    models = ["m-big (proposing classes, judging synonyms and writing descriptions)",
              "m-other (only reading the rate limit before the build)"]
    g = Graph().parse(out / "additions.owl")
    said = str(g.value(next(g.subjects(RDF.type, OWL.Ontology)), DCTERMS.description))
    assert f"Models: {'; '.join(models)}. YEGI " in said
    domain = tmp_path / "finance"
    shutil.copytree(finance.folder, domain, ignore=shutil.ignore_patterns("sources"))
    build.approve(catalog.Prebuilt(finance.id, domain, finance.manifest), out)
    saved = yaml.safe_load((domain / "manifest.yaml").read_text(encoding="utf-8"))
    assert saved["approved"]["provenance"]["models"] == models


def test_a_description_that_stays_copied_is_dropped(tmp_path, finance, monkeypatch):
    expanded = _expand_only_folder(tmp_path)
    doc = tmp_path / "a.txt"
    doc.write_text("A general kind of hedge.", encoding="utf-8")  # too short to count
    monkeypatch.setitem(finance.manifest["build"], "check_sources", {})
    out = tmp_path / "out"
    build.generalize(finance, expanded, out)

    class Copier(_Writer):
        async def chat(self, task, *, system, user, **_):
            if system == describe.SYNONYMS:
                return _Reply('{"groups": []}')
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


@pytest.mark.skipif(not hasattr(__import__("os"), "geteuid") or __import__("os").geteuid() == 0,
                    reason="a read-only folder is writable for root, and Windows has no such mode bits")
def test_a_domain_folder_that_cannot_be_written_saves_nothing(tmp_path, finance):
    domain = tmp_path / "finance"
    shutil.copytree(finance.folder, domain, ignore=shutil.ignore_patterns("sources"))
    p = catalog.Prebuilt("finance", domain, yaml.safe_load((domain / "manifest.yaml").read_text(encoding="utf-8")))
    out = tmp_path / "out"
    out.mkdir()
    (out / "additions.owl").write_text("<rdf:RDF/>", encoding="utf-8")
    (domain / "additions.owl").unlink(missing_ok=True)  # the approved one ships in the folder
    domain.chmod(0o555)
    try:
        with pytest.raises(catalog.PrebuiltError, match="10001"):
            build.approve(p, out)
        assert not (domain / "additions.owl").exists()
    finally:
        domain.chmod(0o755)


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


@pytest.mark.parametrize("saved", [None, rules.KEEP, rules.EXPAND, rules.PRUNE])
def test_choose_for_me_uses_a_prebuilt_ontology_as_it_is(saved):
    title = "Prebuilt Finance ontology"
    settings = {"ontology_mode": saved} if saved else {}
    d = _decide(rules.CHOOSE_FOR_ME, rules.Choices(), saved=settings, prebuilt=title)
    assert d.values["ontology_mode"] == rules.KEEP and d.values["corpus"] == rules.FULL
    assert "as it is" in d.record[0]["why"] and not d.questions
    # Extending it is the user's own choice; pruning it is refused in both modes.
    told = rules.Choices(ontology_mode=rules.EXPAND)
    assert _decide(rules.CHOOSE_FOR_ME, told, saved=settings, prebuilt=title).values["ontology_mode"] == rules.EXPAND
    for mode in (rules.CHOOSE_FOR_ME, rules.GUIDED):
        with pytest.raises(ValueError, match="as it is"):
            _decide(mode, rules.Choices(ontology_mode=rules.PRUNE), prebuilt=title)
    assert "ontology_mode" in _decide(rules.GUIDED, rules.Choices(), saved=settings, prebuilt=title).questions
    # Only data tables: no classes are added for them either.
    tables = rules.decide(rules.CHOOSE_FOR_ME, rules.Facts(tables=2, prebuilt=title), rules.Choices(), {"ingestion": settings})
    assert tables.values["ontology_mode"] == rules.KEEP and tables.values["classes_from_tables"] is False


def test_guided_offers_a_prebuilt_ontology_as_it_is_or_expanded():
    from backend.app.ingestion.cli import _question

    flag, text, options = _question("ontology_mode", rules.Facts(prebuilt="Prebuilt Finance ontology"))
    assert flag == "--ontology-mode" and options == [rules.KEEP, rules.EXPAND] and "recommended" in text
    assert rules.PRUNE in _question("ontology_mode", rules.Facts())[2]


def test_a_prebuilt_ontology_used_as_it_is_has_no_ontology_step_or_cost():
    plan = _plan(ontology={"source": "prebuilt", "build": False, "approved": True, "domain": "finance", "files": []},
                 ontology_mode=rules.KEEP, corpus=rules.FULL)
    names = stage_names(plan)
    assert names[:4] == ["merge", "copy-database", "load-ontology", "register-documents"]
    assert not [n for n in names if n.startswith("review-") or "expand" in n]
    c = Context(plan, {}, output=Path("/o"))
    assert "--link-equivalents" in COMMANDS["merge"].command(c)
    assert "--link-equivalents" not in COMMANDS["merge"].command(Context(plan | {"ontology_mode": rules.EXPAND}, {},
                                                                         output=Path("/o")))
    models = yaml.safe_load((REPO_ROOT / "config" / "models.openai.example.yaml").read_text(encoding="utf-8"))
    items = [{"status": "eligible", "kind": "pdf", "tokens_low": 90_000, "tokens_high": 110_000, "path": "a.pdf"}]
    assert "expand-ontology" not in estimates.estimate(plan, items, models)["stages"]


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
    using = stage_names(_plan(ontology={"source": "prebuilt", "build": False, "approved": True, "domain": "finance"},
                              corpus=rules.FULL))
    assert using[:3] == ["merge", "expand-ontology", "review-expanded-ontology"] and "publish" in using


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


def test_the_base_annotation_files_are_the_ones_duplicate_pairing_ignores():
    """source_class_relations groups classes by source ontology and leaves out the
    files that only annotate; the base must keep writing them under those names."""
    from backend.app.services.source_class_relations import ANNOTATION_ONLY_SUFFIXES

    text = (REPO_ROOT / "backend" / "app" / "prebuilt" / "catalog.py").read_text(encoding="utf-8")
    for suffix in ANNOTATION_ONLY_SUFFIXES:
        assert f'f"{{p.id}}{suffix}"' in text


def test_the_review_gets_a_duplicate_report(tmp_path, finance):
    """Pairs found and dropped by the cap, judged relations, the primary of groups
    with a statement class, and same-name classes left unlinked."""
    folder = _expand_only_folder(tmp_path)
    data = json.loads((folder / "merged.json").read_text(encoding="utf-8"))
    data["classes_dict"] |= {
        "A": {"iri": "http://core.org/Swap", "labels": ["Swap"], "superclasses": [], "sources": ["core.owl"]},
        "B": {"iri": "http://fibo.org/Swap", "labels": ["swap"], "superclasses": [],
              "sources": ["f.zip::fibo/x.rdf", "finance-origins.owl"]},
        "C": {"iri": "http://fibo.org/Other/Swap", "labels": ["Swap"], "superclasses": [],
              "sources": ["f.zip::fibo/y.rdf"]},  # same source ontology as B: not a duplicate
    }
    (folder / "merged.json").write_text(json.dumps(data), encoding="utf-8")
    revenue = DC + "Revenue"
    (folder / "source_class_relations.json").write_text(json.dumps({
        "candidates": {"same_name": 2, "embedding_found": 310, "max_pairs": 300},
        "counts": {"candidates_found": 312, "dropped_by_cap": 10},
        "declared_equivalent": [{"a": "x", "b": "y"}],
        "judged": [{"relation": "equivalent"}, {"relation": "different"}, {"relation": "different"}],
        "groups": [{"primary": revenue, "members": [{"iri": revenue, "label": "Revenue"},
                                                     {"iri": "http://fibo.org/Revenue", "label": "revenue"}]}],
        "subclass_added": [{}], "subclass_refused": [],
    }), encoding="utf-8")
    s = build.generalize(finance, folder, tmp_path / "out")["duplicates"]
    assert s["dropped_by_cap"] == 10 and s["judged"] == {"different": 2, "equivalent": 1}
    assert s["groups_with_statement_classes"] == 1
    assert s["unlinked_same_name"] == 2  # core x FIBO twice; the two FIBO ones are one ontology
    md = (tmp_path / "out" / "duplicates.md").read_text(encoding="utf-8")
    assert "| not judged |" in md
    assert "dropped by the 300-pair cap: 10" in md and f"| {revenue} |" in md


# --- the words of a domain are data ---------------------------------------------------------

def test_the_words_of_finance_are_not_in_the_code():
    words = re.compile(r"financ|\bgaap\b|\bifrs\b|edgar|shareholder|stockholder|equity holder|net of tax|\busd\b|consolidated|"
                       r"\(loss|dividend|\bthe filings", re.I)
    for rel in ("prebuilt/support.py", "prebuilt/build.py", "services/structured/class_names.py"):
        lines = (REPO_ROOT / "backend/app" / rel).read_text(encoding="utf-8").splitlines()
        # finance#: the address every domain's annotations have (catalog.FIN_NS)
        assert not [x for x in lines if words.search(x.replace("finance#", ""))], rel


def test_another_domain_is_described_in_its_own_words(finance, monkeypatch):
    monkeypatch.delitem(finance.manifest["build"], "wording")
    assert "financ" not in json.dumps(finance.wording) and finance.wording["documents"] == "documents"
    monkeypatch.setitem(finance.manifest["build"], "wording", {"documents": "field notes"})
    assert finance.wording["documents"] == "field notes" and finance.wording["concept"] == "concept of the domain"


def test_finance_column_words_travel_in_the_ontology(finance, tmp_path):
    from backend.app.services.structured.class_names import NAME_RULES, NameRules, normalize

    path = tmp_path / "s.owl"
    statements.write_statements(finance, path)
    saved = str(Graph().parse(path).value(URIRef(FIN + "FinancialStatementItem"), URIRef(NAME_RULES)))
    assert json.loads(saved) == finance.statements()["column_names"]
    column = "Consolidated net income (loss), net of tax"
    assert normalize(column, NameRules.of([{NAME_RULES: [saved]}])) == "net income"
    assert normalize(column) == "consolidated net income loss net of tax"


def test_the_authors_link_says_who_decided_it(finance):
    x = next(x for x in finance.additions_links()["equivalent"] if x["class"] == FIN + "TaxProvision")
    assert x["main_class"] == DC + "IncomeTax" and "not the judge" in x["decided_by"]
    assert x["reason"] == "provision for income taxes is income-tax expense (current and deferred)"
