"""The core statement set, the links to the core ontologies and the class origins,
written as small OWL files that the merge reads with the rest of the base.

Statement concepts are grouped under income-statement, balance-sheet and
cash-flow item classes and carry their period type, unit kind, balance and
alternative names (skos:altLabel). A concept the core ontologies already have
(domain-concepts Revenue, NetIncome, ...) is annotated, not copied; when several
concepts point at the same core class, they become its subclasses.
"""
from __future__ import annotations

import collections
import zipfile
from pathlib import Path

from rdflib import OWL, RDF, RDFS, SKOS, Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, XSD

from backend.app.core.config import REPO_ROOT
from backend.app.prebuilt.catalog import FIN_NS, Prebuilt

FIN = Namespace(FIN_NS)
DC = Namespace("https://veerla-ramrao.ai/ontology/domain-concepts#")
MEASURE = DC.Measure

# Origins (fin:origin), shown in Protégé and kept in the database's class annotations.
CORE, FIBO, COMMONS, FILINGS, STATEMENT_SET = (
    "core", "FIBO", "Commons", "from the filings", "core statement set")

GROUPS = {
    "FinancialStatementItem": ("Financial statement item",
                               "An amount, count or ratio reported in an entity's financial statements."),
    "IncomeStatementItem": ("Income statement item",
                            "An item reported for a period in the income statement or statement of comprehensive "
                            "income."),
    "BalanceSheetItem": ("Balance sheet item",
                         "An item reported at a point in time in the balance sheet (statement of financial "
                         "position)."),
    "CashFlowStatementItem": ("Cash flow statement item",
                              "An item reported for a period in the statement of cash flows."),
}

ANNOTATIONS = {
    "periodType": "Whether the item is measured over a period (duration) or at a point in time (instant).",
    "unitKind": "What the item is measured in: monetary, shares, per share or ratio.",
    "balance": "Whether the item normally increases on the debit or the credit side (none for cash flows, "
               "shares and ratios).",
    "origin": "Where the class comes from: core, FIBO, Commons, from the filings, or core statement set.",
    "supportingCompanies": "How many different companies' filings proposed the class (classes from the filings).",
    "reportedBy": "How many companies of the counted set report this statement item (core statement set).",
}


def _graph() -> Graph:
    g = Graph()
    g.bind("fin", FIN)
    g.bind("dc", DC)
    g.bind("skos", SKOS)
    g.bind("dcterms", DCTERMS)
    return g


def _declare_annotations(g: Graph) -> None:
    for name, comment in ANNOTATIONS.items():
        g.add((FIN[name], RDF.type, OWL.AnnotationProperty))
        g.add((FIN[name], RDFS.comment, Literal(comment, lang="en")))


def _header(g: Graph, iri: str, title: str, description: str) -> URIRef:
    onto = URIRef(iri)
    g.add((onto, RDF.type, OWL.Ontology))
    g.add((onto, DCTERMS.title, Literal(title, lang="en")))
    g.add((onto, DCTERMS.description, Literal(description, lang="en")))
    license_additions(g, onto)
    return onto


def license_additions(g: Graph, onto: URIRef) -> None:
    """CC BY 4.0, (c) the author, attribution required; FIBO and Commons stay MIT."""
    from backend.app.prebuilt.catalog import ADDITIONS_LICENCE, AUTHOR, CC_BY

    g.add((onto, DCTERMS.license, URIRef(CC_BY)))
    g.add((onto, DCTERMS.rightsHolder, Literal(AUTHOR)))
    g.add((onto, DCTERMS.creator, Literal(AUTHOR)))
    g.add((onto, DCTERMS.rights, Literal(ADDITIONS_LICENCE, lang="en")))


def statement_iris(p: Prebuilt) -> dict[str, str]:
    """{concept id: class IRI} of the statement set."""
    concepts = p.statements().get("concepts") or []
    shared = collections.Counter(c.get("core_class") for c in concepts if c.get("core_class"))
    return {c["id"]: (str(DC[c["core_class"]]) if c.get("core_class") and shared[c["core_class"]] == 1
                      else str(FIN[c["id"]])) for c in concepts}


def write_statements(p: Prebuilt, path: Path) -> None:
    g = _graph()
    _header(g, f"{FIN_NS.rstrip('#')}/statements", f"{p.title}: core statement set",
            (p.statements().get("about") or "").strip())
    _declare_annotations(g)
    for name, (label, comment) in GROUPS.items():
        g.add((FIN[name], RDF.type, OWL.Class))
        g.add((FIN[name], RDFS.label, Literal(label, lang="en")))
        g.add((FIN[name], RDFS.comment, Literal(comment, lang="en")))
        g.add((FIN[name], RDFS.subClassOf, FIN.FinancialStatementItem if name != "FinancialStatementItem" else MEASURE))
        g.add((FIN[name], FIN.origin, Literal(STATEMENT_SET)))
    concepts = p.statements().get("concepts") or []
    iris = statement_iris(p)
    for c in concepts:
        cls = URIRef(iris[c["id"]])
        reuse = str(cls).startswith(str(DC))
        g.add((cls, RDF.type, OWL.Class))
        g.add((cls, RDFS.subClassOf, FIN[c["group"]]))
        if not reuse:  # a new class: its own name and description
            g.add((cls, RDFS.label, Literal(c["label"], lang="en")))
            g.add((cls, RDFS.comment, Literal(c["description"], lang="en")))
            if c.get("core_class"):
                g.add((cls, RDFS.subClassOf, DC[c["core_class"]]))
        if c.get("broader"):  # a part of another statement concept, e.g. the parent's share of net income
            g.add((cls, RDFS.subClassOf, URIRef(iris[c["broader"]])))
        g.add((cls, FIN.origin, Literal(CORE if reuse else STATEMENT_SET)))
        for key, prop in (("period_type", FIN.periodType), ("unit_kind", FIN.unitKind), ("balance", FIN.balance)):
            g.add((cls, prop, Literal(c[key])))
        if c.get("reported_by") is not None:
            g.add((cls, FIN.reportedBy, Literal(int(c["reported_by"]), datatype=XSD.integer)))
        for alt in [c["label"]] * reuse + list(c.get("alternative_names") or []):
            g.add((cls, SKOS.altLabel, Literal(alt, lang="en")))
    g.serialize(destination=str(path), format="xml")


def write_links(p: Prebuilt, path: Path) -> None:
    g = _graph()
    _header(g, f"{FIN_NS.rstrip('#')}/{p.id}-links", f"{p.title}: links to the core ontologies",
            "owl:equivalentClass links between the prebuilt sources and YEGI's core ontologies.")
    for a, b in p.manifest.get("core_links") or []:
        g.add((URIRef(a), RDF.type, OWL.Class))
        g.add((URIRef(a), OWL.equivalentClass, URIRef(b)))
    g.serialize(destination=str(path), format="xml")


def origin_of(iri: str) -> str | None:
    if "spec.edmcouncil.org/fibo" in iri:
        return FIBO
    if "omg.org/spec/Commons" in iri or "omg.org/spec/LCC" in iri:
        return COMMONS
    return None


def _classes(data: bytes, fmt: str) -> set[str]:
    g = Graph()
    g.parse(data=data, format=fmt)
    return {str(s) for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)}


def write_origins(p: Prebuilt, archive: Path, path: Path) -> int:
    """fin:origin for every class of the sources (FIBO, Commons) and of the core
    ontologies (core). One file at a time, so memory stays small. Returns the
    number of classes of the base."""
    from backend.app.services.core_ontologies import CORE as CORE_FILES

    g = _graph()
    _header(g, f"{FIN_NS.rstrip('#')}/{p.id}-origins", f"{p.title}: class origins",
            "Where each class of the prebuilt base comes from.")
    _declare_annotations(g)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            for iri in _classes(z.read(name), "xml"):
                if origin := origin_of(iri):  # declared, or the merge drops the annotation
                    g.add((URIRef(iri), RDF.type, OWL.Class))
                    g.add((URIRef(iri), FIN.origin, Literal(origin)))
    for rel in CORE_FILES:
        f = REPO_ROOT / rel
        fmt = "turtle" if f.suffix == ".ttl" else "xml"
        for iri in _classes(f.read_bytes(), fmt):
            g.add((URIRef(iri), RDF.type, OWL.Class))
            g.add((URIRef(iri), FIN.origin, Literal(CORE)))
    g.serialize(destination=str(path), format="xml")
    classes = set(g.subjects(FIN.origin, None)) | {URIRef(i) for i in statement_iris(p).values()}
    return len(classes) + len(GROUPS)


# --- alternative names, for table columns -------------------------------------

def name_index(p: Prebuilt) -> dict[str, str]:
    """{lookup key: class IRI} over every statement concept's label and
    alternative names, as table loading builds it (structured/class_names.py)."""
    from backend.app.services.structured.class_names import index

    iris = statement_iris(p)
    return index([(iris[c["id"]], c["label"], list(c.get("alternative_names") or []))
                  for c in p.statements().get("concepts") or []])


def match_column(name: str, idx: dict[str, str]) -> str | None:
    """The statement class a table column (or measure) name means, else None."""
    from backend.app.services.structured.class_names import lookup

    return lookup(idx, name)
