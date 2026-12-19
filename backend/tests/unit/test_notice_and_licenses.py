"""NOTICE and the license annotations of YEGI's own ontologies."""
from __future__ import annotations

from pathlib import Path

import pytest
import rdflib
from rdflib.namespace import DCTERMS, OWL, RDF

ROOT = Path(__file__).resolve().parents[3]
CORE = ROOT / "source_ontologies" / "core_ontologies"
# Classes, object properties, data properties, instances. Update on purpose when an ontology changes.
OWN = {
    "viao_intelligence_artifact_ontology_v2.owl": (19, 17, 17, 0),
    "domain_concepts.owl": (333, 7, 0, 0),
    "geography_ontology.owl": (283, 4, 0, 0),
    "geography_features_extension.owl": (7, 1, 0, 0),
}


def test_notice_names_the_owner_the_license_and_the_ontologies() -> None:
    text = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert text.startswith(
        "YEGI (Your End-to-end GraphRAG Implementation)\nCopyright 2026 Veerla Venkata Ram Rao\n"
        "https://veerla-ramrao.ai\n\nThis product is licensed under the Apache License, Version 2.0.\n"
        "See the LICENSE file for details.\n")
    for name in ("VIAO", "Domain concepts", "Geography ontology", "Geography features", "licenses/by/4.0/"):
        assert name in text


@pytest.mark.parametrize("name", OWN)
def test_own_ontology_carries_its_license(name: str) -> None:
    g = rdflib.Graph().parse(str(CORE / name), format="xml")
    (header,) = g.subjects(RDF.type, OWL.Ontology)
    assert [str(o) for o in g.objects(header, DCTERMS.license)] == ["https://creativecommons.org/licenses/by/4.0/"]
    assert [str(o) for o in g.objects(header, DCTERMS.rights)] == [
        "Copyright 2026 Veerla Venkata Ram Rao. Licensed under CC BY 4.0."]
    counts = tuple(len({s for s in g.subjects(RDF.type, k) if isinstance(s, rdflib.URIRef)}) for k in (
        OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.NamedIndividual))
    assert counts == OWN[name]
