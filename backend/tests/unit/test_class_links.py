"""How a table column is given its class, and the record of it (structured/class_names.py)."""
from __future__ import annotations

import json

from backend.app.services.structured.class_names import NAME_RULES, ClassNames
from backend.app.services.structured.concepts import link_owners
from backend.app.services.structured.profiler import ClassIndex, _apply_concepts

ALT = "http://www.w3.org/2004/02/skos/core#altLabel"
NAMES = ClassNames([("x:Weight", "Body weight", ["mass of patient"]), ("x:PatientMass", "Patient mass", []),
                    ("x:Dose", "Dose", ["quantity given"])], {"x:PatientMass": "x:Weight"})


def test_exact_name_then_other_name_and_the_main_class_of_a_group():
    assert NAMES.match("Body weight") == ("x:Weight", "exact name", "Body weight", "Body weight")
    assert NAMES.match("Quantity_given") == ("x:Dose", "other name", "quantity given", "Quantity_given")
    assert NAMES.match("Patient Mass")[0] == "x:Weight"  # the second class of the group leads to its main class
    assert NAMES.match("Colour") is None


def test_an_other_name_two_classes_of_one_group_share_is_not_ambiguous():
    entries = [("x:A", "A", ["shared"]), ("x:B", "B", ["shared"])]
    assert ClassNames(entries).match("shared") is None
    assert ClassNames(entries, {"x:B": "x:A"}).match("shared")[0] == "x:A"


def test_the_columns_own_name_beats_the_model_and_the_models_choice_is_kept():
    idx = ClassIndex({"x:Dose": {"labels": ["Dose"], "annotations": {ALT: ["quantity given"]}},
                      "x:Amount": {"labels": ["Amount of substance"]}})
    meta = {"table_name": "t", "metrics": [], "filters": [], "queries": [], "columns": [
        {"name": "quantity_given", "source_name": "Quantity given", "_concept": {"iri": "x:Amount", "label": None}},
        {"name": "z", "source_name": "Z", "_concept": {"iri": "x:Amount", "label": None}},
        {"name": "dose", "source_name": "Dose", "_concept": None}]}
    _apply_concepts(meta, idx)
    a, b, c = meta["columns"]
    assert a["class_iri"] == "x:Dose" and a["class_link"] == {
        "method": "other name", "name": "quantity given", "text": "Quantity given",
        "alternative": {"iri": "x:Amount", "label": "Amount of substance", "method": "model"}}
    assert b["class_iri"] == "x:Amount" and b["class_link"]["method"] == "model"
    assert c["class_link"] == {"method": "exact name", "name": "Dose", "text": "Dose"}


def test_choosing_again_changes_nothing_and_a_persons_choice_stays():
    col = {"name": "dose", "source_name": "Dose", "class_iri": "x:Weight", "class_label": "Body weight",
           "class_link": {"method": "model", "name": "Weight"}}
    mine = {"name": "dose2", "source_name": "Dose", "class_iri": "x:Weight", "class_label": "Body weight",
            "class_link": {"method": "person", "name": "Body weight"}}
    meta = {"columns": [col, mine]}
    link_owners(meta, NAMES)
    first = dict(col)
    link_owners(meta, NAMES)
    assert col == first and col["class_iri"] == "x:Dose" and col["class_link"]["alternative"]["iri"] == "x:Weight"
    assert mine["class_iri"] == "x:Weight" and mine["class_link"]["method"] == "person"


def test_a_measure_takes_its_columns_name_unless_it_reads_only_some_rows():
    cols = [{"name": "quantity_given", "source_name": "Quantity given"}]
    whole = {"label": "Total", "measure": {"id": "m", "value_column": "quantity_given"}}
    part = {"label": "Body weight", "measure": {"id": "n", "value_column": "quantity_given",
                                               "item": {"column": "k", "values": ["weight"]}}}
    link_owners({"columns": cols, "measures": [whole, part]}, NAMES)
    assert whole["class_iri"] == "x:Dose" and part["class_iri"] == "x:Weight"


def test_a_class_changed_in_the_review_is_recorded_as_a_persons():
    from backend.app.services.structured.md_io import _chosen_by_person

    kept = {"class_iri": "x:Dose", "class_label": "Dose", "class_link": {"method": "model", "name": "Dose"}}
    _chosen_by_person(kept, ("x:Dose", "Dose"))
    assert kept["class_link"]["method"] == "model"
    removed = {"class_iri": None, "class_label": None}
    _chosen_by_person(removed, ("x:Dose", "Dose"))
    link_owners({"columns": [{**removed, "name": "dose", "source_name": "Dose"}]}, NAMES)
    assert removed["class_link"]["method"] == "person" and removed["class_iri"] is None


def _query(section, column, agg="max", **query):
    select = [{"column": column, "agg": agg, "as": "x"}] if section == "metrics" else ["other"]
    return {"id": "q", "label": "Written by the model", "class_iri": "x:Weight", "class_label": "Body weight",
            "class_link": {"method": "model", "name": "Weight"}, "query": {"select": select, **query}}


COLUMNS = [{"name": "quantity_given", "source_name": "Quantity given"}, {"name": "other", "source_name": "Other"}]


def test_a_stored_query_takes_the_name_of_its_one_column():
    metric = _query("metrics", "quantity_given", where=[{"column": "other", "op": "=", "param": "p"}])
    chosen = _query("filters", None, where=[{"column": "quantity_given", "op": "=", "param": "p"}])
    link_owners({"columns": COLUMNS, "metrics": [metric], "filters": [chosen]}, NAMES)
    for q in (metric, chosen):
        assert q["class_iri"] == "x:Dose" and q["class_link"] == {
            "method": "other name", "name": "quantity given", "text": "Quantity given",
            "alternative": {"iri": "x:Weight", "label": "Body weight", "method": "model"}}


def test_a_stored_query_about_something_else_keeps_the_models_class():
    two = _query("metrics", "quantity_given")
    two["query"]["select"].append({"column": "other", "agg": "sum"})
    kept = [two, _query("metrics", "quantity_given", agg="count"),
            _query("metrics", {"column": "quantity_given", "fn": "year"}), _query("metrics", "elsewhere.quantity_given"),
            _query("metrics", "quantity_given", where=[{"column": "other", "op": "=", "value": "a"}])]
    mine = {**_query("metrics", "quantity_given"), "class_link": {"method": "person", "name": "Body weight"}}
    link_owners({"columns": COLUMNS, "metrics": [*kept, mine]}, NAMES)
    assert [q["class_iri"] for q in [*kept, mine]] == ["x:Weight"] * 6


def _listing(*select, **query):
    return {"id": "q", "label": "Written by the model", "class_iri": "x:Weight", "class_label": "Body weight",
            "class_link": {"method": "model", "name": "Weight"}, "query": {"select": list(select), **query}}


def test_a_query_that_lists_one_figure_takes_its_columns_name():
    """One figure by visit, with the columns that say what each row is about."""
    cols = [*COLUMNS, {"name": "visit", "source_name": "Visit"}, {"name": "weight_kg", "source_name": "Weight (kg)"}]
    measures = [{"label": n, "measure": {"id": n, "value_column": n}} for n in ("quantity_given", "weight_kg")]
    between = [{"column": "visit", "op": ">=", "param": "from"}, {"column": "visit", "op": "<=", "param": "to"}]
    one = _listing("visit", "other", "quantity_given", where=between)
    named = _listing({"column": "visit"}, {"column": "quantity_given", "as": "amount"})
    kept = [_listing("visit", "quantity_given", "weight_kg"),  # two figures
            _listing("visit", "other"),  # none
            _listing("visit", {"column": {"column": "quantity_given", "fn": "round"}, "as": "x"}),  # computed
            _listing("visit", "quantity_given", where=[{"column": "other", "op": "=", "value": "a"}])]  # some rows only
    link_owners({"columns": cols, "measures": measures, "metrics": [one, named, *kept]}, NAMES)
    assert [q["class_iri"] for q in (one, named)] == ["x:Dose"] * 2
    assert one["class_link"]["alternative"]["iri"] == "x:Weight"
    assert [q["class_iri"] for q in kept] == ["x:Weight"] * 4


def test_a_listed_column_that_holds_several_quantities_keeps_the_models_class():
    part = {"label": "Body weight", "measure": {"id": "n", "value_column": "quantity_given",
                                               "item": {"column": "other", "values": ["weight"]}}}
    listed = _listing("other", "quantity_given")
    link_owners({"columns": COLUMNS, "measures": [part], "metrics": [listed]}, NAMES)
    assert listed["class_iri"] == "x:Weight"


def test_an_ontologys_own_wordings_come_from_its_annotations():
    """A made-up domain: the words are the ontology's, and apply only where it is used."""
    rules = json.dumps({"leave_out": ["(fasting)"], "one_wording": [{"write": "in blood", "for": ["in serum", "in plasma"]}]})

    def index(*annotation: str) -> ClassIndex:
        return ClassIndex({"x:Glucose": {"labels": ["Glucose in blood"]},
                           "x:Lab": {"labels": ["Lab"], "annotations": {NAME_RULES: list(annotation)}}})
    assert index(rules).resolve_label("Total glucose (fasting) in serum") == "x:Glucose"
    assert index().resolve_label("Glucose (fasting) in serum") is None
    assert index().resolve_label("Total glucose in blood") == "x:Glucose"  # a qualifier in any domain
    # Rules that cannot be read are left out.
    assert index("not json", "[]", '{"one_wording": [{"write": "x"}]}').resolve_label("Glucose in blood") == "x:Glucose"
