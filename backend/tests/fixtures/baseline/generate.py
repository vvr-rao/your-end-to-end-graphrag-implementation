"""Writes the baseline test data in this folder. Everything here is invented for
YEGI's tests: no real company, drug, trial or person, and nothing copied from a
published ontology.

    uv run python backend/tests/fixtures/baseline/generate.py

The output is committed; rerun only to change it. Plain files are byte-stable;
the password-protected PDF differs on every run (random encryption salt).
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TR = "https://example.org/yegi-test/trials"


def _write(rel: str, data: str | bytes) -> None:
    p = HERE / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


# --- ontology: three files that import each other, coded class names with
# separate labels, and names shared with the core ontologies (Person, Event...).
_HEAD = """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#"
         xmlns:xsd="http://www.w3.org/2001/XMLSchema#"
         xml:base="{base}">
  <owl:Ontology rdf:about="{base}">{imports}</owl:Ontology>
"""


def _cls(file: str, name: str, label: str, parent: str | None = None, comment: str = "") -> str:
    out = [f'  <owl:Class rdf:about="{TR}/{file}#{name}">', f"    <rdfs:label>{label}</rdfs:label>"]
    if comment:
        out.append(f"    <rdfs:comment>{comment}</rdfs:comment>")
    if parent:
        out.append(f'    <rdfs:subClassOf rdf:resource="{TR}/{parent}"/>')
    return "\n".join([*out, "  </owl:Class>"])


def _owl(file: str, imports: list[str], body: list[str]) -> str:
    imp = "".join(f'\n    <owl:imports rdf:resource="{TR}/{i}"/>' for i in imports)
    return _HEAD.format(base=f"{TR}/{file}", imports=imp + ("\n  " if imp else "")) + "\n".join(body) + "\n</rdf:RDF>\n"


def ontology() -> dict[str, str]:
    g, d, t = "general.owl", "design.owl", "trials.owl"
    general = [
        _cls(g, "TrialThing", "Trial thing", None, "Root of the test ontology."),
        _cls(g, "TRL0001", "Agent", f"{g}#TrialThing", "Something that can act."),
        _cls(g, "TRL0002", "Person", f"{g}#TRL0001", "A human being."),
        _cls(g, "TRL0003", "Organization", f"{g}#TRL0001", "A group of people working together."),
        _cls(g, "TRL0004", "Sponsor", f"{g}#TRL0003", "An organization that pays for a trial."),
        _cls(g, "TRL0005", "Event", f"{g}#TrialThing", "Something that happens."),
        _cls(g, "TRL0006", "Site", f"{g}#TrialThing", "A place where a trial is run."),
        # "Alone" classes: nothing in the test documents matches them.
        _cls(g, "TRL0007", "Archive room", f"{g}#TRL0006"),
        _cls(g, "TRL0008", "Courier", f"{g}#TRL0003"),
    ]
    design = [
        _cls(d, "TRL0101", "Study design", f"{g}#TrialThing", "How a trial is set up."),
        _cls(d, "TRL0102", "Randomized design", f"{d}#TRL0101", "People are assigned to groups by chance."),
        _cls(d, "TRL0103", "Crossover design", f"{d}#TRL0101"),
        _cls(d, "TRL0104", "Arm", f"{g}#TrialThing", "A group of participants who get the same treatment."),
        _cls(d, "TRL0105", "Placebo arm", f"{d}#TRL0104"),
        _cls(d, "TRL0106", "Outcome measure", f"{g}#TrialThing", "Something a trial measures."),
    ]
    trials = [
        _cls(t, "TRL0201", "Trial", f"{g}#TRL0005", "A planned test of a treatment in people."),
        _cls(t, "TRL0202", "Dose-finding trial", f"{t}#TRL0201"),
        _cls(t, "TRL0203", "Treatment", f"{g}#TrialThing", "Something given to improve health."),
        _cls(t, "TRL0204", "Medicine", f"{t}#TRL0203", "A treatment that is a substance."),
        _cls(t, "TRL0205", "Device", f"{t}#TRL0203"),
        _cls(t, "TRL0206", "Side effect", f"{g}#TRL0005", "An unwanted effect of a treatment."),
        _cls(t, "TRL0207", "Participant", f"{g}#TRL0002", "A person who takes part in a trial."),
        f"""  <owl:Class rdf:about="{TR}/{t}#TRL0208">
    <rdfs:label>Blinded trial</rdfs:label>
    <owl:equivalentClass><owl:Class><owl:intersectionOf rdf:parseType="Collection">
      <rdf:Description rdf:about="{TR}/{t}#TRL0201"/>
      <owl:Restriction>
        <owl:onProperty rdf:resource="{TR}/{t}#usesDesign"/>
        <owl:someValuesFrom rdf:resource="{TR}/{d}#TRL0102"/>
      </owl:Restriction>
    </owl:intersectionOf></owl:Class></owl:equivalentClass>
  </owl:Class>""",
        f"""  <owl:ObjectProperty rdf:about="{TR}/{t}#sponsors">
    <rdfs:label>sponsors</rdfs:label>
    <rdfs:comment>The organization pays for the trial.</rdfs:comment>
    <rdfs:domain rdf:resource="{TR}/{g}#TRL0003"/>
    <rdfs:range rdf:resource="{TR}/{t}#TRL0201"/>
    <owl:inverseOf rdf:resource="{TR}/{t}#sponsoredBy"/>
  </owl:ObjectProperty>
  <owl:ObjectProperty rdf:about="{TR}/{t}#sponsoredBy"><rdfs:label>sponsored by</rdfs:label></owl:ObjectProperty>
  <owl:ObjectProperty rdf:about="{TR}/{t}#tests">
    <rdfs:label>tests</rdfs:label>
    <rdfs:comment>The trial tests the treatment.</rdfs:comment>
    <rdfs:domain rdf:resource="{TR}/{t}#TRL0201"/>
    <rdfs:range rdf:resource="{TR}/{t}#TRL0203"/>
  </owl:ObjectProperty>
  <owl:ObjectProperty rdf:about="{TR}/{t}#usesDesign"><rdfs:label>uses design</rdfs:label></owl:ObjectProperty>
  <owl:DatatypeProperty rdf:about="{TR}/{t}#participantCount">
    <rdfs:label>participant count</rdfs:label>
    <rdfs:domain rdf:resource="{TR}/{t}#TRL0201"/>
    <rdfs:range rdf:resource="http://www.w3.org/2001/XMLSchema#integer"/>
  </owl:DatatypeProperty>
  <owl:NamedIndividual rdf:about="{TR}/{t}#ExampleTrial">
    <rdf:type rdf:resource="{TR}/{t}#TRL0201"/>
    <rdfs:label>Example trial</rdfs:label>
  </owl:NamedIndividual>""",
    ]
    return {g: _owl(g, [], general), d: _owl(d, [g], design), t: _owl(t, [g, d], trials)}


def _zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), text)
    return buf.getvalue()


# --- documents -------------------------------------------------------------
DOCS = {
    "trial_report.txt": (
        "Results of the Lumen-1 trial\n\n"
        "Norvane Therapeutics sponsors the Lumen-1 trial. The Lumen-1 trial tests Zelorin in adults with "
        "chronic sleep loss. The trial ran in Toronto from January 2023 to April 2023 and enrolled 240 participants.\n\n"
        "Participants were assigned by chance to Zelorin or placebo. Average sleep rose by 47 minutes a night "
        "in the Zelorin group."
    ),
    "company_profile.txt": (
        "Company profile: Norvane Therapeutics\n\n"
        "Norvane Therapeutics is a medicine maker based in Toronto, Canada. Maren Oduya founded Norvane "
        "Therapeutics in 2016.\n\nNorvane Therapeutics makes Zelorin."
    ),
    "safety_note.txt": (
        "Safety note on Zelorin\n\n"
        "Zelorin can cause headache. In the Lumen-1 trial, 18 of 120 people who took Zelorin reported headache, "
        "compared with 6 of 120 who took placebo. This note was issued in June 2023."
    ),
}


def _pdf(lines: list[str], table: list[list[str]] | None = None) -> bytes:
    """A one-page PDF written by hand: text lines, then an optional ruled table."""
    ops, y = ["BT /F1 11 Tf 14 TL 60 740 Td"], 740
    for ln in lines:
        ops.append(f"({ln.replace('(', '[').replace(')', ']')}) Tj T*")
        y -= 14
    ops.append("ET")
    if table:
        top, w, h = y - 20, 150, 22
        rows, cols = len(table), len(table[0])
        for r in range(rows + 1):
            ops.append(f"60 {top - r * h} m {60 + cols * w} {top - r * h} l S")
        for c in range(cols + 1):
            ops.append(f"{60 + c * w} {top} m {60 + c * w} {top - rows * h} l S")
        for r, row in enumerate(table):
            for c, cell in enumerate(row):
                ops.append(f"BT /F1 10 Tf {66 + c * w} {top - r * h - 15} Td ({cell}) Tj ET")
    stream = "\n".join(ops).encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, o)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)


def _docx() -> bytes:
    from docx import Document

    buf = io.BytesIO()
    d = Document()
    d.add_paragraph("A Word file. Only PDF and TXT are supported.")
    d.save(buf)
    return buf.getvalue()


def _encrypted(pdf: bytes) -> bytes:
    from pypdf import PdfReader, PdfWriter

    w = PdfWriter(clone_from=PdfReader(io.BytesIO(pdf)))
    w.encrypt("open-sesame", algorithm="RC4-128")
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def main() -> None:
    _write("trials_ontology.zip", _zip(ontology()))
    for name, text in DOCS.items():
        _write(f"texts/{name}", text + "\n")
    text_pdf = _pdf([
        "Follow-up to the Lumen-1 trial",
        "Norvane Therapeutics plans a second trial, Lumen-2, in 2024.",
        "Lumen-2 will test Zelorin in people over 65 years old.",
    ])
    _write("pdfs/follow_up.pdf", text_pdf)
    _write("pdfs/enrollment_table.pdf", _pdf(
        ["Enrollment in the Lumen-1 trial by city", "The table lists people enrolled in 2023."],
        [["City", "Participants", "Completed"], ["Toronto", "140", "131"], ["Montreal", "100", "92"]]))
    _write("bad/locked.pdf", _encrypted(text_pdf))
    _write("bad/broken.pdf", text_pdf[:180])
    _write("bad/letter.docx", _docx())
    _write("tables/sites.csv", "site_id,city,country,opened\nS01,Toronto,Canada,2023-01-09\nS02,Montreal,Canada,2023-01-16\n")
    _write("tables/enrollment.csv",
           "site_id,month,participants\nS01,2023-01,60\nS01,2023-02,80\nS02,2023-01,45\nS02,2023-02,55\n")
    _write("bad_tables/malformed.csv", 'site_id,city\nS01,"Toronto\nS02,Montreal,extra,cells\n')


if __name__ == "__main__":
    main()
