"""No code or prompt is written for one domain or corpus: what is known about a
domain is data (prebuilt_ontologies/<id>/).

Finance is the domain that has a prebuilt ontology, so its words are looked for in
everything a program or a model reads: names and texts of the code (comments and
docstrings are for people), the web app, the scripts and the skills. The names of
the companies whose documents were used are looked for in all of it, comments too.

A place where a finance word is right (one of several domains in a prompt's examples,
the switch of the financial-tables feature, a field name of a data file) is listed in
fixtures/domain_words.yaml with its reason and how often each word is there. A new
word, or one more of an allowed word, fails: move it to the domain's data, or list it
there and say why.
"""
from __future__ import annotations

import ast
import re
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
ALLOWED = Path(__file__).parents[1] / "fixtures" / "domain_words.yaml"
ROOTS = ("backend", "frontend", "scripts", ".claude/skills")
SUFFIXES = {".py", ".ts", ".tsx", ".js", ".mjs", ".css", ".html", ".md", ".sh", ".sql", ".yaml", ".yml", ".json", ".toml", ""}
NOT_CODE = re.compile(r"(^|/)(tests|e2e|e2e-live|fixtures)/|package-lock\.json$")

WORDS = re.compile(
    r"financ\w*|gaap|ifrs|edgar|fibo\b|(?:share|stock)_?holder|equity[ _]holder|net of tax|dividend|(?<![a-z])filings?(?![a-z])"
    r"|(?<!\w)(?:10-[kq]|20-f|40-f|8-k)(?!\w)|balance[ _-]?sheet|income[ _-]?statement|cash[ _-]?flow|revenue|ebitda"
    r"|net[ _-]?(?:income|sales|profit|earnings|margin)|(?<![a-z])eps(?![a-z])|fiscal|accounting|insurer|insurance|liabilit(?:y|ies)"
    r"|(?<![a-z])equity(?![a-z])|earnings|(?<![a-z])profits?(?![a-z])|(?<![a-z])loans?(?![a-z])|debt|bank(?:s|ing)?(?![a-z])", re.I)
SEC = re.compile(r"(?<![\w-])SEC(?![\w-])")


def _companies() -> re.Pattern[str]:
    """The companies of every prebuilt corpus, and those of the documents the app was developed on."""
    names = {"Samsung", "BYD", "CATL", "Panasonic", "LG Energy", "LGES", "LG Electronics", "Geely", "Enel", "AIA", "P&G",
             "Windfield", "Walmart", "PacifiCorp", "Rio Tinto", "Huntington"}
    for path in (REPO_ROOT / "prebuilt_ontologies").glob("*/corpus.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        names |= {f["company"] for f in [*(data.get("files") or []), *(data.get("folders") or [])]}
    return re.compile(r"(?<![A-Za-z])(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?![a-z])")


def _files() -> list[str]:
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", *ROOTS], cwd=REPO_ROOT,
                            capture_output=True, text=True, check=True).stdout.splitlines()
    return [f for f in listed if not NOT_CODE.search(f) and Path(f).suffix in SUFFIXES and (REPO_ROOT / f).is_file()]


def _python(source: str) -> list[tuple[str, str]]:
    """(the top-level function or class it is in, text) of every name and string that is not a docstring."""
    out = []
    for top in ast.parse(source).body:
        place = getattr(top, "name", None) or "module"
        docs = {id(n.body[0].value) for n in ast.walk(top) if isinstance(n, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
                and n.body and isinstance(n.body[0], ast.Expr)}
        if isinstance(top, ast.Expr):  # the module's docstring
            continue
        for n in ast.walk(top):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                out.append((place, n.value))
            for field in ("name", "id", "attr", "arg"):
                if isinstance(value := getattr(n, field, None), str):
                    out.append((place, value))
    return out


def _texts(path: str) -> list[tuple[str, str]]:
    source = (REPO_ROOT / path).read_text(encoding="utf-8", errors="replace")
    if path.endswith(".py"):
        return _python(source)
    if path.endswith((".ts", ".tsx", ".js", ".mjs", ".css")):
        source = re.sub(r"/\*.*?\*/|(?<![:\"'])//[^\n]*", " ", source, flags=re.S)
    return [("file", source)]


def found() -> dict[str, dict[str, dict[str, int]]]:
    """{file: {place: {word: how often}}}"""
    out: dict[str, dict[str, dict[str, int]]] = {}
    for path in _files():
        for place, text in _texts(path):
            for word in [*WORDS.findall(text), *SEC.findall(text)]:
                words = out.setdefault(path, {}).setdefault(place, Counter())
                words[re.sub(r"\s+", " ", word.lower())] += 1
    return out


def test_no_finance_word_in_code_or_prompts_but_where_listed():
    allowed = {f: x["places"] for f, x in yaml.safe_load(ALLOWED.read_text(encoding="utf-8")).items()}
    now = {f: {p: dict(w) for p, w in places.items()} for f, places in found().items()}
    wrong = []
    for f in sorted({*now, *allowed}):
        for place in sorted({*now.get(f, {}), *allowed.get(f, {})}):
            has, may = now.get(f, {}).get(place, {}), allowed.get(f, {}).get(place, {})
            wrong += [f"{f}, {place}: {w!r} is there {has.get(w, 0)} times, listed {may.get(w, 0)}"
                      for w in sorted({*has, *may}) if has.get(w, 0) != may.get(w, 0)]
    assert not wrong, "move it to the domain's data, or list it in fixtures/domain_words.yaml and say why:\n" + "\n".join(wrong)


def test_every_listed_place_says_why():
    assert all(len(x.get("why", "")) > 10 for x in yaml.safe_load(ALLOWED.read_text(encoding="utf-8")).values())


def test_no_company_of_the_documents_in_code_or_prompts():
    names = _companies()
    wrong = [f"{f}:{i}: {line.strip()[:120]}" for f in _files()
             for i, line in enumerate((REPO_ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1)
             if names.search(line)]
    assert not wrong, "use an invented name:\n" + "\n".join(wrong)


@pytest.mark.parametrize(("source", "words"), [
    ('"""About revenue."""\ndef f():\n    """And a balance sheet."""\n    # an IFRS filer\n    return 1\n', []),
    ('def f():\n    return "the balance sheet"\n', ["balance sheet"]), ("NET_INCOME = 1\n", ["NET_INCOME"]),
    ('def is_ifrs(x):\n    return x.cashFlow\n', ["ifrs", "cashFlow"]), ('def f(shareholder=None): ...\n', ["shareholder"]),
    ('x = f"{y} from the filings"\n', ["filings"]), ('x = "profile, bonded, seconds"\n', [])])
def test_the_search_reads_names_and_texts_not_comments(source, words):
    assert sorted(w for _place, t in _python(source) for w in WORDS.findall(t)) == sorted(words)


def test_the_search_reads_every_part_of_the_app():
    files = _files()
    for part in ("backend/app/services/prompts.py", "frontend/src/pages/ingest/NewRunPage.tsx", ".claude/skills/run-ingestion/SKILL.md"):
        assert part in files
    assert any(f.startswith("scripts/") for f in files) and not any("/tests/" in f for f in files)
