"""Getting OCRe, which this repo may not include: the user confirms, then uses
their own key or file. No network: the download is replaced."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
KEY = "SECRET-KEY"


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "source_ontologies"))
    monkeypatch.delenv("BIOPORTAL_API_KEY", raising=False)
    import fetch_ontology

    monkeypatch.setattr(fetch_ontology.sys, "stdin", None)
    return fetch_ontology


@pytest.fixture
def downloads(mod, monkeypatch) -> list:
    seen = []

    def fake(url, folder, filename=None, headers=None, **_k):
        seen.append((url, headers))
        out = Path(folder) / filename
        out.write_text("<rdf/>", encoding="utf-8")
        return out

    monkeypatch.setattr(mod, "download_ontology", fake)
    return seen


def test_ocre_is_not_in_the_repo() -> None:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if out.returncode:
        pytest.skip("not a git checkout")
    assert not [f for f in out.stdout.splitlines() if "ocre" in f.lower()]


def test_nothing_is_fetched_before_the_user_confirms(mod, downloads, tmp_path, capsys) -> None:
    with pytest.raises(SystemExit, match="--accept-license"):
        mod.fetch("pharma", tmp_path, KEY)
    assert not downloads and "OCRe has no stated license. Check that you may use it." in capsys.readouterr().out


def test_confirmed_download_is_recorded_and_used_again(mod, downloads, tmp_path, capsys) -> None:
    out = mod.fetch("pharma", tmp_path, KEY, accept_license=True)
    (url, headers), = downloads
    assert KEY not in url and headers == {"Authorization": f"apikey token={KEY}"}
    record = json.loads((out.parent / "source.json").read_text(encoding="utf-8"))
    assert record["confirmed_by_user"] and record["sha256"] == mod._sha256(out)
    assert record["source"].startswith("https://data.bioontology.org/") and record["fetched_at"]
    assert mod.fetch("pharma", tmp_path) == out and len(downloads) == 1  # no key, no question
    assert KEY not in json.dumps(record) + capsys.readouterr().out
    out.write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit):
        mod.fetch("pharma", tmp_path)


def test_own_file_instead_of_a_key(mod, tmp_path) -> None:
    mine = tmp_path / "my copy.zip"
    mine.write_bytes(b"zip")
    out = mod.fetch("ocre", tmp_path / "d", accept_license=True, own_file=mine)
    assert out.read_bytes() == b"zip" and mod.fetch("pharma", tmp_path / "d") == out
    with pytest.raises(SystemExit, match="not an ontology file"):
        mod.fetch("pharma", tmp_path / "d", accept_license=True, own_file=tmp_path / "missing.zip")


def test_without_key_or_file_it_explains_both_ways(mod, downloads, tmp_path) -> None:
    with pytest.raises(SystemExit) as stop:
        mod.fetch("pharma", tmp_path, accept_license=True)
    assert "BIOPORTAL_API_KEY" in str(stop.value) and "--file" in str(stop.value) and not downloads


def test_an_interrupted_download_leaves_no_file(mod, monkeypatch, tmp_path) -> None:
    import download_ontology as dl

    class Reply:
        url, status_code, headers = "https://example.org/o.rdf?token=abc", 200, {}

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"half"
            raise dl.requests.ConnectionError("lost")

    monkeypatch.setattr(dl.requests, "get", lambda *a, **k: Reply())
    with pytest.raises(dl.requests.ConnectionError):
        dl.download_ontology("https://example.org/o.rdf", str(tmp_path), filename="o.rdf")
    assert not (tmp_path / "o.rdf").exists()


@pytest.mark.parametrize("text", [
    f"https://x.org/d?apikey={KEY}&f=rdf", f"401 for url: https://x.org/d?f=1&api_key={KEY}", f"?Token={KEY})"])
def test_keys_in_addresses_are_hidden(mod, text) -> None:
    assert KEY not in mod.hide_keys(text) and "***" in mod.hide_keys(text)
