"""Parsed YAML is cached per file version: re-read when the file changes,
and every caller gets its own copy."""
from __future__ import annotations

import os

from backend.app.core import config


def test_cached_until_the_file_changes(tmp_path, monkeypatch):
    p = tmp_path / "c.yaml"
    p.write_text("qa:\n  hops: 3\n")
    calls = []
    real = config.yaml.safe_load
    monkeypatch.setattr(config.yaml, "safe_load", lambda f: calls.append(1) or real(f))
    assert config._load_yaml(p) == {"qa": {"hops": 3}}
    assert config._load_yaml(p) == {"qa": {"hops": 3}}
    assert len(calls) == 1
    p.write_text("qa:\n  hops: 4\n")
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert config._load_yaml(p) == {"qa": {"hops": 4}} and len(calls) == 2
    assert sum(1 for k in config._YAML_CACHE if k[0] == str(p.resolve())) == 1


def test_each_caller_gets_its_own_copy(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("qa:\n  hops: 3\n")
    a = config._load_yaml(p)
    a["qa"]["hops"] = 99
    assert config._load_yaml(p)["qa"]["hops"] == 3


def test_missing_file_falls_back_to_the_example(tmp_path):
    (tmp_path / "m.example.yaml").write_text("x: 1\n")
    assert config._load_yaml(tmp_path / "m.yaml") == {"x": 1}


def test_non_ascii_comments_read_as_utf8_whatever_the_locale(tmp_path, monkeypatch):
    """Config comments carry dashes/arrows; the file is opened as UTF-8 explicitly,
    never in the machine's locale encoding (cp1252 on many Windows machines)."""
    from pathlib import Path
    p = tmp_path / "u.yaml"
    p.write_bytes("# Ozempic \u2014 semaglutide \u2192 GLP-1\nname: caf\u00e9\n".encode())
    seen = []
    real_open = Path.open

    def spy(self, *a, **k):
        seen.append(k.get("encoding") or (a[2] if len(a) > 2 else None))
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, "open", spy)
    assert config._load_yaml(p) == {"name": "caf\u00e9"}
    assert seen and all(e and e.lower().replace("-", "") == "utf8" for e in seen)
