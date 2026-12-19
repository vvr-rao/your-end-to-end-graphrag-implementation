"""Broken CSV files are reported, correct ones with quoted line breaks are not."""
from __future__ import annotations

import pytest

from backend.app.services.structured.discovery import discover_tables
from backend.app.services.structured.profiling import ProfileError, iter_records


def _rows(tmp_path, text: str, newline: str = "\n") -> list[dict]:
    (tmp_path / "t.csv").write_bytes(text.replace("\n", newline).encode("utf-8"))
    (src,) = discover_tables(tmp_path).tables
    return list(iter_records(src))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("end", ["", "\n"])
def test_unclosed_quote_names_the_line_where_it_starts(tmp_path, newline, end) -> None:
    with pytest.raises(ProfileError, match="line 3 is never closed"):
        _rows(tmp_path, 'a,b\n1,x\n2,"open\n3,y\n4,z' + end, newline)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("end", ["", "\n"])
def test_line_breaks_inside_quotes_are_fine(tmp_path, capsys, newline, end) -> None:
    rows = _rows(tmp_path, 'a,b\n1,"two\nlines"\n2,"last\none"' + end, newline)
    assert [r["a"] for r in rows] == ["1", "2"] and "WARNING" not in capsys.readouterr().out


def test_cells_beyond_the_header_are_reported(tmp_path, capsys) -> None:
    assert len(_rows(tmp_path, "a,b\n1,x\n2,y,lost\n3,z,\n4,w,lost,too\n")) == 4
    out = capsys.readouterr().out
    assert "2 row(s) have more cells" in out and "line 3" in out
