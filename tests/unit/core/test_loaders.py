from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tests import malicious as m

from automl_forge.core import loaders
from automl_forge.core.loaders import (
    InvalidDataError,
    UnsupportedFileError,
    detect_format,
    read_table,
)

LIMITS = {"max_rows": 1000, "max_cols": 50}


def _csv(tmp_path: Path, text: str | bytes, name="d.csv") -> Path:
    p = tmp_path / name
    p.write_bytes(text.encode() if isinstance(text, str) else text)
    return p


def _read(p: Path, **kw):
    return read_table(p, detect_format(p, p.name), **{**LIMITS, **kw})


# ---- detect_format


@pytest.mark.parametrize("name", ["a.exe", "model.pkl", "a.joblib", "a", "a.csv.exe", "a.xls"])
def test_extension_allowlist(tmp_path, name):
    p = _csv(tmp_path, "a,b\n1,2\n", "x.csv")
    with pytest.raises(UnsupportedFileError):
        detect_format(p, name)


def test_renamed_exe_is_rejected(tmp_path):
    with pytest.raises(UnsupportedFileError, match="does not match"):
        detect_format(m.exe_as_csv(tmp_path / "x.csv"), "x.csv")


def test_extension_must_match_magic_bytes(tmp_path):
    xlsx = m.good_xlsx(tmp_path / "x.xlsx")
    for wrong in ("x.csv", "x.parquet"):
        with pytest.raises(UnsupportedFileError):
            detect_format(xlsx, wrong)
    with pytest.raises(UnsupportedFileError):
        detect_format(_csv(tmp_path, "a,b\n1,2\n"), "x.xlsx")
    with pytest.raises(UnsupportedFileError):
        detect_format(_csv(tmp_path, "a,b\n1,2\n"), "x.parquet")


def test_uppercase_extension_ok(tmp_path):
    assert detect_format(_csv(tmp_path, "a,b\n1,2\n"), "DATA.CSV") == "csv"


# ---- CSV


def test_csv_basic_types(tmp_path):
    df = _read(_csv(tmp_path, "a,b,c\n1,x,1.5\n2,y,\n"))
    assert list(df.columns) == ["a", "b", "c"]
    assert df["a"].dtype.kind == "i"
    assert df["c"].isna().sum() == 1


def test_csv_bom_is_stripped(tmp_path):
    df = _read(_csv(tmp_path, b"\xef\xbb\xbfid,name\n1,a\n"))
    assert list(df.columns) == ["id", "name"]


def test_csv_latin1_semicolon(tmp_path):  # AC B2
    df = _read(_csv(tmp_path, "nom;ville\nRené;Genève\nZoë;Orléans\n".encode("latin-1")))
    assert list(df.columns) == ["nom", "ville"]
    assert df["nom"].tolist() == ["René", "Zoë"]
    assert df["ville"].tolist() == ["Genève", "Orléans"]


@pytest.mark.parametrize("sep", [";", "\t", "|", ","])
def test_csv_delimiters(tmp_path, sep):
    df = _read(
        _csv(
            tmp_path,
            "\n".join(sep.join(r) for r in [["a", "b", "c"], ["1", "2", "3"], ["4", "5", "6"]]),
        )
    )
    assert df.shape == (2, 3)


def test_csv_quoted_delimiter_and_newline(tmp_path):
    df = _read(_csv(tmp_path, 'a,b\n"x,1","line1\nline2"\n"y,2",z\n'))
    assert df.shape == (2, 2)
    assert df["a"].tolist() == ["x,1", "y,2"]


def test_csv_single_column(tmp_path):
    assert _read(_csv(tmp_path, "a\n1\n2\n")).shape == (2, 1)


def test_csv_missing_tokens_are_left_for_the_cleaner(tmp_path):
    df = _read(_csv(tmp_path, "a,b\nNA,1\n?,\nnull,3\n"))
    assert df["a"].tolist() == ["NA", "?", "null"]  # not silently turned into NaN
    assert df["b"].isna().sum() == 1  # only the truly empty field is missing


def test_csv_mixed_column_becomes_text(tmp_path):
    rows = "\n".join(["a"] + ["1"] * 5 + ["x"] + ["2"] * 5)
    df = _read(_csv(tmp_path, rows))
    assert df["a"].map(type).eq(str).all()


def test_duplicate_and_blank_headers_made_unique(tmp_path):
    df = _read(_csv(tmp_path, "a,a,,b\n1,2,3,4\n"))
    assert len(set(df.columns)) == 4
    assert all(df.columns)


def test_row_limit(tmp_path):
    p = _csv(tmp_path, "a\n" + "1\n" * 11)
    assert _read(p, max_rows=11).shape[0] == 11
    with pytest.raises(InvalidDataError, match="Too many rows"):
        _read(p, max_rows=10)


def test_column_limit_checked_before_parsing_rows(tmp_path):
    with pytest.raises(InvalidDataError, match="Too many columns"):
        _read(m.wide_csv(tmp_path / "w.csv", 600), max_cols=500)


@pytest.mark.parametrize("text", ["", "a,b\n", "\n\n"])
def test_empty_and_header_only(tmp_path, text):
    with pytest.raises(InvalidDataError):
        _read(_csv(tmp_path, text))


def test_ragged_rows_are_a_422_not_a_crash(tmp_path):
    with pytest.raises(InvalidDataError):
        _read(_csv(tmp_path, "a,b\n1,2\n1,2,3,4\n"))


def test_formula_and_script_cells_are_kept_as_text(tmp_path):
    df = _read(_csv(tmp_path, 'a,<script>alert(1)</script>\n"=HYPERLINK(""http://x"")",1\n'))
    assert df.columns[1] == "<script>alert(1)</script>"
    assert df["a"][0].startswith("=")


# ---- XLSX


def test_xlsx_roundtrip(tmp_path):
    df = _read(m.good_xlsx(tmp_path / "a.xlsx"))
    assert df["a"].tolist() == [1, 2, 3]
    assert df["b"].tolist() == ["x", "y", "z"]


def test_xlsx_read_does_not_depend_on_the_file_name(tmp_path):
    src = m.good_xlsx(tmp_path / "a.xlsx")
    nameless = tmp_path / "3f9a1c"  # uploads are stored under a random, extension-less name
    nameless.write_bytes(src.read_bytes())
    assert read_table(nameless, "xlsx", **LIMITS).shape == (3, 2)


def test_xlsx_drops_blank_rows_and_trailing_columns(tmp_path):
    src = pd.DataFrame({"a": [1, None, 3], "b": [None, None, None], "c": [4, None, 6]})
    df = _read(m.good_xlsx(tmp_path / "a.xlsx", src))
    assert len(df) == 2  # the all-empty row is gone
    assert "a" in df.columns


def test_xlsx_limits(tmp_path):
    p = m.good_xlsx(tmp_path / "a.xlsx", pd.DataFrame({f"c{i}": [1, 2, 3] for i in range(5)}))
    with pytest.raises(InvalidDataError, match="Too many columns"):
        _read(p, max_cols=4)
    with pytest.raises(InvalidDataError, match="Too many rows"):
        _read(p, max_rows=2)


def test_xlsx_zip_bomb_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(loaders, "MAX_UNPACKED_BYTES", 4 << 20)
    with pytest.raises(InvalidDataError, match="expands"):
        _read(m.zip_bomb_xlsx(tmp_path / "bomb.xlsx", unpacked_mb=8))


def test_xlsx_billion_laughs_rejected(tmp_path):
    with pytest.raises(InvalidDataError):
        _read(m.billion_laughs_xlsx(tmp_path / "laughs.xlsx"))


@pytest.mark.parametrize("build", [m.macro_xlsx, m.external_link_xlsx])
def test_xlsx_macros_and_external_links_rejected(tmp_path, build):
    with pytest.raises(InvalidDataError, match="macros or external"):
        _read(build(tmp_path / "x.xlsx"))


def test_xlsx_that_is_just_a_zip_rejected(tmp_path):
    import zipfile

    p = tmp_path / "x.xlsx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("hello.txt", "hi")
    with pytest.raises(InvalidDataError, match="Not an Excel"):
        _read(p)


# ---- Parquet


def test_parquet_roundtrip_and_limits(tmp_path):
    p = tmp_path / "a.parquet"
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_parquet(p)
    assert _read(p).shape == (3, 2)
    with pytest.raises(InvalidDataError, match="Too many rows"):
        _read(p, max_rows=2)
    with pytest.raises(InvalidDataError, match="Too many columns"):
        _read(p, max_cols=1)


def test_parquet_nested_columns_rejected(tmp_path):
    p = tmp_path / "n.parquet"
    pq.write_table(pa.table({"a": [[1, 2], [3]]}), p)
    with pytest.raises(InvalidDataError, match="Nested"):
        _read(p)


def test_brotli_parquet_is_refused_other_codecs_are_read(tmp_path):
    table = pa.table({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    p = tmp_path / "c.parquet"
    for codec in ("snappy", "gzip", "zstd", "none"):
        pq.write_table(table, p, compression=codec)
        assert len(_read(p)) == 3
    # one Brotli column is enough
    pq.write_table(table, p, compression={"a": "snappy", "b": "brotli"})
    with pytest.raises(InvalidDataError, match="Brotli"):
        _read(p)


def test_corrupt_parquet_is_a_422(tmp_path):
    p = _csv(tmp_path, b"PAR1 definitely not parquet PAR1", "bad.parquet")
    with pytest.raises(InvalidDataError):
        _read(p)
