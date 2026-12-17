"""Builders for the malicious fixtures of docs/SECURITYCHECK.md §4 (generated, not committed)."""

import io
import zipfile
from pathlib import Path

import pandas as pd

BILLION_LAUGHS = (
    '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
    + "".join(
        f'<!ENTITY lol{i} "{f"&lol{i - 1};" * 10}">' if i else '<!ENTITY lol0 "&lol;">'
        for i in range(0, 6)
    )
    + ']><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>&lol5;</t></is></c></row>'
    "</sheetData></worksheet>"
)


def good_xlsx(path: Path, df: pd.DataFrame | None = None) -> Path:
    (df if df is not None else pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})).to_excel(
        path, index=False
    )
    return path


def xlsx_with(path: Path, replace: dict[str, str | bytes] | None = None, add: dict | None = None):
    """Rewrite a valid xlsx, replacing or adding zip entries."""
    src = good_xlsx(path.with_name("_src.xlsx"))
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = (replace or {}).get(item.filename, zin.read(item.filename))
            zout.writestr(item.filename, data)
        for name, data in (add or {}).items():
            zout.writestr(name, data)
    return path


def billion_laughs_xlsx(path: Path) -> Path:
    return xlsx_with(path, replace={"xl/worksheets/sheet1.xml": BILLION_LAUGHS})


def macro_xlsx(path: Path) -> Path:
    return xlsx_with(path, add={"xl/vbaProject.bin": b"fake macro"})


def external_link_xlsx(path: Path) -> Path:
    return xlsx_with(path, add={"xl/externalLinks/externalLink1.xml": "<x/>"})


def zip_bomb_xlsx(path: Path, unpacked_mb: int = 8) -> Path:
    return xlsx_with(path, add={"xl/media/bomb.bin": b"\0" * (unpacked_mb << 20)})


def exe_as_csv(path: Path) -> Path:
    path.write_bytes(b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00" + b"\x00" * 200)
    return path


def wide_csv(path: Path, n_cols: int = 600) -> Path:
    path.write_text(",".join(f"c{i}" for i in range(n_cols)) + "\n" + ",".join("1" * n_cols) + "\n")
    return path


def buffer(df: pd.DataFrame) -> io.BytesIO:
    b = io.BytesIO()
    df.to_csv(b, index=False)
    return b
