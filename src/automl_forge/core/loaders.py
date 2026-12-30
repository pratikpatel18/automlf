"""Safe readers for uploaded tables (CSV, XLSX, Parquet).

The input is untrusted: every failure becomes UnsupportedFileError (wrong type) or
InvalidDataError (right type, unusable content). Row/column limits are enforced while reading.
"""

import csv
import io
import zipfile
from itertools import islice
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

EXTENSIONS = {".csv": "csv", ".xlsx": "xlsx", ".parquet": "parquet"}
MAX_UNPACKED_BYTES = 1 << 30  # zip-bomb guard for xlsx
_SNIFF_BYTES = 1 << 20


class UnsupportedFileError(ValueError):
    """The file type is not allowed or the content does not match the extension."""


class InvalidDataError(ValueError):
    """The file could not be parsed into a usable table."""


def detect_format(path: Path, filename: str) -> str:
    """Extension allowlist + magic bytes. Never trusts the extension alone."""
    fmt = EXTENSIONS.get(Path(filename).suffix.lower())
    if fmt is None:
        raise UnsupportedFileError("Unsupported file type; upload .csv, .xlsx or .parquet")
    with path.open("rb") as f:
        head = f.read(8192)
    matches = {
        "xlsx": head.startswith(b"PK\x03\x04"),
        "parquet": head.startswith(b"PAR1"),
        # shortcut: UTF-16 CSVs contain NUL bytes and are rejected; re-save as UTF-8
        "csv": b"\x00" not in head and not head.startswith(b"PK\x03\x04"),
    }[fmt]
    if not matches:
        raise UnsupportedFileError("File content does not match its extension")
    return fmt


def read_table(path: Path, fmt: str, *, max_rows: int, max_cols: int) -> pd.DataFrame:
    readers = {"csv": _read_csv, "xlsx": _read_xlsx, "parquet": _read_parquet}
    try:
        df = readers[fmt](path, max_rows, max_cols)
    except (InvalidDataError, UnsupportedFileError):
        raise
    except Exception as exc:  # untrusted input: any parser failure is a 422, not a 500
        raise InvalidDataError(f"Could not read the file as {fmt}: {exc}"[:300]) from exc
    return _finalize(df, max_rows, max_cols)


def _finalize(df: pd.DataFrame, max_rows: int, max_cols: int) -> pd.DataFrame:
    if df.shape[1] == 0 or len(df) == 0:
        raise InvalidDataError("The file has no data rows or no columns")
    if df.shape[1] > max_cols:
        raise InvalidDataError(f"Too many columns (limit {max_cols})")
    if len(df) > max_rows:
        raise InvalidDataError(f"Too many rows (limit {max_rows})")
    df.columns = _unique_names(df.columns)
    for c in df.columns:
        # Mixed str/number object columns cannot be written to Parquet; keep them as text.
        if df[c].dtype == object and pd.api.types.infer_dtype(df[c], skipna=True) in (
            "mixed",
            "mixed-integer",
        ):
            df[c] = df[c].map(lambda v: v if pd.isna(v) else str(v))
    return df.reset_index(drop=True)


def _unique_names(cols: Any) -> list[str]:
    used: set[str] = set()
    out = []
    for i, c in enumerate(cols):
        base = str(c).strip() or f"column_{i + 1}"
        name, k = base, 1
        while name in used:
            k += 1
            name = f"{base}_{k}"
        used.add(name)
        out.append(name)
    return out


# ---------------------------------------------------------------- CSV


def _detect_encoding(sample: bytes) -> str:
    """UTF-8 (BOM allowed), else cp1252.

    shortcut: charset detection (charset-normalizer) guessed wrong code pages on short Western
    samples, so legacy files are assumed cp1252; CJK or other legacy encodings need re-saving
    as UTF-8. Upgrade when a real user needs them.
    """
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.start < len(sample) - 3:  # not just a multi-byte char cut by the sample size
            return "cp1252"
    return "utf-8-sig"


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate that splits the first rows into the same number (> 1) of fields."""
    best, best_n = ",", 1
    for d in ",;\t|":
        rows = list(islice(csv.reader(io.StringIO(text), delimiter=d), 20))
        counts = {len(r) for r in (rows[:-1] or rows)}  # the last row may be cut off
        if len(counts) == 1 and (n := counts.pop()) > best_n:
            best, best_n = d, n
    return best


def _read_csv(path: Path, max_rows: int, max_cols: int) -> pd.DataFrame:
    with path.open("rb") as f:
        sample = f.read(_SNIFF_BYTES)
    enc = _detect_encoding(sample)
    sep = _sniff_delimiter(sample.decode(enc, errors="replace")[:65536])
    # Only truly empty fields become NaN; tokens like "NA" or "?" stay text so the Cleaner
    # (Menu Card `missing_tokens`) is the one place that decides and audits them.
    opts: dict[str, Any] = {
        "sep": sep,
        "encoding": enc,
        "encoding_errors": "replace",
        "keep_default_na": False,
        "na_values": [""],
    }
    n_cols = len(pd.read_csv(path, nrows=0, **opts).columns)  # check width before parsing rows
    if n_cols > max_cols:
        raise InvalidDataError(f"Too many columns (limit {max_cols})")
    # shortcut: no parse timeout; memory is bounded by max_rows/max_cols, time by MAX_UPLOAD_MB.
    return pd.read_csv(path, nrows=max_rows + 1, low_memory=False, **opts)


# ---------------------------------------------------------------- XLSX


def _check_xlsx_zip(path: Path) -> None:
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise InvalidDataError("Not a valid .xlsx file") from exc
    with zf:
        infos = zf.infolist()
        names = {i.filename for i in infos}
        if "xl/workbook.xml" not in names:
            raise InvalidDataError("Not an Excel workbook")
        if any(n.startswith(("xl/vbaProject", "xl/externalLinks/")) for n in names):
            raise InvalidDataError("Workbooks with macros or external links are not accepted")
        if sum(i.file_size for i in infos) > MAX_UNPACKED_BYTES:
            raise InvalidDataError("The workbook expands to too much data")


def _read_xlsx(path: Path, max_rows: int, max_cols: int) -> pd.DataFrame:
    from openpyxl import load_workbook  # parses XML through defusedxml when installed

    _check_xlsx_zip(path)
    with path.open("rb") as f:  # a file object: openpyxl would otherwise judge the file by its name
        wb = load_workbook(f, read_only=True, data_only=True)  # data_only: formulas never run
        try:
            rows = wb.worksheets[0].iter_rows(values_only=True)  # first sheet only
            header = list(next(rows, ()))
            while header and header[-1] is None:
                header.pop()
            if len(header) > max_cols:
                raise InvalidDataError(f"Too many columns (limit {max_cols})")
            n = len(header)
            data = [list(r[:n]) + [None] * (n - len(r)) for r in islice(rows, max_rows + 1)]
        finally:
            wb.close()
    df = pd.DataFrame(data, columns=pd.Index(header, dtype=object))
    return df.dropna(how="all")


# ---------------------------------------------------------------- Parquet


def _read_parquet(path: Path, max_rows: int, max_cols: int) -> pd.DataFrame:
    pf = pq.ParquetFile(path)
    if pf.metadata.num_rows > max_rows:
        raise InvalidDataError(f"Too many rows (limit {max_rows})")
    if len(pf.schema_arrow) > max_cols:
        raise InvalidDataError(f"Too many columns (limit {max_cols})")
    if any(pa.types.is_nested(f.type) for f in pf.schema_arrow):
        raise InvalidDataError("Nested (list/struct/map) columns are not supported")
    # CVE-2026-111497: pyarrow < 26.0.1 can corrupt memory while unpacking a crafted Brotli stream.
    # The codec is in the footer, so this refuses the file before anything is unpacked.
    groups = (pf.metadata.row_group(i) for i in range(pf.metadata.num_row_groups))
    if any(g.column(c).compression == "BROTLI" for g in groups for c in range(g.num_columns)):
        raise InvalidDataError(
            "Brotli-compressed Parquet is not supported; save it with snappy, gzip or zstd"
        )
    return pf.read().to_pandas()
