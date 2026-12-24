"""Excel and CSV sheets for human marking, and the reader for filled sheets.

Two sheets are written by this package, and both get a ``.csv`` twin with the
same header and rows:

- the gold marking sheet (``gold.py``): the first four columns are filled in
  and locked, so the sheet is protected and only the other cells can be
  edited. Inserting and deleting rows stays allowed, because a sentence with
  two relations needs a second row.
- the grading sheet (``grading.py``): one row per sampled fact, a drop-down
  on the verdict column, and a second sheet, ``sample``, that states the seed
  and the sample and frame sizes.

A drop-down is an inline list when the choices fit Excel's limit of 255
characters; longer lists go into a hidden sheet named ``lists`` and the
validation points at its range.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .errors import InvalidInput
from .paths import require_file

#: Excel's limit on the length of an inline drop-down list.
INLINE_LIST_LIMIT = 255
LISTS_SHEET = "lists"


@dataclass
class Column:
    """One column of a sheet."""

    name: str
    width: float = 16
    locked: bool = False
    choices: Sequence[str] = ()
    wrap: bool = False


def write_csv(path: Path, columns: Sequence[Column], rows: Iterable[Sequence[Any]]) -> None:
    """The CSV twin: header plus rows, UTF-8, one line per row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow([column.name for column in columns])
        for row in rows:
            writer.writerow(["" if cell is None else cell for cell in row])


def write_sheet(
    path: Path,
    columns: Sequence[Column],
    rows: Sequence[Sequence[Any]],
    title: str = "sheet",
    spare_rows: int = 25,
    freeze: str = "A2",
    auto_filter: bool = False,
    extra_sheets: Sequence[
        tuple[str, Sequence[str], Sequence[Sequence[Any]], Sequence[float]]
    ] = (),
) -> None:
    """Write ``path`` (``.xlsx``) and its ``.csv`` twin.

    The header row is bold and frozen. Columns marked ``locked`` cannot be
    edited while the sheet is protected (it is, without a password). Drop-down
    lists cover the rows written plus ``spare_rows`` more, so a row added at
    the end keeps its validation. ``auto_filter`` puts filters on the header,
    which a protected sheet then still allows.
    """
    rows = [list(row) for row in rows]
    write_csv(path.with_suffix(".csv"), columns, rows)
    path.parent.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = title
    sheet.append([column.name for column in columns])
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="E8E8E8")
    for row in rows:
        sheet.append(row)
    sheet.freeze_panes = freeze
    for index, column in enumerate(columns, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = column.width
    for row in sheet.iter_rows(min_row=2):
        for index, cell in enumerate(row, start=1):
            cell.protection = Protection(locked=columns[index - 1].locked)
            if columns[index - 1].wrap:
                cell.alignment = Alignment(wrap_text=True, vertical="top")

    last = max(len(rows) + 1 + spare_rows, 2)

    # Pass one: the formula of every drop-down. A list that is too long for
    # Excel's inline form gets a column of the hidden "lists" sheet instead.
    formulas: list[str | None] = [None] * len(columns)
    long_lists: list[tuple[int, Sequence[str]]] = []
    for index, column in enumerate(columns):
        if not column.choices:
            continue
        inline = '"' + ",".join(column.choices) + '"'
        if len(inline) <= INLINE_LIST_LIMIT:
            formulas[index] = inline
        else:
            long_lists.append((index, column.choices))
    if long_lists:
        lists = workbook.create_sheet(LISTS_SHEET)
        for offset, (index, choices) in enumerate(long_lists):
            list_column = get_column_letter(offset + 1)
            lists.cell(row=1, column=offset + 1, value=columns[index].name)
            for row_index, choice in enumerate(choices, start=2):
                lists.cell(row=row_index, column=offset + 1, value=choice)
            formulas[index] = f"={LISTS_SHEET}!${list_column}$2:${list_column}${len(choices) + 1}"
        lists.sheet_state = "hidden"

    # Pass two: the validations themselves.
    for index, column in enumerate(columns):
        if formulas[index] is None:
            continue
        letter = get_column_letter(index + 1)
        validation = DataValidation(
            type="list",
            formula1=formulas[index],
            allow_blank=True,
            showErrorMessage=True,
            errorTitle=column.name,
            error="Pick a value from the list.",
        )
        sheet.add_data_validation(validation)
        validation.add(f"{letter}2:{letter}{last}")

    for name, header, body, widths in extra_sheets:
        extra = workbook.create_sheet(name)
        extra.append(list(header))
        for cell in extra[1]:
            cell.font = Font(bold=True)
        for row in body:
            extra.append(list(row))
        extra.freeze_panes = "A2"
        for index, width in enumerate(widths, start=1):
            extra.column_dimensions[get_column_letter(index)].width = width

    if any(column.locked for column in columns):
        sheet.protection.sheet = True
        sheet.protection.insertRows = False
        sheet.protection.deleteRows = False
        if auto_filter:
            sheet.protection.sort = False
            sheet.protection.autoFilter = False
    if auto_filter and rows:
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{len(rows) + 1}"
    workbook.save(path)


@dataclass
class Sheet:
    """A sheet as read back: header names, rows keyed by them, and the line
    of each row. The header is line 1, as in a spreadsheet."""

    header: list[str]
    rows: list[dict[str, str]]
    lines: list[int]
    source: Path = field(default_factory=Path)


def cell_text(value: Any) -> str:
    """A spreadsheet cell as text: empty for blank, no ``.0`` on numbers."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def read_sheet(path: Path) -> Sheet:
    """Read the ``.xlsx`` or ``.csv`` sheet a human filled in."""
    require_file(path, "the filled sheet")
    if path.suffix.lower() == ".csv":
        return _read_csv(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        return _read_xlsx(path)
    raise InvalidInput(path, "expected an .xlsx or a .csv sheet")


def _read_csv(path: Path) -> Sheet:
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise InvalidInput(path, "the sheet is empty")
            names = [name.strip() for name in header]
            rows: list[dict[str, str]] = []
            lines: list[int] = []
            last = reader.line_num
            for record in reader:
                start, last = last + 1, reader.line_num
                if not any(cell.strip() for cell in record):
                    continue
                rows.append(
                    {
                        name: (record[index].strip() if index < len(record) else "")
                        for index, name in enumerate(names)
                        if name
                    }
                )
                lines.append(start)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise InvalidInput(path, f"cannot be read: {error}") from error
    if not any(names):
        raise InvalidInput(path, "the header row is empty")
    return Sheet(names, rows, lines, path)


def _read_xlsx(path: Path) -> Sheet:
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
    except Exception as error:  # openpyxl raises several unrelated types
        raise InvalidInput(path, f"cannot be read as a workbook: {error}") from error
    try:
        target = next(
            (ws for ws in workbook.worksheets if ws.title.casefold() != "labels"),
            workbook.worksheets[0] if workbook.worksheets else None,
        )
        if target is None:
            raise InvalidInput(path, "the workbook has no sheet")
        raw = list(target.iter_rows(values_only=True))
    finally:
        workbook.close()
    if not raw:
        raise InvalidInput(path, "the sheet is empty")
    names = [cell_text(cell).strip() for cell in raw[0]]
    rows: list[dict[str, str]] = []
    lines: list[int] = []
    for index, record in enumerate(raw[1:], start=2):
        if not any(cell not in (None, "") for cell in record):
            continue
        rows.append(
            {
                name: cell_text(record[pos]).strip()
                for pos, name in enumerate(names)
                if name and pos < len(record)
            }
        )
        lines.append(index)
    if not any(names):
        raise InvalidInput(path, "the header row is empty")
    return Sheet(names, rows, lines, path)


def need_columns(path: Path, sheet: Sheet, required: Iterable[str]) -> None:
    """The header must carry these columns; others are ignored."""
    have = {name.casefold() for name in sheet.header}
    missing = [name for name in required if name.casefold() not in have]
    if missing:
        raise InvalidInput(
            path,
            f"the header lacks {', '.join(missing)}; it reads: {', '.join(sheet.header)}",
        )
