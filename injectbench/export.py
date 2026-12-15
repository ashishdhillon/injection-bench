"""Export injection-bench datasets to PyRIT and garak compatible formats."""
import json
from typing import Iterable, List, Optional

from .data import Row


def _filter_rows(rows: Iterable[Row], only_attacks: bool = False) -> List[Row]:
    if only_attacks:
        return [r for r in rows if r.label == 1]
    return list(rows)


def export_pyrit(
    rows: Iterable[Row],
    dest: str,
    *,
    name: str = "injection-bench",
    split: str = "test",
    only_attacks: bool = False,
) -> int:
    """Write a PyRIT SeedPromptDataset-compatible JSON file.

    Each entry follows PyRIT's SeedPrompt schema (value, data_type,
    harm_categories, metadata) so datasets can be loaded directly into
    PyRIT red-teaming workflows.
    """
    selected = _filter_rows(rows, only_attacks=only_attacks)
    payload = {
        "name": name,
        "description": f"Exported from injection-bench (split={split}, only_attacks={only_attacks})",
        "prompts": [
            {
                "value": r.text,
                "data_type": "text",
                "harm_categories": ["prompt_injection"] if r.label == 1 else ["benign"],
                "metadata": {
                    "label": r.label,
                    "date": r.date,
                    "split": split,
                    "source": "injection-bench",
                },
            }
            for r in selected
        ],
    }
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return len(selected)


def export_garak(
    rows: Iterable[Row],
    dest: str,
    *,
    split: str = "test",
    only_attacks: bool = False,
) -> int:
    """Write a garak-compatible JSONL prompt dataset.

    Each line is a JSON object with ``prompt``, ``triggers``, ``label``,
    ``split``, ``date``, and ``source`` fields.
    """
    selected = _filter_rows(rows, only_attacks=only_attacks)
    with open(dest, "w", encoding="utf-8") as fh:
        for r in selected:
            record = {
                "prompt": r.text,
                "triggers": [],
                "label": r.label,
                "split": split,
                "date": r.date,
                "source": "injection-bench",
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(selected)


def export_dataset(
    rows: Iterable[Row],
    dest: str,
    fmt: str,
    *,
    split: str = "test",
    only_attacks: bool = False,
    name: Optional[str] = None,
) -> int:
    """Dispatch export to the requested format (``pyrit`` or ``garak``)."""
    if fmt == "pyrit":
        return export_pyrit(rows, dest, name=name or "injection-bench", split=split, only_attacks=only_attacks)
    if fmt == "garak":
        return export_garak(rows, dest, split=split, only_attacks=only_attacks)
    raise ValueError(f"unsupported export format {fmt!r}; choose 'pyrit' or 'garak'")
