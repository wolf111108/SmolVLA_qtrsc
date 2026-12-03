#!/usr/bin/env python
"""Offline pre-flight check for the figdraw pie specs in this directory.

``figdraw validate`` is not available on every machine, so this script re-implements
the *hard* rules from ``AGENTS.md`` §3-§6 that would make ``figdraw`` reject a spec.
It never modifies data -- it only reports.

Checks
------
1. YAML parses and ``kind: pie`` uses ``template: pie.standard@1.0.0``.
2. ``data.source`` resolves relative to the spec file and is a non-empty CSV.
3. Every ``encoding.*.field`` exists as a CSV column.
4. Category column has no empty / duplicate values.
5. ``order`` (if present) exactly enumerates the observed categories.
6. Every value is finite and non-negative, and the total is > 0.
7. ``normalize: true`` or total == 1.
8. Every category ID has an ``overrides.series`` entry with a ``color``.
9. Series / category IDs are ASCII.
10. ``theme_file`` (if used) exists and its ``id`` matches ``theme``.
11. ``size`` is present and not below the 85 mm single-column guidance.

Usage
-----
    python plots/vlm_expert_mac_pie/scripts/validate_specs.py
    python plots/vlm_expert_mac_pie/scripts/validate_specs.py specs/vlm_block_macs.yaml
"""

from __future__ import annotations

import csv
import math
import re
import sys
from pathlib import Path

import yaml

PLOT_DIR = Path(__file__).resolve().parents[1]
SPEC_DIR = PLOT_DIR / "specs"
ASCII_ID = re.compile(r"^[A-Za-z0-9_.\-]+$")


class Fail(Exception):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise Fail(message)


def load_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def validate(spec_path: Path) -> list[str]:
    notes: list[str] = []
    spec = yaml.safe_load(spec_path.read_text())

    check(isinstance(spec, dict), "spec is not a mapping")
    for key in ("schema_version", "id", "kind", "template", "size", "data", "encoding"):
        check(key in spec, f"missing required key {key!r}")
    check(spec["kind"] == "pie", f"kind is {spec['kind']!r}, expected 'pie'")
    check(spec["template"] == "pie.standard@1.0.0",
          f"template is {spec['template']!r}, expected 'pie.standard@1.0.0'")
    check(bool(ASCII_ID.match(str(spec["id"]))), f"id {spec['id']!r} is not ASCII")

    # --- data source -------------------------------------------------------
    data = spec["data"]
    check("source" in data, "data.source is required (inline not used here)")
    data_path = (spec_path.parent / data["source"]).resolve()
    check(data_path.is_file(), f"data.source does not exist: {data_path}")
    header, rows = load_csv(data_path)
    check(bool(rows), f"{data_path.name} has no data rows")

    # --- theme_file --------------------------------------------------------
    if "theme_file" in spec:
        theme_path = (spec_path.parent / spec["theme_file"]).resolve()
        check(theme_path.is_file(), f"theme_file does not exist: {theme_path}")
        theme = yaml.safe_load(theme_path.read_text())
        check(theme.get("id") == spec.get("theme"),
              f"theme {spec.get('theme')!r} != theme_file id {theme.get('id')!r}")

    # --- encoding ----------------------------------------------------------
    encoding = spec["encoding"]
    check("category" in encoding and "value" in encoding,
          "encoding must define category and value")

    cat_field = encoding["category"]["field"]
    val_field = encoding["value"]["field"]
    for name, field in (("category", cat_field), ("value", val_field)):
        check(field in header, f"encoding.{name}.field {field!r} not in CSV header {header}")

    categories = [row[cat_field] for row in rows]
    check(all(cat != "" for cat in categories), "empty category ID in CSV")
    check(len(set(categories)) == len(categories),
          f"duplicate category IDs: {[c for c in set(categories) if categories.count(c) > 1]}")

    order = encoding["category"].get("order")
    if order is not None:
        check(len(set(order)) == len(order), "order contains duplicates")
        check(set(order) == set(categories),
              f"order != observed categories; extra={sorted(set(order) - set(categories))} "
              f"missing={sorted(set(categories) - set(order))}")
        ordered = list(order)
    else:
        ordered = categories
        notes.append("no encoding.category.order -> figdraw uses first-appearance order")

    # --- values ------------------------------------------------------------
    values = []
    for row in rows:
        raw = row[val_field]
        check(raw not in ("", None), f"empty value for category {row[cat_field]!r}")
        try:
            value = float(raw)
        except ValueError:
            raise Fail(f"non-numeric value {raw!r} for category {row[cat_field]!r}") from None
        check(math.isfinite(value), f"non-finite value for {row[cat_field]!r}")
        check(value >= 0, f"negative value {value} for {row[cat_field]!r}")
        values.append(value)
    total = sum(values)
    check(total > 0, "pie total is not positive")

    options = spec.get("options") or {}
    normalize = options.get("normalize", False)
    if not normalize:
        check(abs(total - 1.0) < 1e-9,
              f"normalize: false requires total == 1, got {total}")

    # --- series styles -----------------------------------------------------
    overrides = (spec.get("overrides") or {}).get("series") or {}
    for category in ordered:
        check(category in overrides,
              f"category {category!r} needs overrides.series style")
        check("color" in overrides[category],
              f"overrides.series.{category} needs a color")
        check(bool(ASCII_ID.match(str(category))),
              f"category ID {category!r} is not ASCII")
    extra = set(overrides) - set(ordered)
    check(not extra, f"overrides.series has unused IDs: {sorted(extra)}")

    # --- size --------------------------------------------------------------
    size = spec["size"]
    for key in ("width_mm", "height_mm"):
        check(key in size, f"size.{key} is required")
        check(float(size[key]) > 0, f"size.{key} must be positive")
    if float(size["width_mm"]) < 85:
        notes.append(f"width_mm={size['width_mm']} is below the 85 mm single-column guidance")

    notes.append(f"total={total:.6f} over {len(rows)} categories; "
                 f"normalize={normalize}")
    return notes


def main(argv: list[str]) -> int:
    targets = [Path(a).resolve() for a in argv[1:]] or sorted(SPEC_DIR.glob("*.yaml"))
    targets = [t for t in targets if t.name != "manifest.yaml"]
    if not targets:
        print("no specs found", file=sys.stderr)
        return 2

    failed = 0
    for path in targets:
        label = path.relative_to(PLOT_DIR)
        try:
            notes = validate(path)
        except Fail as exc:
            print(f"FAIL  {label}\n        {exc}")
            failed += 1
        except yaml.YAMLError as exc:
            print(f"FAIL  {label}\n        YAML parse error: {exc}")
            failed += 1
        else:
            print(f"PASS  {label}")
            for note in notes:
                print(f"        - {note}")

    print(f"\n{len(targets) - failed}/{len(targets)} specs PASS")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
