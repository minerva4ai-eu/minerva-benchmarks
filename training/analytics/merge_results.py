"""Merge a training results CSV (base) with an update results CSV.

The merge works between exactly two files: the FIRST file is the base
(the target); the SECOND file provides the update context. The operation
(``--mode``) is applied to the base file using the update file:

- ``replace`` (default): for experiments present in both files (same
  identity — see IDENTITY_COLUMNS), the conflicting runs are resolved by
  keeping the one with the highest ``Training Throughput (tokens/sec)``
  (ties: the update file wins). Update-only experiments are appended.
  Base rows keep their original order and are only dropped where an update
  identity replaces them; base-only identities (including any base-internal
  duplicates) are never touched.
- ``concat``: base rows are kept untouched, and update rows whose identity
  is not already present are appended — combining the files with no
  overwrite (update rows matching a base identity are skipped).

The output schema is the union of both files' columns (base order first);
cells missing in a row are written empty. Input files are never modified.

Example:
    python -m analytics.merge_results base.csv updates.csv \
        --output merged.csv --mode replace
"""

import argparse
import csv
import sys
from pathlib import Path

THROUGHPUT_COLUMN = "Training Throughput (tokens/sec)"

# Columns that define a unique experiment run. Two rows sharing all of these
# (after value normalisation, so '4' == '4.0') are conflicting runs of the
# same experiment. Run provenance (Job/Step ID, Date, Comment, Source
# Directory) and measured metrics are deliberately NOT part of the identity,
# so re-runs of the same experiment collide and can be replaced. Repeat ID IS
# part of the identity: statistical repeats of one experiment are distinct
# runs that must not be collapsed into each other; only re-runs of the same
# (configuration, repeat) pair collide.
IDENTITY_COLUMNS = [
    "Supercomputer",
    "Model",
    "Framework",
    "Dataset",
    "TypeParallelism",
    "Tensor Parallel (TP)",
    "Pipeline Parallel (PP)",
    "Data Parallel (DP)",
    "Context Parallel (CP)",
    "Sequence Parallel (SP)",
    "Expert Parallel (EP)",
    "Number of Nodes",
    "GPUs per Node",
    "Total GPUs used",
    "Precision Type",
    "Batch Size",
    "Accumulation Gradients",
    "Max Length",
    "Number of Trainable Parameters",
    "Learning Rate",
    "Repeat ID",
]


class MergeError(Exception):
    """Raised when the merge cannot be performed."""


def _norm(value):
    """Normalise an identity value so that '4' and '4.0' compare equal."""
    value = (value or "").strip()
    try:
        return f"{float(value):g}"
    except ValueError:
        return value


def _identity(row):
    return tuple(_norm(row.get(col)) for col in IDENTITY_COLUMNS)


def _throughput(row):
    """Return the row's training throughput, or -inf when missing/invalid/NaN."""
    try:
        value = float(str(row.get(THROUGHPUT_COLUMN, "")).strip())
    except ValueError:
        return float("-inf")
    if value != value:  # NaN
        return float("-inf")
    return value


def _read_csv(path):
    """Read one results CSV into (fieldnames, rows-as-dicts)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = []
        for raw in reader:
            raw.pop(None, None)  # drop surplus cells (csv 'restkey')
            rows.append({k: ("" if v is None else v) for k, v in raw.items()})
    return fieldnames, rows


def merge_results_csvs(base, update, output, mode="replace", force=False):
    """Merge the ``update`` CSV into the ``base`` CSV, writing ``output``.

    Exactly two input files: ``base`` is the target the merge is applied to,
    ``update`` provides the context it is compared against. Returns a summary
    dict; raises ``MergeError`` on invalid usage or unreadable inputs.
    """
    if mode not in ("replace", "concat"):
        raise MergeError(
            f"Unknown merge mode '{mode}' (expected 'replace' or 'concat')."
        )

    out_path = Path(output)
    base_p, update_p = Path(base), Path(update)
    if not base_p.is_file():
        raise MergeError(f"Base file not found: '{base}'")
    if not update_p.is_file():
        raise MergeError(f"Update file not found: '{update}'")
    if out_path.resolve() in {base_p.resolve(), update_p.resolve()}:
        raise MergeError(
            f"Output file '{output}' is also an input file; refusing to overwrite it."
        )
    if out_path.exists() and not force:
        raise MergeError(
            f"Output file '{output}' already exists. Use --force to overwrite it."
        )

    base_fields, base_rows = _read_csv(base_p)
    upd_fields, upd_rows = _read_csv(update_p)

    # Union of columns: base order first, then update-only columns.
    column_order: list[str] = []
    seen_columns: set[str] = set()
    for col in base_fields + upd_fields:
        if col not in seen_columns:
            seen_columns.add(col)
            column_order.append(col)

    missing_identity_columns = sorted(
        col for col in IDENTITY_COLUMNS if col not in seen_columns
    )

    if mode == "replace" and THROUGHPUT_COLUMN not in seen_columns:
        raise MergeError(
            f"Mode 'replace' resolves conflicting runs by the highest "
            f"'{THROUGHPUT_COLUMN}', but neither input has that column. "
            "Use --mode concat instead."
        )

    # Group rows by identity, preserving file order.
    base_by_id: dict[tuple, list[dict]] = {}
    for row in base_rows:
        base_by_id.setdefault(_identity(row), []).append(row)
    upd_by_id: dict[tuple, list[dict]] = {}
    for row in upd_rows:
        upd_by_id.setdefault(_identity(row), []).append(row)

    merged: list[dict] = []
    stats = {
        "collisions": 0,  # identities present in both files
        "update_wins": 0,  # collisions won by an update row
        "base_wins": 0,  # collisions won by a base row
        "appended": 0,  # rows appended from the update file
        "skipped": 0,  # update rows skipped (identity already in output)
    }

    if mode == "replace":
        emitted: set[tuple] = set()
        # 1. Walk the base in order: collisions are replaced in place by a
        #    single winner; base-only identities are kept as-is.
        for row in base_rows:
            idn = _identity(row)
            if idn in emitted:
                continue
            emitted.add(idn)
            if idn in upd_by_id:
                stats["collisions"] += 1
                candidates = [(0, i, r) for i, r in enumerate(base_by_id[idn])] + [
                    (1, i, r) for i, r in enumerate(upd_by_id[idn])
                ]
                # Highest throughput wins; ties: later input (update) wins.
                winner = max(
                    candidates, key=lambda c: (_throughput(c[2]), c[0], c[1])
                )
                merged.append(winner[2])
                stats["update_wins" if winner[0] == 1 else "base_wins"] += 1
            else:
                # Base-only identity: keep every base row for it, untouched.
                merged.extend(base_by_id[idn])
        # 2. Append update-only identities (winner among their update rows).
        for idn, rows in upd_by_id.items():
            if idn in emitted:
                continue
            emitted.add(idn)
            winner = max(
                [(0, i, r) for i, r in enumerate(rows)],
                key=lambda c: (_throughput(c[2]), c[0], c[1]),
            )
            merged.append(winner[2])
            stats["appended"] += 1
    else:  # concat
        seen_ids = {_identity(r) for r in base_rows}
        merged.extend(base_rows)
        for row in upd_rows:
            idn = _identity(row)
            if idn in seen_ids:
                stats["skipped"] += 1
                continue
            seen_ids.add(idn)
            merged.append(row)
            stats["appended"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=column_order, lineterminator="\n")
        writer.writeheader()
        writer.writerows(
            {col: row.get(col, "") for col in column_order} for row in merged
        )

    return {
        "mode": mode,
        "base": (str(base), len(base_rows), len(base_by_id)),
        "update": (str(update), len(upd_rows), len(upd_by_id)),
        "kept_rows": len(merged),
        "columns": column_order,
        "missing_identity_columns": missing_identity_columns,
        "output": str(out_path),
        **stats,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Merge an update results CSV into a base results CSV and write a "
            "new file. 'replace' (default) resolves experiments present in "
            "both files by the highest training throughput; 'concat' appends "
            "only update rows not already in the base (no overwrite)."
        )
    )
    parser.add_argument(
        "base", help="Base results CSV — the file the merge is applied to."
    )
    parser.add_argument(
        "update",
        help="Update results CSV — the context compared against the base.",
    )
    parser.add_argument(
        "-o", "--output", required=True, help="Output CSV file to write."
    )
    parser.add_argument(
        "--mode",
        choices=["replace", "concat"],
        default="replace",
        help="Merge mode (default: replace).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    args = parser.parse_args(argv)

    try:
        s = merge_results_csvs(
            args.base, args.update, args.output, mode=args.mode, force=args.force
        )
    except (MergeError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"  base:   {s['base'][0]}: {s['base'][1]} row(s), {s['base'][2]} experiment(s)")
    print(
        f"  update: {s['update'][0]}: {s['update'][1]} row(s), {s['update'][2]} experiment(s)"
    )
    if s["missing_identity_columns"]:
        print(
            "  Warning: identity column(s) missing from the inputs, treated as "
            f"empty: {s['missing_identity_columns']}"
        )
    if s["mode"] == "replace":
        print(
            f"  Collisions: {s['collisions']} (update wins: {s['update_wins']}, "
            f"base wins: {s['base_wins']}) resolved by highest "
            f"'{THROUGHPUT_COLUMN}' (ties: update wins)"
        )
        print(f"  Appended from update (new experiments): {s['appended']}")
    else:
        print(
            f"  Appended from update (new experiments): {s['appended']}, "
            f"skipped (already in base): {s['skipped']} — no overwrite"
        )
    print(f"Merged file written to: {s['output']} ({s['kept_rows']} row(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())