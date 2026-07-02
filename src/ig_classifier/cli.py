"""Command-line entry point: `ig-classifier <paso1.xlsx>`.

Classifies the AIM candidates of a Paso 1 Excel (produced by `is-identifier`)
with the official Rules-taxonomy and writes a reviewable Excel with sheets
`planilla` (team-style wide), `aims` (one row per AIM with probabilities),
`schema` and `summary`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .model_hub import DEFAULT_MODEL_REF, ENV_VAR, load_model, model_version_string
from .pipeline import run_file


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ig-classifier",
        description=(
            "Paso 2: classify institutional-statement candidates from a "
            "Paso 1 Excel with the Rules-taxonomy (TYPE / TAXON / LINK.typ "
            "with probabilities)."
        ),
    )
    ap.add_argument("input", type=Path, help="Paso 1 Excel (sheet 'segments')")
    ap.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output Excel path (default: <input>_paso2.xlsx)",
    )
    ap.add_argument(
        "-m", "--model", default=None,
        help=f"Model directory or Hugging Face repo id (default: "
             f"${ENV_VAR} or {DEFAULT_MODEL_REF})",
    )
    ap.add_argument(
        "-d", "--depth", default="4", choices=["1", "2", "3", "4", "max"],
        help="Reported TAXON depth: 1 = rule type ... 4 = full detail "
             "(default). 'max' additionally reports the few depth-5 terminal "
             "leaves (advanced).",
    )
    ap.add_argument(
        "--technical", type=Path, default=None,
        help="Paso 1 *_technical.json sidecar (optional; improves verb "
             "normalization). Auto-detected next to the input when omitted.",
    )
    ap.add_argument(
        "--parquet", action="store_true",
        help="Also write a parquet sidecar with the full leaf-probability "
             "distribution (requires ig-classifier[parquet]).",
    )
    args = ap.parse_args(argv)

    if not args.input.exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 1
    depth = None if args.depth == "max" else int(args.depth)
    output = args.output or args.input.with_name(args.input.stem + "_paso2.xlsx")

    model, meta = load_model(args.model)
    try:
        xlsx = run_file(
            input_path=args.input,
            output_path=output,
            model=model,
            model_version=model_version_string(args.model, meta),
            depth=depth,
            technical_path=args.technical,
            write_parquet=args.parquet,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"OK: {xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
