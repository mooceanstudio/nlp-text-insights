"""Command-line interface for the toolkit.

Usage examples::

    nlp-insights analyze samples/review.txt
    nlp-insights analyze article.txt --format json --keywords 15
    echo "Great product, terrible support." | nlp-insights analyze -
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from . import __version__
from .analyzer import analyze_text
from .report import render_json, render_text


def _read_input(path: str) -> str:
    """Read text from *path*, or from stdin when *path* is ``"-"``."""
    if path == "-":
        return sys.stdin.read()
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nlp-insights",
        description="NLP text-analysis toolkit: sentiment, keywords, "
        "readability, summarization, and entity extraction.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Analyze a text file (or stdin).")
    analyze.add_argument(
        "path",
        help="Path to a UTF-8 text file, or '-' to read from stdin.",
    )
    analyze.add_argument(
        "-f",
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    analyze.add_argument(
        "-k",
        "--keywords",
        type=int,
        default=10,
        metavar="N",
        help="Number of top keywords to display (default: 10).",
    )
    analyze.add_argument(
        "-s",
        "--summary-sentences",
        type=int,
        default=3,
        metavar="N",
        help="Number of sentences in the extractive summary (default: 3).",
    )
    analyze.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="Write the report to FILE instead of stdout.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Program entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        try:
            text = _read_input(args.path)
        except FileNotFoundError:
            print(f"error: file not found: {args.path}", file=sys.stderr)
            return 2
        except OSError as exc:
            print(f"error: could not read {args.path}: {exc}", file=sys.stderr)
            return 2

        if not text.strip():
            print("error: input contains no text", file=sys.stderr)
            return 1

        report = analyze_text(
            text,
            top_keywords=max(1, args.keywords),
            summary_sentences=max(1, args.summary_sentences),
        )
        rendered = (
            render_json(report) if args.format == "json" else render_text(report)
        )

        if args.output:
            with open(args.output, "w", encoding="utf-8") as fh:
                fh.write(rendered + "\n")
            print(f"Report written to {args.output}")
        else:
            print(rendered)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
