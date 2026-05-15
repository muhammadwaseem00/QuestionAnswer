"""
Simple PDF Q&A agent: extracts text from a PDF and answers using OpenRouter.

Setup:
  python -m venv .venv
  .venv\\Scripts\\activate
  pip install -r requirements.txt   # includes pdfplumber for tables
  copy .env.example .env   # then put your OPENROUTER_API_KEY in .env

Usage:
  python agent.py "What is the main conclusion?"
  python agent.py -i    # interactive: multiple questions

Put your PDF in the project folder as 9thbook.pdf (or change PDF_NAME below).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader

try:
    import pdfplumber  # type: ignore[import-untyped]
except ImportError:
    pdfplumber = None

load_dotenv()

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MAX_DOC_CHARS = 120_000
DEFAULT_MODEL = "openai/gpt-4o-mini"

# PDF file name (no path needed when running). Looks in d:\IlmiGpt\
PDF_NAME = "9thbook"


def resolve_pdf_path() -> Path:
    base = Path(__file__).resolve().parent
    for candidate in (base / PDF_NAME, base / f"{PDF_NAME}.pdf"):
        if candidate.is_file():
            return candidate
    return base / f"{PDF_NAME}.pdf"

SYSTEM = (
    "You answer questions using only the document text the user provides. "
    "Tables may appear as rows separated by ' | ' or under lines like "
    "'[Table N on page P]'; use them for facts and numbers. "
    "If the document does not contain enough information, say so clearly. "
    "Quote short relevant phrases when helpful."
)


def _format_table_rows(rows: list[list[str | None]]) -> str:
    """Turn pdfplumber table rows into readable lines (columns separated by |)."""
    lines: list[str] = []
    for row in rows:
        cells: list[str] = []
        for c in row:
            s = (str(c) if c is not None else "").strip().replace("\n", " ")
            cells.append(s)
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _extract_with_pypdf(path: Path) -> str:
    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n\n".join(parts).strip()


def extract_pdf_text(path: Path) -> str:
    """
    Prefer pdfplumber: better line/column layout and explicit table extraction.
    Falls back to pypdf if pdfplumber is missing or fails.
    """
    if pdfplumber is not None:
        try:
            parts: list[str] = []
            with pdfplumber.open(str(path)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    chunks: list[str] = []
                    body = (page.extract_text() or "").strip()
                    if body:
                        chunks.append(body)

                    tables = page.extract_tables() or []
                    for ti, table in enumerate(tables, start=1):
                        if not table:
                            continue
                        formatted = _format_table_rows(table)
                        if formatted.strip():
                            chunks.append(
                                f"[Table {ti} on page {page_num}]\n{formatted}"
                            )

                    if chunks:
                        parts.append(
                            f"--- Page {page_num} ---\n" + "\n\n".join(chunks)
                        )

            merged = "\n\n".join(parts).strip()
            if merged:
                return merged
        except Exception as exc:  # noqa: BLE001 — fallback path
            print(
                f"Warning: pdfplumber extraction failed ({exc!s}); "
                "falling back to pypdf.",
                file=sys.stderr,
            )

    return _extract_with_pypdf(path)


def build_user_message(doc_text: str, question: str) -> str:
    return f"Document:\n\n{doc_text}\n\n---\n\nQuestion: {question}"


def get_openrouter_base_url() -> str:
    raw = os.environ.get("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).strip()
    return raw or DEFAULT_OPENROUTER_BASE_URL


def make_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print(
            "Missing OPENROUTER_API_KEY. Copy .env.example to .env and set your key.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    base_url = get_openrouter_base_url()

    default_headers: dict[str, str] = {}
    site_url = os.environ.get("OPENROUTER_SITE_URL")
    app_name = os.environ.get("OPENROUTER_APP_NAME")
    if site_url:
        default_headers["HTTP-Referer"] = site_url
    if app_name:
        default_headers["X-Title"] = app_name

    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        default_headers=default_headers or None,
    )


def answer_question(client: OpenAI, model: str, doc_text: str, question: str) -> str:
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_user_message(doc_text, question)},
        ],
    )
    msg = completion.choices[0].message
    return (msg.content or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about a PDF.")
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Question to ask (omit with -i for interactive mode)",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Ask multiple questions in a loop (empty line to exit)",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL),
        help=f"OpenRouter model id (default: {DEFAULT_MODEL})",
    )
    args = parser.parse_args()

    pdf_path = resolve_pdf_path()
    if not pdf_path.is_file():
        print(f"File not found: {pdf_path}", file=sys.stderr)
        raise SystemExit(1)

    raw = extract_pdf_text(pdf_path)
    if not raw:
        print(
            "No text extracted from the PDF. It may be scanned images only; "
            "you would need OCR (e.g. pymupdf + vision) for that.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if len(raw) > MAX_DOC_CHARS:
        raw = raw[:MAX_DOC_CHARS] + "\n\n[... document truncated for length ...]"
        print(
            f"Note: document was truncated to ~{MAX_DOC_CHARS} characters.",
            file=sys.stderr,
        )

    client = make_client()
    model = args.model

    if args.interactive:
        print(f"Interactive mode ({model}) — type questions (empty line to quit).\n")
        while True:
            try:
                q = input("Question: ").strip()
            except EOFError:
                break
            if not q:
                break
            print(answer_question(client, model, raw, q))
            print()
        return

    q = (args.question or "").strip()
    if not q:
        q = input("Question: ").strip()
    if not q:
        print("No question provided.", file=sys.stderr)
        raise SystemExit(1)

    print(answer_question(client, model, raw, q))


if __name__ == "__main__":
    main()
