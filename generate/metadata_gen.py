#!/usr/bin/env python3
"""
Ophthalmology figure raw-data generation pipeline.

Scans data/figures/ subdirectories, matches each to a PDF in data/PDFs/,
groups multi-page figures, calls GPT-5 with image(s) + surrounding PDF text,
and writes structured metadata JSON + log JSON to data/output/.
"""

import base64
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv
import fitz  # PyMuPDF
from openai import OpenAI, APIError, RateLimitError
from tqdm import tqdm

# ── Configuration ─────────────────────────────────────────────────────────────
MODEL = "gpt-5"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "PDFs"
FIGURES_DIR = DATA_DIR / "figures"
OUTPUT_DIR = DATA_DIR / "output"

# ── Filename pattern ──────────────────────────────────────────────────────────
# e.g. "BCSC_section11_page149_Fig8-12.png"
# e.g. "wills-eye-manual_page466_FigA.15.1.png"
FILENAME_RE = re.compile(
    r"^(?P<book>.+?)_page(?P<page>\d+)_(?P<fig>Fig[A-Za-z0-9.\-]+)\.png$",
    re.IGNORECASE,
)

# ── Prompts ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a medical image analyst specializing in ophthalmology.
You will receive one or more images from an ophthalmology textbook along with surrounding text context from the PDF.

Your task is to generate structured metadata about the figure.

RULES:

1. SUB-FIGURE DETECTION:
   - Carefully examine the image(s) for sub-figure labels (A, B, C, D, etc.).
   - If sub-labels are present, include a "sub_figures" array with label and description for each.
   - If no sub-labels exist, set "sub_figures" to null.

2. MULTI-PAGE FIGURES:
   - If multiple images are provided, they belong to the same figure across multiple pages.
   - Integrate ALL images into one coherent description. Do not describe each page separately.

3. CONTENT QUALITY:
   - The image may contain captions or labels. Use them as context but do NOT simply copy the caption.
   - Provide your own clinical interpretation with depth beyond the caption.
   - If PDF text context is insufficient (less than 2 relevant sentences), set context_confidence to "low".
   - All values must be in English.

4. NULL HANDLING:
   - Not every figure depicts a disease. Anatomy diagrams, optical diagrams, statistical charts, instruments, etc. do not have etiology, symptoms, or treatment.
   - Set etiology to null, symptoms to [], and treatment to null when they do not apply.
   - condition_name should still be filled with the topic name (e.g., "Retinal Nerve Fiber Layer Anatomy", "Humphrey Visual Field Interpretation", "Slit Lamp Components").

5. OUTPUT:
   - Return ONLY valid JSON. No markdown, no code fences, no explanation."""

USER_PROMPT_TEMPLATE = """\
Figure ID: {figure_id}
Book: {book_id}
Pages: {pages}
Number of images: {num_images}

PDF text context (pages {context_start} to {context_end}):
---
{extracted_text}
---

Generate metadata JSON:

{{
  "figure_id": "{figure_id}",
  "pages": {pages},
  "title": "...",
  "description": "...",
  "condition_name": "...",
  "etiology": "..." or null,
  "symptoms": [...] or [],
  "treatment": "..." or null,
  "clinical_significance": "...",
  "keywords": [...],
  "sub_figures": [...] or null,
  "context_confidence": "high" or "low",
  "_book": "{book_id}",
  "_image_files": {image_files}
}}"""


# ── Logging ───────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("figure_pipeline")
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        fh = logging.FileHandler(OUTPUT_DIR / "processing.log", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


# ── Step 1: Directory scan & matching ─────────────────────────────────────────
def scan_and_match(logger: logging.Logger) -> list[tuple[str, Path]]:
    """Scan figures subdirectories and match to PDFs. Return [(book_id, pdf_path)]."""
    if not FIGURES_DIR.is_dir():
        logger.error("Figures directory not found: %s", FIGURES_DIR)
        return []

    matched = []
    for book_dir in sorted(FIGURES_DIR.iterdir()):
        if not book_dir.is_dir():
            continue
        book_id = book_dir.name
        pdf_path = PDF_DIR / f"{book_id}.pdf"
        if pdf_path.exists():
            logger.info("  Matched: %s → %s", book_id, pdf_path.name)
            matched.append((book_id, pdf_path))
        else:
            logger.warning("  %s → PDF not found (SKIP)", book_id)

    logger.info("Matched %d / %d book(s).", len(matched),
                len([d for d in FIGURES_DIR.iterdir() if d.is_dir()]))
    return matched


# ── Step 2: Image scan & grouping ─────────────────────────────────────────────
def scan_and_group_figures(
    book_id: str, logger: logging.Logger
) -> list[dict]:
    """
    Scan images for a book, group by figure_id.
    Returns list of figure groups, each with:
      figure_id, pages (sorted), image_files (sorted), image_paths (sorted)
    """
    book_dir = FIGURES_DIR / book_id
    raw: dict[str, list[tuple[int, str, Path]]] = defaultdict(list)

    for img_path in sorted(book_dir.iterdir()):
        if not img_path.is_file() or not img_path.suffix.lower() == ".png":
            continue
        m = FILENAME_RE.match(img_path.name)
        if not m:
            logger.warning("[%s] Filename parse failed, skipping: %s", book_id, img_path.name)
            continue
        fig_id = m.group("fig")
        page = int(m.group("page"))
        raw[fig_id].append((page, img_path.name, img_path))

    groups = []
    multi_page_figs = []
    for fig_id, entries in sorted(raw.items()):
        entries.sort(key=lambda e: e[0])
        pages = [e[0] for e in entries]
        filenames = [e[1] for e in entries]
        paths = [e[2] for e in entries]
        groups.append({
            "figure_id": fig_id,
            "pages": pages,
            "image_files": filenames,
            "image_paths": paths,
        })
        if len(pages) > 1:
            multi_page_figs.append(fig_id)

    logger.info("[%s] %d image files → %d unique figures (%d multi-page: %s)",
                book_id, sum(len(g["pages"]) for g in groups), len(groups),
                len(multi_page_figs),
                ", ".join(multi_page_figs) if multi_page_figs else "none")
    return groups


# ── Step 3: PDF text extraction ───────────────────────────────────────────────
def load_pdf_pages(pdf_path: Path) -> dict[int, str]:
    """Return {0-indexed page: text} for the entire PDF."""
    doc = fitz.open(pdf_path)
    pages = {i: page.get_text() for i, page in enumerate(doc)}
    doc.close()
    return pages


def get_context(
    pages: dict[int, str],
    figure_pages: list[int],
    logger: logging.Logger,
    book_id: str,
    figure_id: str,
) -> tuple[str, int, int]:
    """
    Extract text from first_page-2 to last_page+2 (1-indexed page numbers).
    Returns (text, context_start_page, context_end_page).
    """
    total = len(pages)
    first_page = min(figure_pages)
    last_page = max(figure_pages)

    start_idx = max(0, first_page - 1 - 2)  # convert to 0-indexed, then -2
    end_idx = min(total - 1, last_page - 1 + 2)  # convert to 0-indexed, then +2

    parts = []
    for idx in range(start_idx, end_idx + 1):
        if idx in pages:
            parts.append(f"--- Page {idx + 1} ---\n{pages[idx]}")

    text = "\n\n".join(parts)
    if len(text) < 100:
        logger.warning("[%s] %s: extracted text is very short (%d chars)",
                       book_id, figure_id, len(text))

    return text, start_idx + 1, end_idx + 1  # return as 1-indexed


# ── Step 4: OpenAI API call ───────────────────────────────────────────────────
def encode_image_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def image_media_type(path: Path) -> str:
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "image/png")


def call_openai(
    client: OpenAI,
    figure_group: dict,
    book_id: str,
    context_text: str,
    context_start: int,
    context_end: int,
    logger: logging.Logger,
    max_retries: int = 3,
) -> dict | None:
    """Call API with image(s) + context; return parsed JSON dict or None."""
    fig_id = figure_group["figure_id"]
    pages = figure_group["pages"]
    image_paths = figure_group["image_paths"]
    image_files = figure_group["image_files"]

    user_prompt = USER_PROMPT_TEMPLATE.format(
        figure_id=fig_id,
        book_id=book_id,
        pages=json.dumps(pages),
        num_images=len(image_paths),
        context_start=context_start,
        context_end=context_end,
        extracted_text=context_text,
        image_files=json.dumps(image_files),
    )

    # Build content: text + all images
    content_parts = [{"type": "text", "text": user_prompt}]
    for img_path in image_paths:
        img_b64 = encode_image_b64(img_path)
        mime = image_media_type(img_path)
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{img_b64}"},
        })

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content_parts},
    ]

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=1,
                max_completion_tokens=2048,
            )
            content = resp.choices[0].message.content.strip()
            # Strip markdown fences if present
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content)
            return json.loads(content)

        except (RateLimitError, APIError) as e:
            wait = 2 ** attempt
            logger.warning(
                "API error attempt %d/%d for %s: %s — retry in %ds",
                attempt, max_retries, fig_id, e, wait,
            )
            time.sleep(wait)
        except json.JSONDecodeError as e:
            logger.error(
                "JSON parse error for %s attempt %d: %s\nRaw: %.300s",
                fig_id, attempt, e, content,
            )
            if attempt < max_retries:
                time.sleep(2 ** attempt)
        except Exception as e:
            logger.error(
                "Unexpected error for %s attempt %d: %s",
                fig_id, attempt, e,
            )
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    logger.error("All retries exhausted for %s", fig_id)
    return None


# ── Step 5: Validation ────────────────────────────────────────────────────────
REQUIRED_FIELDS = [
    "figure_id", "pages", "title", "description", "condition_name",
    "clinical_significance", "keywords", "context_confidence",
    "_book", "_image_files",
]


def validate_result(result: dict, figure_group: dict, book_id: str, logger: logging.Logger) -> list[str]:
    """Validate a single result. Return list of warning messages."""
    warnings = []
    fig_id = figure_group["figure_id"]

    # Check required fields
    for field in REQUIRED_FIELDS:
        if field not in result or result[field] is None:
            warnings.append(f"{fig_id}: missing required field '{field}'")

    # Check _image_files exist on disk
    if "_image_files" in result and isinstance(result["_image_files"], list):
        for fname in result["_image_files"]:
            fpath = FIGURES_DIR / book_id / fname
            if not fpath.exists():
                warnings.append(f"{fig_id}: image file not found: {fname}")

    # Check context_confidence value
    cc = result.get("context_confidence")
    if cc not in ("high", "low"):
        warnings.append(f"{fig_id}: invalid context_confidence: {cc}")

    for w in warnings:
        logger.warning("[%s] Validation: %s", book_id, w)

    return warnings


# ── Result helpers ────────────────────────────────────────────────────────────
def load_existing(output_file: Path) -> tuple[list[dict], set[str]]:
    """Load previously saved results for crash-resume. Returns (results, set of done figure_ids)."""
    if output_file.exists():
        with open(output_file, encoding="utf-8") as f:
            results = json.load(f)
        done = {r["figure_id"] for r in results}
        return results, done
    return [], set()


def save_results(results: list[dict], output_file: Path) -> None:
    """Sort by first page ascending, write JSON."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sorted_results = sorted(results, key=lambda r: r.get("pages", [0])[0])
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(sorted_results, f, ensure_ascii=False, indent=2)


def save_log(log_data: dict, log_file: Path) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)


# ── Per-book processing ──────────────────────────────────────────────────────
def process_book(
    book_id: str,
    pdf_path: Path,
    client: OpenAI,
    logger: logging.Logger,
) -> dict:
    """Process all figures for one book. Returns summary dict."""
    output_file = OUTPUT_DIR / f"{book_id}_metadata.json"
    log_file = OUTPUT_DIR / f"{book_id}_log.json"

    logger.info("=" * 60)
    logger.info("Processing: %s", book_id)

    # Step 2: Scan and group
    figure_groups = scan_and_group_figures(book_id, logger)
    if not figure_groups:
        logger.warning("[%s] No figures found — skipping.", book_id)
        return {"book_id": book_id, "total": 0, "success": 0, "fail": 0, "skip": 0}

    # Resume support
    results, done_ids = load_existing(output_file)
    if done_ids:
        logger.info("[%s] Resuming: %d figure(s) already processed.", book_id, len(done_ids))

    # Step 3: Load PDF
    pages = load_pdf_pages(pdf_path)
    total_pdf_pages = len(pages)
    logger.info("[%s] PDF loaded: %d pages.", book_id, total_pdf_pages)

    success_count = 0
    fail_count = 0
    skip_count = 0
    failed_figures = []
    multi_page_figs = []
    sub_figure_figs = []
    low_confidence_figs = []
    all_warnings = []
    confidence_counts = Counter()

    for fg in tqdm(figure_groups, desc=f"{book_id}", unit="fig"):
        fig_id = fg["figure_id"]

        if fig_id in done_ids:
            skip_count += 1
            # Count stats from existing result
            existing = next((r for r in results if r["figure_id"] == fig_id), None)
            if existing:
                cc = existing.get("context_confidence", "unknown")
                confidence_counts[cc] += 1
                if existing.get("sub_figures"):
                    sub_figure_figs.append(fig_id)
                if len(existing.get("pages", [])) > 1:
                    multi_page_figs.append(fig_id)
                if cc == "low":
                    low_confidence_figs.append(fig_id)
            continue

        if len(fg["pages"]) > 1:
            multi_page_figs.append(fig_id)

        # Step 3: Extract context
        context_text, ctx_start, ctx_end = get_context(
            pages, fg["pages"], logger, book_id, fig_id
        )

        # Step 4: API call
        result = call_openai(
            client, fg, book_id, context_text, ctx_start, ctx_end, logger
        )

        if result is None:
            fail_count += 1
            failed_figures.append({
                "figure_id": fig_id,
                "image_files": fg["image_files"],
                "error": "All retries exhausted",
            })
            continue

        # Overwrite authoritative fields
        result["figure_id"] = fig_id
        result["pages"] = fg["pages"]
        result["_book"] = book_id
        result["_image_files"] = fg["image_files"]

        # Step 5: Validate
        warnings = validate_result(result, fg, book_id, logger)
        all_warnings.extend(warnings)

        # Track stats
        cc = result.get("context_confidence", "unknown")
        confidence_counts[cc] += 1
        if cc == "low":
            low_confidence_figs.append(fig_id)
        if result.get("sub_figures"):
            sub_figure_figs.append(fig_id)

        results.append(result)
        done_ids.add(fig_id)
        success_count += 1

        # Incremental save
        save_results(results, output_file)
        time.sleep(1)

    # Final save
    save_results(results, output_file)

    # Build and save log
    log_data = {
        "book_id": book_id,
        "total_figures": len(figure_groups),
        "success": success_count,
        "fail": fail_count,
        "skip_resumed": skip_count,
        "multi_page_figures": multi_page_figs,
        "sub_figure_figures": sub_figure_figs,
        "low_confidence_figures": low_confidence_figs,
        "context_confidence_distribution": dict(confidence_counts),
        "validation_warnings": all_warnings,
        "api_failures": failed_figures,
    }
    save_log(log_data, log_file)

    # Console summary
    print(f"\n{'─' * 50}")
    print(f"Book:            {book_id}")
    print(f"Total figures:   {len(figure_groups)}")
    print(f"Success:         {success_count}")
    print(f"Failed:          {fail_count}")
    print(f"Skipped (resume):{skip_count}")
    print(f"Multi-page:      {len(multi_page_figs)} — {multi_page_figs}")
    print(f"Sub-figures:     {len(sub_figure_figs)} — {sub_figure_figs}")
    print(f"Confidence:      {dict(confidence_counts)}")
    print(f"Output:          {output_file}")
    print(f"Log:             {log_file}")

    return {
        "book_id": book_id,
        "total": len(figure_groups),
        "success": success_count,
        "fail": fail_count,
        "skip": skip_count,
        "multi_page": len(multi_page_figs),
        "sub_figures": len(sub_figure_figs),
        "confidence": dict(confidence_counts),
        "failed_figures": failed_figures,
    }


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    logger = setup_logging()
    load_dotenv(BASE_DIR / ".env")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY is not set.")
        sys.exit(1)
    client = OpenAI(api_key=api_key)

    # Step 1: Scan and match
    logger.info("Step 1: Scanning figures directories and matching PDFs...")
    matched = scan_and_match(logger)
    if not matched:
        logger.error("No matched book-PDF pairs found.")
        sys.exit(1)

    # Process each matched book
    all_summaries = []
    all_failed = []

    for book_id, pdf_path in matched:
        summary = process_book(book_id, pdf_path, client, logger)
        all_summaries.append(summary)
        all_failed.extend(summary.get("failed_figures", []))

    # Final global summary
    total_figs = sum(s["total"] for s in all_summaries)
    total_success = sum(s["success"] for s in all_summaries)
    total_fail = sum(s["fail"] for s in all_summaries)
    total_multi = sum(s.get("multi_page", 0) for s in all_summaries)
    total_subfig = sum(s.get("sub_figures", 0) for s in all_summaries)
    global_confidence = Counter()
    for s in all_summaries:
        global_confidence.update(s.get("confidence", {}))

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    for s in all_summaries:
        print(f"  {s['book_id']}: {s['total']} figures, "
              f"{s['success']} success, {s['fail']} fail")
    print(f"\nTotal figures:        {total_figs}")
    print(f"Total success:        {total_success}")
    print(f"Total failed:         {total_fail}")
    print(f"Multi-page figures:   {total_multi}")
    print(f"Sub-figure figures:   {total_subfig}")
    print(f"Confidence dist:      {dict(global_confidence)}")

    if all_failed:
        print(f"\nFailed figures ({len(all_failed)}):")
        for f in all_failed:
            print(f"  - {f['figure_id']}: {f.get('error', 'unknown')}")

        print(f"\nResults saved to: {OUTPUT_DIR}")

        # Ask to retry
        try:
            answer = input("\nRetry failed figures? (y/n): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = "n"

        if answer == "y":
            print("Re-running pipeline (failed figures only)...")
            # Remove failed figures from done sets so they get re-processed
            for book_id, pdf_path in matched:
                output_file = OUTPUT_DIR / f"{book_id}_metadata.json"
                if output_file.exists():
                    with open(output_file, encoding="utf-8") as fh:
                        existing = json.load(fh)
                    failed_ids = {f["figure_id"] for f in all_failed}
                    # Remove failed entries (shouldn't be there, but just in case)
                    existing = [r for r in existing if r["figure_id"] not in failed_ids]
                    save_results(existing, output_file)

            # Re-run
            for book_id, pdf_path in matched:
                process_book(book_id, pdf_path, client, logger)
    else:
        print(f"\nResults saved to: {OUTPUT_DIR}")

    print("=" * 60)


if __name__ == "__main__":
    main()
