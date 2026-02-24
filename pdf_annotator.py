"""
pdf_annotator.py
=================

This module defines a small command line application that combines
**OpenAI's ChatCompletion API** with **PyMuPDF** (imported as ``fitz``) to
interpret natural language instructions and apply matching annotations to a
PDF document.

The flow of the program is:

1.  Read a PDF into memory.

2.  Accept annotation instructions either as a raw string or from a JSON
    file.  Instructions can describe actions such as highlighting text,
    adding sticky notes and drawing basic shapes.  We avoid hard‑coded
    values whenever possible; page numbers, search terms, colours and
    positions should all come from the instruction data.

3.  Use an OpenAI model to convert the instructions into a structured
    representation (a list of operations).  Each operation contains the
    type of annotation, the target page, the content to search for (if
    applicable) or explicit coordinates.  This separation of concerns
    makes the code easier to test and allows you to swap the LLM for a
    hand‑written parser if preferred.

4.  Apply the structured operations using PyMuPDF.  Highlights are added
    via ``Page.add_highlight_annot`` based on text search results【877690994840660†L45-L72】, while
    sticky notes use ``Page.add_text_annot`` to place a pop‑up icon on the
    page【101826843334830†L139-L150】.  The script also demonstrates how to modify annotation
    properties such as colour and opacity.

This script assumes you have set your OpenAI API key in the environment
variable ``OPENAI_API_KEY``.  If no key is set, the LLM step will be
skipped and the instructions will be treated as already structured JSON.

Usage examples::

    uv run pdf_annotator.py -f input.pdf -i "highlight section about whales"

    python pdf_annotator.py --pdf input.pdf \
        --instructions '{"actions":[{"type":"highlight","page":0,"text":"whale"},{"type":"note","page":1,"text":"Review this section","x":72,"y":72}]}' \
        --output output.pdf

    python pdf_annotator.py input.pdf instructions.json output.pdf

    python pdf_annotator.py --config run.json

The above will highlight the word ``whale`` on the first page of
``input.pdf`` and insert a sticky note on the second page at coordinates
(72,72).  Coordinates in PDF files are given in points (1/72 inch).

"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, cast
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file if present

import fitz  # PyMuPDF

try:
    from openai import BadRequestError, OpenAI  # type: ignore
except ImportError:
    OpenAI = None  # openai might not be installed; the script can still run
    BadRequestError = Exception


###############################################################################
# Data models
###############################################################################

@dataclass
class AnnotationAction:
    """
    A simple data structure describing a single annotation operation.

    Fields:

    * type: Annotation type. Supported values are ``highlight``,
      ``squiggly``, ``underline``, ``strikeout``, ``note`` and ``link``.
    * page: Zero‑based page number where the annotation should be placed.
    * text: For text markup, this is the string to search for; for notes
      it is the note content; for links this is the URI.
    * x, y: Optional coordinates for note annotations.  If not provided,
      the note will default to the top‑left corner of the page.
    * colour: Optional RGB tuple (each component between 0 and 1).  When
      omitted, default colours are used.
    * opacity: Optional float between 0 and 1 controlling annotation
      transparency.
    """

    type: "AnnotationType"
    page: int
    text: str
    x: Optional[float] = None
    y: Optional[float] = None
    colour: Optional[List[float]] = None
    opacity: Optional[float] = None


AnnotationType = Literal[
    "highlight",
    "squiggly",
    "underline",
    "strikeout",
    "note",
    "link",
    "summarize",
    "search",
]


def _parse_annotation_type(value: Any) -> AnnotationType:
    if not isinstance(value, str):
        raise ValueError(f"Annotation type must be a string, got: {type(value).__name__}")
    allowed = {
        "highlight",
        "squiggly",
        "underline",
        "strikeout",
        "note",
        "link",
        "summarize",
        "search",
    }
    if value not in allowed:
        raise ValueError(f"Unknown annotation type: {value}")
    return cast(AnnotationType, value)


###############################################################################
# OpenAI interface
###############################################################################

def ask_openai_for_actions(instructions: str, model: str = "gpt-4") -> List[AnnotationAction]:
    """
    Convert free‑form annotation instructions into structured actions using
    an OpenAI ChatCompletion model.

    The function sends a system prompt explaining the expected JSON schema and
    a user prompt containing the raw instructions.  The assistant is asked to
    return a JSON object with a single key ``actions`` whose value is an
    array of objects matching the AnnotationAction dataclass.

    :param instructions: Natural language description of annotation tasks.
    :param model: Name of the OpenAI model to use.  Defaults to ``gpt-4``.
    :returns: A list of AnnotationAction instances.
    :raises RuntimeError: If the OpenAI API key is not set.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if OpenAI is None or not api_key:
        raise RuntimeError(
            "OpenAI support is unavailable; ensure openai is installed and "
            "OPENAI_API_KEY is defined"
        )
    client = OpenAI(api_key=api_key)

    system_prompt = (
        "You are a helpful assistant that translates PDF annotation "
        "instructions into a JSON object.  The JSON must have an 'actions' "
        "key whose value is a list of objects with the following fields:\n"
        " - type: one of 'highlight', 'squiggly', 'underline', 'strikeout', "
        "'note', 'link', 'summarize', 'search'\n"
        " - page: zero‑based integer page number\n"
        " - text: for text markup this is search text; for notes this is note "
        "contents; for links this is the URI; for summarize this is optional "
        "focus area; for search this is the query to find\n"
        " - x, y: optional numbers specifying position in points (required for "
        "note, optional for link/summarize/search, omitted for text markup)\n"
        " - colour: optional list of three numbers between 0 and 1 "
        "representing RGB (e.g., [1, 1, 0] for yellow)\n"
        " - opacity: optional number between 0 and 1 controlling transparency\n"
        "Return only JSON with these fields and no additional commentary."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": instructions},
    ]
    request_args: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1024,
    }
    try:
        response = client.chat.completions.create(
            **request_args,
            response_format={"type": "json_object"},
        )
    except BadRequestError as e:
        err_msg = str(e)
        if "response_format" not in err_msg or "not supported" not in err_msg:
            raise
        response = client.chat.completions.create(**request_args)
    message_content = response.choices[0].message.content
    if not message_content:
        raise RuntimeError("OpenAI returned an empty response.")
    reply_content = _extract_json_text(message_content)
    try:
        data = json.loads(reply_content)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Failed to decode OpenAI response as JSON: {e}") from e

    actions: List[AnnotationAction] = []
    for item in data.get("actions", []):
        actions.append(
            AnnotationAction(
                type=_parse_annotation_type(item["type"]),
                page=int(item["page"]),
                text=str(item.get("text", "")),
                x=float(item["x"]) if "x" in item and item["x"] is not None else None,
                y=float(item["y"]) if "y" in item and item["y"] is not None else None,
                colour=item.get("colour"),
                opacity=item.get("opacity"),
            )
        )
    return actions


def _extract_json_text(content: Any) -> str:
    """
    Normalize model output into a JSON string.
    """
    if isinstance(content, str):
        candidate = content.strip()
    elif isinstance(content, list):
        chunks: List[str] = []
        for part in content:
            text = getattr(part, "text", None)
            if isinstance(text, str):
                chunks.append(text)
            elif isinstance(part, dict):
                possible_text = part.get("text")
                if isinstance(possible_text, str):
                    chunks.append(possible_text)
        candidate = "".join(chunks).strip()
    else:
        candidate = str(content).strip()

    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    return candidate


###############################################################################
# Annotation functions
###############################################################################

def apply_actions(doc: fitz.Document, actions: Iterable[AnnotationAction], model: str = "gpt-4") -> None:
    """
    Apply a sequence of AnnotationAction objects to a PyMuPDF document.

    This function loops over the provided actions and dispatches to helper
    functions based on the ``type`` field.  Unsupported annotation types
    raise a ValueError.

    :param doc: A PyMuPDF Document.  It must be open for writing.
    :param actions: An iterable of AnnotationAction instances.
    """
    applied_total = 0
    for action in actions:
        page = doc[action.page]
        if action.type == "highlight":
            applied_total += _apply_highlight(page, action)
        elif action.type == "squiggly":
            applied_total += _apply_squiggly(page, action)
        elif action.type == "underline":
            applied_total += _apply_underline(page, action)
        elif action.type == "strikeout":
            applied_total += _apply_strikeout(page, action)
        elif action.type == "note":
            applied_total += _apply_note(page, action)
        elif action.type == "link":
            applied_total += _apply_link(page, action)
        elif action.type == "summarize":
            applied_total += _apply_summarize(page, action, model=model)
        elif action.type == "search":
            applied_total += _apply_search(page, action, model=model)
        else:
            raise ValueError(f"Unknown annotation type: {action.type}")
    if applied_total == 0:
        print(
            "No annotations were applied. This usually means the requested text "
            "was not found on the target pages."
        )


def _apply_highlight(page: fitz.Page, action: AnnotationAction) -> int:
    """
    Highlight all occurrences of ``action.text`` on the specified page.

    PyMuPDF provides the ``Page.search_for`` method to find the positions of
    a word or phrase.  The returned rectangles can be passed directly to
    ``Page.add_highlight_annot`` to create the annotation【877690994840660†L45-L72】.
    Colours and opacity can be customised via ``set_colors`` and ``set_opacity``.
    """
    return _apply_text_markup(page, action, page.add_highlight_annot)


def _apply_squiggly(page: fitz.Page, action: AnnotationAction) -> int:
    return _apply_text_markup(page, action, page.add_squiggly_annot)


def _apply_underline(page: fitz.Page, action: AnnotationAction) -> int:
    return _apply_text_markup(page, action, page.add_underline_annot)


def _apply_strikeout(page: fitz.Page, action: AnnotationAction) -> int:
    return _apply_text_markup(page, action, page.add_strikeout_annot)


def _apply_note(page: fitz.Page, action: AnnotationAction) -> int:
    """
    Insert a sticky note (Text annotation) on the page.

    A Text annotation in PyMuPDF is added via ``Page.add_text_annot`` by
    specifying a ``fitz.Point`` and the note's content【101826843334830†L139-L150】.
    Colours and opacity can be customised similarly to highlights.
    """
    return _insert_note(page, action, action.text, default_x=72.0, default_y=72.0)


def _apply_link(page: fitz.Page, action: AnnotationAction) -> int:
    """
    Insert a URI link annotation.

    The action's text field is treated as the URI. If x/y are provided, a
    default clickable rectangle is created at that point. Otherwise, existing
    occurrences of the URI string are used as clickable regions.
    """
    uri = action.text.strip()
    if not uri:
        raise ValueError("Link annotations require non-empty 'text' as the URI.")
    if action.x is not None and action.y is not None:
        rect = fitz.Rect(action.x, action.y, action.x + 180.0, action.y + 20.0)
        page.insert_link({"kind": fitz.LINK_URI, "from": rect, "uri": uri})
        return 1

    rects = page.search_for(uri)
    for rect in rects:
        page.insert_link({"kind": fitz.LINK_URI, "from": rect, "uri": uri})
    return len(rects)


def _apply_summarize(page: fitz.Page, action: AnnotationAction, model: str) -> int:
    page_text = _extract_page_text(page)
    if not page_text:
        print(f"Skipped summarize on page {action.page + 1}: no readable text on page.")
        return 0
    focus = action.text.strip()
    focus_instruction = (
        f"Focus on this topic if present: {focus!r}."
        if focus
        else "Provide a concise overall summary."
    )
    prompt = (
        "Summarize the following PDF page in 3-5 bullet points. "
        f"{focus_instruction}"
    )
    result = _ask_openai_from_page_text(page_text, prompt, model=model)
    if not result:
        print(f"Skipped summarize on page {action.page + 1}: OpenAI unavailable.")
        return 0
    note_text = f"Summary (page {action.page + 1}):\n{result}"
    return _insert_note(page, action, note_text, default_x=72.0, default_y=72.0)


def _apply_search(page: fitz.Page, action: AnnotationAction, model: str) -> int:
    query = action.text.strip()
    if not query:
        print(f"Skipped search on page {action.page + 1}: empty query.")
        return 0
    page_text = _extract_page_text(page)
    if not page_text:
        print(f"Skipped search on page {action.page + 1}: no readable text on page.")
        return 0
    prompt = (
        "Find information related to the query in the page text. "
        "Return a short answer and quote the most relevant sentence if found. "
        "If not found, state clearly that it was not found on this page.\n"
        f"Query: {query}"
    )
    result = _ask_openai_from_page_text(page_text, prompt, model=model)
    if not result:
        print(f"Skipped search on page {action.page + 1}: OpenAI unavailable.")
        return 0
    note_text = f"Search result (page {action.page + 1}):\nQuery: {query}\n{result}"
    return _insert_note(page, action, note_text, default_x=72.0, default_y=110.0)


def _insert_note(
    page: fitz.Page,
    action: AnnotationAction,
    note_text: str,
    default_x: float,
    default_y: float,
) -> int:
    x = action.x if action.x is not None else default_x
    y = action.y if action.y is not None else default_y
    point = fitz.Point(x, y)
    annot = page.add_text_annot(point, note_text)
    if action.colour:
        annot.set_colors(stroke=tuple(action.colour), fill=tuple(action.colour))
    if action.opacity is not None:
        annot.set_opacity(action.opacity)
    annot.update()
    return 1


def _extract_page_text(page: fitz.Page, max_chars: int = 12000) -> str:
    text = page.get_text("text").strip()
    if len(text) > max_chars:
        return text[:max_chars]
    return text


def _ask_openai_from_page_text(page_text: str, task_prompt: str, model: str) -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if OpenAI is None or not api_key:
        return None

    client = OpenAI(api_key=api_key)
    messages = [
        {"role": "system", "content": "You are a precise assistant for analyzing PDF page text."},
        {"role": "user", "content": f"{task_prompt}\n\nPage text:\n{page_text}"},
    ]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=700,
    )
    message_content = response.choices[0].message.content
    if not message_content:
        return None
    return _extract_json_text(message_content).strip()


def _apply_text_markup(
    page: fitz.Page,
    action: AnnotationAction,
    add_annot: Any,
) -> int:
    """
    Apply a text markup annotation to all matches of action.text on a page.
    """
    rects = page.search_for(action.text)
    if not rects:
        if _is_generic_text_request(action.text):
            fallback_rect = _first_line_rect(page)
            if fallback_rect is not None:
                rects = [fallback_rect]
            else:
                print(f"No searchable text found on page {action.page + 1}.")
                return 0
        else:
            print(
                f"Skipped {action.type} on page {action.page + 1}: "
                f"text not found -> {action.text!r}"
            )
            return 0
    annot = add_annot(rects)
    if action.colour:
        annot.set_colors(stroke=tuple(action.colour))
    if action.opacity is not None:
        annot.set_opacity(action.opacity)
    annot.update()
    return len(rects)


def _is_generic_text_request(text: str) -> bool:
    normalized = " ".join(text.lower().split())
    return normalized in {"some text", "text", "any text", "sample text"}


def _first_line_rect(page: fitz.Page) -> Optional[fitz.Rect]:
    words = page.get_text("words")
    if not words:
        return None

    words_sorted = sorted(words, key=lambda w: (w[1], w[0]))
    first = words_sorted[0]
    block_no = first[5]
    line_no = first[6]
    line_words = [w for w in words_sorted if w[5] == block_no and w[6] == line_no]
    if not line_words:
        line_words = [first]

    selected = line_words[: min(5, len(line_words))]
    x0 = min(w[0] for w in selected)
    y0 = min(w[1] for w in selected)
    x1 = max(w[2] for w in selected)
    y1 = max(w[3] for w in selected)
    return fitz.Rect(x0, y0, x1, y1)


###############################################################################
# Utilities
###############################################################################

def parse_actions_from_json(data: str | Dict[str, Any]) -> List[AnnotationAction]:
    """
    Parse a JSON string or dictionary into a list of AnnotationAction objects.

    :param data: Either a JSON string or a Python dictionary representing the
      structured actions.  The outermost object must contain an ``actions`` key.
    :returns: A list of AnnotationAction instances.
    """
    if isinstance(data, str):
        obj = json.loads(data)
    else:
        obj = data
    actions: List[AnnotationAction] = []
    for item in obj.get("actions", []):
        actions.append(
            AnnotationAction(
                type=_parse_annotation_type(item["type"]),
                page=int(item["page"]),
                text=str(item.get("text", "")),
                x=float(item["x"]) if "x" in item and item["x"] is not None else None,
                y=float(item["y"]) if "y" in item and item["y"] is not None else None,
                colour=item.get("colour"),
                opacity=item.get("opacity"),
            )
        )
    return actions


def load_instructions(source: str) -> str:
    """
    Load raw instructions from a file or return the string unchanged.

    If ``source`` points to an existing file path, the contents of the file
    will be read and returned.  Otherwise the input is assumed to be the
    instruction string itself.
    """
    if os.path.exists(source):
        with open(source, "r", encoding="utf-8") as f:
            return f.read()
    return source


def annotate_pdf(pdf_path: str, instructions_source: str, output_path: str, model: str = "gpt-4") -> None:
    """
    Annotate a PDF from either raw instructions or an instructions file.
    """
    raw_instructions = load_instructions(instructions_source)
    actions: List[AnnotationAction]
    try:
        parsed = json.loads(raw_instructions)
        actions = parse_actions_from_json(parsed)
    except json.JSONDecodeError:
        actions = ask_openai_for_actions(raw_instructions, model=model)

    doc = fitz.open(pdf_path)
    apply_actions(doc, actions, model=model)
    doc.save(output_path, deflate=True)
    doc.close()


def _load_run_config(path: str) -> Dict[str, Any]:
    """
    Load a run configuration file (JSON) with keys:
    pdf, instructions, output, optional model.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a JSON object.")
    return data


###############################################################################
# Main entry point
###############################################################################

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Annotate a PDF using natural language instructions and PyMuPDF.  "
            "Instructions can be plain text (processed by OpenAI) or a JSON "
            "object conforming to the expected schema."
        )
    )
    parser.add_argument("pdf_pos", nargs="?", help="Input PDF filename (positional)")
    parser.add_argument(
        "instructions_pos",
        nargs="?",
        help="Instructions string or file path (positional)",
    )
    parser.add_argument("output_pos", nargs="?", help="Output PDF filename (positional)")
    parser.add_argument("-f", "--file", "--pdf", dest="pdf", help="Input PDF filename")
    parser.add_argument(
        "-i",
        "--instructions",
        help=(
            "Either a raw instruction string or a path to a file containing "
            "the instructions (text or JSON)"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output filename for the annotated PDF",
    )
    parser.add_argument(
        "--config",
        help="Path to JSON config file with keys: pdf, instructions, output, optional model",
    )
    parser.add_argument(
        "--model",
        default="gpt-4",
        help=(
            "Name of the OpenAI model to use.  Ignored if instructions are "
            "already in JSON format or OpenAI is unavailable."
        ),
    )
    args = parser.parse_args()

    pdf = args.pdf or args.pdf_pos
    instructions = args.instructions or args.instructions_pos
    output = args.output or args.output_pos
    model = args.model

    if args.config:
        config = _load_run_config(args.config)
        if "pdf" in config and config["pdf"] is not None:
            pdf = str(config["pdf"])
        if "instructions" in config and config["instructions"] is not None:
            instructions = str(config["instructions"])
        if "output" in config and config["output"] is not None:
            output = str(config["output"])
        if "model" in config and config["model"] is not None:
            model = str(config["model"])

    if not output and pdf:
        pdf_path = Path(pdf)
        output = str(pdf_path.with_name(f"{pdf_path.stem}_annotated{pdf_path.suffix or '.pdf'}"))

    if not pdf or not instructions or not output:
        parser.error(
            "Missing required inputs. Provide either:\n"
            "  1) positional args: pdf instructions [output]\n"
            "  2) flags: -f/--file -i/--instructions [-o/--output]\n"
            "  3) --config run.json"
        )

    annotate_pdf(pdf_path=pdf, instructions_source=instructions, output_path=output, model=model)
    print(f"Annotated PDF saved to {output}")


if __name__ == "__main__":
    main()
