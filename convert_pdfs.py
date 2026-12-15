#!/usr/bin/env python3
"""Convierte PDFs a Markdown limpio para LLM / RAG / NotebookLM usando LlamaParse v2."""

from __future__ import annotations

import argparse
import asyncio
import html
import os
import re
import shutil
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from llama_cloud import AsyncLlamaCloud

DEFAULT_INPUT = Path("input")
DEFAULT_OUTPUT = Path("output")
DEFAULT_IMAGES_DIR = "images"
DEFAULT_CONSOLIDATED_NAME = "_consolidado.md"
DEFAULT_TIER = "agentic"
DEFAULT_CONCURRENCY = 3
DEFAULT_RETRIES = 3

DEFAULT_CUSTOM_PROMPT = (
    "El documento puede estar en español u otros idiomas. "
    "Generá Markdown limpio, fiel y bien estructurado para consumo por LLM/RAG y lectura directa: "
    "preservá la jerarquía de títulos, subtítulos, listas anidadas, citas y tablas. "
    "REGLAS ESTRICTAS: "
    "1) NO uses bloques mermaid, HTML ni diagramas ASCII; representá diagramas jerárquicos, "
    "organigramas, cuadros sinópticos o líneas de tiempo usando listas anidadas o tablas Markdown estándar "
    "acompañadas de una descripción clara en el idioma del documento. "
    "2) NO incluyas ni describas logos repetidos, encabezados/pies de página, números de página "
    "ni ilustraciones puramente decorativas. "
    "3) Para mapas, gráficos, esquemas o imágenes con contenido informativo relevante, "
    "redactá una descripción detallada (incluyendo etiquetas, regiones, fechas o textos visibles importantes). "
    "4) No mezcles texto narrativo o listas fuera de una tabla dentro de las celdas de una tabla, "
    "y no agregues meta-comentarios explicando correcciones de formato. "
    "5) En tablas con título general o encabezado superior combinado, colocá ese título arriba de la tabla "
    "(no lo repitas en cada columna) y alineá cada encabezado con su columna correspondiente sin crear columnas vacías."
)

DECORATIVE_TEXT_RE = re.compile(
    r"(?:"
    r"\blogos?\b"
    r"|\b(?:ilustración|imagen|diseño|gráfico|adorno|elemento|figura)\s+decorativ[oa]s?\b"
    r"|\blíneas?\s+curvas?\s+(?:grises|decorativas?)\b"
    r"|\bdecorative\b"
    r"|\bcurved\s+line\s+graphic\b"
    r")",
    re.IGNORECASE,
)

DECORATIVE_STANDALONE_LINE_RE = re.compile(
    r"^(?:"
    r"logo(?:\s+del?)?\s+.*"
    r"|(?:ilustración|imagen|diseño|gráfico|adorno)\s+decorativ[oa]\b.*"
    r"|decorative\b.*"
    r")$",
    re.IGNORECASE,
)

MD_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)")
EMPTY_CODE_FENCE_RE = re.compile(r"(?m)^```[^\n]*\n\s*```\s*$")
EMPTY_TABLE_RE = re.compile(
    r"(?m)^\|[^\n]+\|\n\|(?:\s*:?-+:?\s*\|)+\s*(?=\n\s*\n|\Z)"
)
NUMERIC_HTML_ENTITY_RE = re.compile(r"&#(?:x[0-9a-fA-F]+|\d+);")
ORPHAN_WORD_BULLET_RE = re.compile(r"(?m)^[ \t]*o[ \t]*$")
DOUBLE_DASH_BULLET_RE = re.compile(r"(?m)^[ \t]*(?:--|-[ \t]+-)[ \t]+")
SPLIT_BULLET_RE = re.compile(
    r"(?m)^([ \t]*[-*])[ \t]*\n\n(?=[A-ZÁÉÍÓÚÜÑa-záéíóúüñ0-9“\"(])"
)
ESCAPED_BULLET_RE = re.compile(r"(?m)^([ \t]*)\\\*[ \t]+")
ESCAPED_UNDERLINE_RE = re.compile(r"\\_\\_([^_\n]+?)\\_\\_")
LEADING_TABS_RE = re.compile(r"(?m)^(\t+)")
ROMAN_SECTION_RE = re.compile(
    r"(?m)^(?:#{1,3}[ \t]+|\*\*)((?:I|II|III|IV|V|VI|VII|VIII|IX|X)\.[ \t]+[^*\n]+?)(?:\*\*)?[ \t]*$"
)
TABLE_SEP_RE = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+\s*$")
BROKEN_BOLD_ITALIC_RE = re.compile(r"\*\*\*([^*\n]+?)\*\*\\\*")
TRAILING_CONNECTOR_RE = re.compile(
    r"\b(?:de|del|la|el|los|las|en|con|por|para|que|y|e|o|u|a|al|un|una|su|sus|"
    r"entre|sobre|hacia|desde|hasta|según|como|Antiguo|Nuevo)$"
)
SENTENCE_END_CHARS = (".", ":", ";", "!", "?", "»", "”", '"', ")", "]", "|", "`", "-")


@dataclass
class FileResult:
    pdf_path: Path
    md_path: Path
    status: str  # "ok" | "skipped" | "error"
    pages: int = 0
    failed_pages: int = 0
    images_saved: int = 0
    elapsed_s: float = 0.0
    error: str | None = None


def natural_sort_key(path: Path) -> list[int | str]:
    """Ordenamiento natural para que 'Clase 2' aparezca antes que 'Clase 10'."""
    parts = re.split(r"(\d+)", path.stem.casefold())
    return [int(p) if p.isdigit() else p for p in parts]


def slugify(text: str) -> str:
    """Genera un nombre de carpeta ASCII limpio sin espacios ni tildes para rutas de imágenes."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_text).strip("-").lower()
    return slug or "documento"


def load_api_key() -> str:
    """Carga la API key desde .env o variables de entorno."""
    load_dotenv(Path(__file__).resolve().parent / ".env")
    load_dotenv()

    api_key = (
        os.getenv("LLAMA_CLOUD_API_KEY")
        or os.getenv("API_KEY_LLAMAINDER")
        or ""
    ).strip()

    if not api_key:
        raise RuntimeError(
            "No se encontró la API key de LlamaCloud. "
            "Definí LLAMA_CLOUD_API_KEY (o API_KEY_LLAMAINDER) en .env."
        )
    return api_key


def _is_decorative_image(alt_text: str) -> bool:
    """Detecta si el texto alternativo de una imagen corresponde a un logo o adorno."""
    cleaned = alt_text.strip()
    if not cleaned:
        return False
    return bool(DECORATIVE_TEXT_RE.search(cleaned))


def _strip_decorative_lines(page_text: str) -> str:
    """Elimina líneas sueltas de logos o ilustraciones puramente decorativas."""
    lines = page_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept: list[str] = []
    for line in lines:
        stripped = line.strip()
        if DECORATIVE_STANDALONE_LINE_RE.match(stripped):
            continue
        img_match = MD_IMAGE_RE.fullmatch(stripped)
        if img_match and _is_decorative_image(img_match.group("alt")):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _should_join_across_page(prev_page: str, next_page: str) -> bool:
    """Detecta si un párrafo se cortó en medio de una oración al cambiar de página."""
    prev_last_line = prev_page.rstrip().splitlines()[-1].rstrip()
    next_first_line = next_page.lstrip().splitlines()[0].lstrip()

    if not prev_last_line or not next_first_line:
        return False
    if prev_last_line.startswith(("#", "|", "```", ">", "![")):
        return False
    if next_first_line.startswith(("#", "|", "```", ">", "*", "-", "+", "![")):
        return False
    if re.match(r"^(?:\d+[.\-]|[a-z]\.)\s", next_first_line):
        return False
    if prev_last_line.endswith(SENTENCE_END_CHARS):
        return False

    first_char = next_first_line[0]
    if first_char.islower() or first_char in (",", ";", "."):
        return True
    return len(prev_last_line) > 35 and bool(TRAILING_CONNECTOR_RE.search(prev_last_line))


def _clean_table_cell(cell: str) -> str:
    """Limpia viñetas pegadas (*Texto) y escapes rotos dentro de una celda Markdown."""
    cell = BROKEN_BOLD_ITALIC_RE.sub(r"**\1**", cell)
    segments = cell.split("<br/>")
    cleaned_segments: list[str] = []

    for seg in segments:
        s = seg.strip()
        if not s:
            cleaned_segments.append("")
            continue
        if s.startswith(r"\*"):
            s = "• " + s[2:].lstrip()
        elif (
            s.startswith("*")
            and not s.startswith("**")
            and not s.endswith("*")
            and s.count("*") % 2 == 1
        ):
            s = "• " + s[1:].lstrip()
        elif re.match(r"^-[A-ZÁÉÍÓÚÜÑ0-9“\"]", s):
            s = "– " + s[1:].lstrip()
        cleaned_segments.append(s)

    return "<br/>".join(cleaned_segments)


def _format_table_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _normalize_tables(text: str) -> str:
    """Limpia celdas de tabla y extrae títulos repetidos en todas las columnas del encabezado."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0

    while i < len(lines):
        if (
            i + 1 < len(lines)
            and lines[i].startswith("|")
            and lines[i].endswith("|")
            and TABLE_SEP_RE.match(lines[i + 1])
        ):
            table_block: list[str] = []
            while i < len(lines) and lines[i].startswith("|") and lines[i].endswith("|"):
                table_block.append(lines[i])
                i += 1

            header_cells = [c.strip() for c in table_block[0].strip("|").split("|")]
            sep_line = table_block[1]
            data_rows = table_block[2:]

            # Extraer prefijos idénticos repetidos en todas las columnas no vacías del encabezado
            hoisted: list[str] = []
            non_empty_indices = [idx for idx, c in enumerate(header_cells) if c]
            if len(non_empty_indices) >= 2:
                while True:
                    parts_list = [header_cells[idx].split("<br/>") for idx in non_empty_indices]
                    if all(len(parts) >= 2 for parts in parts_list):
                        first_parts = {parts[0].strip() for parts in parts_list}
                        if len(first_parts) == 1:
                            prefix = next(iter(first_parts))
                            if prefix:
                                hoisted.append(prefix)
                                for idx in non_empty_indices:
                                    header_cells[idx] = "<br/>".join(
                                        p.strip() for p in header_cells[idx].split("<br/>")[1:]
                                    )
                                continue
                    break

            if hoisted:
                title_text = " — ".join(hoisted)
                prev_non_empty = next((ln.strip() for ln in reversed(out) if ln.strip()), "")
                norm_prev = re.sub(r"^[#*\s]+|[*:\s]+$", "", prev_non_empty).casefold()
                if norm_prev != title_text.casefold():
                    if out and out[-1].strip():
                        out.append("")
                    out.append(f"### {title_text}")
                    out.append("")

            cleaned_header = [_clean_table_cell(c) for c in header_cells]
            out.append(_format_table_row(cleaned_header))
            out.append(sep_line)
            for row in data_rows:
                row_cells = [_clean_table_cell(c.strip()) for c in row.strip("|").split("|")]
                out.append(_format_table_row(row_cells))
        else:
            out.append(lines[i])
            i += 1

    return "\n".join(out)


def _dedupe_consecutive_headings(text: str) -> str:
    """Colapsa títulos consecutivos idénticos (ej. **TÍTULO** seguido de ### TÍTULO)."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0

    def _is_heading_or_bold_title(line: str) -> bool:
        s = line.strip()
        if not s:
            return False
        if s.startswith("#"):
            return True
        return bool(re.fullmatch(r"\*\*[^*\n]+\*\*", s))

    def _norm(line: str) -> str:
        return re.sub(r"^[#*\s]+|[*:\s]+$", "", line.strip()).casefold()

    while i < len(lines):
        if (
            i + 2 < len(lines)
            and lines[i + 1].strip() == ""
            and _is_heading_or_bold_title(lines[i])
            and _is_heading_or_bold_title(lines[i + 2])
            and len(_norm(lines[i])) > 3
            and _norm(lines[i]) == _norm(lines[i + 2])
        ):
            first, second = lines[i].strip(), lines[i + 2].strip()
            # Preferir el encabezado Markdown (#) sobre negrita, o el de mayor jerarquía
            if first.startswith("#") and second.startswith("#"):
                first_lvl = len(first) - len(first.lstrip("#"))
                second_lvl = len(second) - len(second.lstrip("#"))
                chosen = first if first_lvl <= second_lvl else second
            elif second.startswith("#"):
                chosen = second
            else:
                chosen = first
            out.append(chosen)
            i += 3
        else:
            out.append(lines[i])
            i += 1

    return "\n".join(out)


def _join_broken_connector_paragraphs(text: str) -> str:
    """Une párrafos partidos entre páginas cuando la línea termina en un conector."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0

    while i < len(lines):
        if (
            i + 2 < len(lines)
            and lines[i].strip()
            and lines[i + 1].strip() == ""
            and lines[i + 2].strip()
        ):
            cur = lines[i].rstrip()
            nxt = lines[i + 2].lstrip()
            if (
                len(cur) > 40
                and not cur.startswith(("#", "|", "```", ">", "!["))
                and not nxt.startswith(("#", "|", "```", ">", "![", "*", "-", "+"))
                and not re.match(r"^(?:\d+[.\-]|[a-z]\.)\s", nxt)
                and TRAILING_CONNECTOR_RE.search(cur)
            ):
                out.append(f"{cur} {nxt}")
                i += 3
                continue
        out.append(lines[i])
        i += 1

    return "\n".join(out)


def _normalize_document_headings(body: str, title: str) -> str:
    """Garantiza un único H1 uniforme (# <title>) al inicio y secciones romanas en ##."""
    # Normalizar secciones romanas (I., II., ..., X.) a ##
    body = ROMAN_SECTION_RE.sub(r"## \1", body)

    lines = body.split("\n")
    title_norm = title.strip().casefold()

    # Si ya empieza con # <title>, quitarlo temporalmente para degradar el resto de H1 a H2
    if lines and lines[0].strip().startswith("# "):
        first_h1 = lines[0].strip()[2:].strip()
        if first_h1.casefold() == title_norm:
            lines = lines[1:]

    demoted: list[str] = []
    for line in lines:
        if line.startswith("# "):
            demoted.append("## " + line[2:])
        else:
            demoted.append(line)

    rebuilt = "\n".join(demoted).strip()
    rebuilt = _dedupe_consecutive_headings(rebuilt)
    return f"# {title}\n\n{rebuilt}" if rebuilt else f"# {title}"


def postprocess_markdown_text(body: str, title: str | None = None) -> str:
    """Normaliza entidades HTML, viñetas, tabs, tablas, cortes de párrafo y jerarquía de títulos."""
    body = EMPTY_CODE_FENCE_RE.sub("", body)
    body = EMPTY_TABLE_RE.sub("", body)
    body = NUMERIC_HTML_ENTITY_RE.sub(lambda m: html.unescape(m.group(0)), body)
    body = LEADING_TABS_RE.sub(lambda m: "  " * len(m.group(1)), body)
    body = ORPHAN_WORD_BULLET_RE.sub("", body)
    body = DOUBLE_DASH_BULLET_RE.sub("  - ", body)
    body = SPLIT_BULLET_RE.sub(r"\1 ", body)
    body = ESCAPED_BULLET_RE.sub(r"\1* ", body)
    body = ESCAPED_UNDERLINE_RE.sub(r"**\1**", body)
    body = _normalize_tables(body)
    body = _join_broken_connector_paragraphs(body)
    body = _dedupe_consecutive_headings(body)

    if title:
        body = _normalize_document_headings(body, title=title)

    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body


def clean_markdown(pages_markdown: list[str], title: str) -> str:
    """Limpia y ensambla el Markdown de un documento sin encabezados repetidos ni frontmatter."""
    cleaned_pages = [
        cleaned
        for page in pages_markdown
        if page and (cleaned := _strip_decorative_lines(page))
    ]

    merged_chunks: list[str] = []
    for page in cleaned_pages:
        if merged_chunks and _should_join_across_page(merged_chunks[-1], page):
            merged_chunks[-1] = f"{merged_chunks[-1].rstrip()} {page.lstrip()}"
        else:
            merged_chunks.append(page)

    body = postprocess_markdown_text("\n\n".join(merged_chunks), title=title)
    return body + "\n"


async def download_and_link_images(
    markdown: str,
    images_metadata: Any,
    *,
    output_dir: Path,
    images_dir_name: str,
    doc_slug: str,
    http_client: httpx.AsyncClient,
    force: bool,
) -> tuple[str, int]:
    """Descarga las imágenes referenciadas en el Markdown y reescribe los enlaces locales."""
    if not images_metadata or not getattr(images_metadata, "images", None):
        return markdown, 0

    meta_by_name: dict[str, Any] = {}
    for img in images_metadata.images:
        filename = getattr(img, "filename", None)
        if filename:
            meta_by_name[filename] = img
            meta_by_name[Path(filename).name] = img

    doc_images_dir = output_dir / images_dir_name / doc_slug
    if force and doc_images_dir.exists():
        shutil.rmtree(doc_images_dir)

    referenced_names: list[str] = []
    for match in MD_IMAGE_RE.finditer(markdown):
        if _is_decorative_image(match.group("alt")):
            continue
        src = match.group("src").strip()
        src_name = Path(src).name
        if src in meta_by_name:
            referenced_names.append(src)
        elif src_name in meta_by_name:
            referenced_names.append(src_name)

    unique_to_download: dict[str, Any] = {}
    for name in referenced_names:
        img_meta = meta_by_name[name]
        canonical = Path(getattr(img_meta, "filename", name)).name
        unique_to_download[canonical] = img_meta

    downloaded_files: set[str] = set()
    if unique_to_download:
        doc_images_dir.mkdir(parents=True, exist_ok=True)

        async def _download_one(filename: str, img_meta: Any) -> bool:
            url = getattr(img_meta, "presigned_url", None)
            if not url:
                return False
            dest = doc_images_dir / filename
            try:
                resp = await http_client.get(url, follow_redirects=True)
                resp.raise_for_status()
                tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
                tmp_dest.write_bytes(resp.content)
                tmp_dest.replace(dest)
                return True
            except Exception as exc:  # noqa: BLE001
                print(
                    f"  [WARN] No se pudo descargar imagen {filename}: {exc}",
                    file=sys.stderr,
                )
                return False

        results = await asyncio.gather(
            *(_download_one(fname, meta) for fname, meta in unique_to_download.items())
        )
        for fname, ok in zip(unique_to_download.keys(), results):
            if ok:
                downloaded_files.add(fname)

    def _replace_image(match: re.Match[str]) -> str:
        alt = match.group("alt").strip()
        if _is_decorative_image(alt):
            return ""
        src = match.group("src").strip()
        src_name = Path(src).name

        img_meta = meta_by_name.get(src) or meta_by_name.get(src_name)
        canonical = Path(getattr(img_meta, "filename", src_name)).name if img_meta else src_name

        if canonical in downloaded_files:
            rel_path = f"{images_dir_name}/{doc_slug}/{canonical}"
            has_useful_alt = bool(alt) and alt != canonical and alt != src
            if has_useful_alt:
                return f"![{alt}]({rel_path})\n\n> **[Imagen]:** {alt}"
            return f"![Imagen {canonical}]({rel_path})"

        if alt and alt != src and alt != src_name:
            return f"> **[Imagen]:** {alt}"
        return ""

    rewritten = MD_IMAGE_RE.sub(_replace_image, markdown)
    rewritten = re.sub(r"\n{3,}", "\n\n", rewritten).strip() + "\n"
    return rewritten, len(downloaded_files)


def discover_pdfs(
    input_path: Path,
    only: list[str] | None = None,
    limit: int | None = None,
) -> list[Path]:
    """Encuentra PDFs en orden natural, aceptando un archivo o una carpeta."""
    if not input_path.exists():
        raise FileNotFoundError(f"La ruta de entrada no existe: {input_path}")

    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"El archivo indicado no es un PDF: {input_path}")
        pdfs = [input_path]
    else:
        pdfs = sorted(
            (p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
            key=natural_sort_key,
        )

    if only:
        needles = [term.casefold() for term in only]
        pdfs = [p for p in pdfs if any(needle in p.name.casefold() for needle in needles)]

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit debe ser mayor o igual a 1.")
        pdfs = pdfs[:limit]

    return pdfs


async def parse_single_pdf(
    client: AsyncLlamaCloud,
    http_client: httpx.AsyncClient,
    pdf_path: Path,
    md_path: Path,
    *,
    tier: str,
    custom_prompt: str,
    save_images: bool,
    images_dir_name: str,
    force: bool,
    disable_cache: bool,
    retries: int,
    semaphore: asyncio.Semaphore,
) -> FileResult:
    """Convierte un PDF a Markdown usando LlamaParse v2 con reintentos y escritura atómica."""
    if md_path.exists() and not force:
        print(f"[SKIP]  {pdf_path.name} -> ya existe {md_path.name}")
        return FileResult(pdf_path=pdf_path, md_path=md_path, status="skipped")

    async with semaphore:
        start = time.monotonic()
        last_error: Exception | None = None

        for attempt in range(1, retries + 1):
            try:
                print(f"[START] {pdf_path.name} (tier={tier}, intento {attempt}/{retries})")

                expand = ["markdown", "images_content_metadata"] if save_images else ["markdown"]
                output_options: dict[str, Any] = {
                    "markdown": {
                        "inline_images": save_images,
                        "tables": {
                            "output_tables_as_markdown": True,
                            "merge_continued_tables": False,
                        },
                    },
                }
                if save_images:
                    output_options["images_to_save"] = ["embedded", "layout"]

                parse_kwargs: dict[str, Any] = {
                    "upload_file": pdf_path,
                    "tier": tier,
                    "version": "latest",
                    "expand": expand,
                    "processing_options": {
                        "ocr_parameters": {
                            "languages": ["es", "en"],
                        },
                    },
                    "output_options": output_options,
                }

                if disable_cache:
                    parse_kwargs["disable_cache"] = True

                if tier in ("agentic", "agentic_plus") and custom_prompt:
                    parse_kwargs["agentic_options"] = {
                        "custom_prompt": custom_prompt,
                    }

                result = await client.parsing.parse(**parse_kwargs)

                if not result.markdown or not result.markdown.pages:
                    raise RuntimeError("LlamaParse devolvió una respuesta sin páginas Markdown.")

                pages_md: list[str] = []
                failed_pages = 0
                for page in result.markdown.pages:
                    if getattr(page, "success", False):
                        pages_md.append(getattr(page, "markdown", ""))
                    else:
                        failed_pages += 1
                        page_num = getattr(page, "page_number", "?")
                        page_err = getattr(page, "error", "error desconocido")
                        print(
                            f"  [WARN] {pdf_path.name} pág. {page_num} falló: {page_err}",
                            file=sys.stderr,
                        )

                if not pages_md:
                    raise RuntimeError("Ninguna página pudo convertirse a Markdown.")

                content = clean_markdown(pages_md, title=pdf_path.stem)

                images_saved = 0
                if save_images:
                    content, images_saved = await download_and_link_images(
                        content,
                        result.images_content_metadata,
                        output_dir=md_path.parent,
                        images_dir_name=images_dir_name,
                        doc_slug=slugify(pdf_path.stem),
                        http_client=http_client,
                        force=force,
                    )

                md_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = md_path.with_suffix(".md.tmp")
                tmp_path.write_text(content, encoding="utf-8")
                tmp_path.replace(md_path)

                elapsed = time.monotonic() - start
                total_pages = len(result.markdown.pages)
                img_note = f", {images_saved} imgs" if save_images else ""
                print(
                    f"[OK]    {pdf_path.name} -> {md_path.name} "
                    f"({total_pages} págs{img_note}, {elapsed:.1f}s)"
                )
                return FileResult(
                    pdf_path=pdf_path,
                    md_path=md_path,
                    status="ok",
                    pages=total_pages,
                    failed_pages=failed_pages,
                    images_saved=images_saved,
                    elapsed_s=elapsed,
                )

            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < retries:
                    wait_s = min(2 ** attempt, 30)
                    print(
                        f"[RETRY] {pdf_path.name} falló ({type(exc).__name__}: {exc}). "
                        f"Reintentando en {wait_s}s...",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(wait_s)

        elapsed = time.monotonic() - start
        err_msg = f"{type(last_error).__name__}: {last_error}" if last_error else "Error desconocido"
        print(f"[ERROR] {pdf_path.name} falló tras {retries} intentos: {err_msg}", file=sys.stderr)
        return FileResult(
            pdf_path=pdf_path,
            md_path=md_path,
            status="error",
            elapsed_s=elapsed,
            error=err_msg,
        )


def postprocess_existing_markdown(output_dir: Path, consolidated_name: str) -> int:
    """Reaplica las reglas de limpieza y normalización sobre los .md ya generados sin llamar a la API."""
    if not output_dir.exists():
        return 0

    updated = 0
    md_files = sorted(
        (
            p
            for p in output_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".md"
            and p.name != consolidated_name
        ),
        key=natural_sort_key,
    )
    for md_file in md_files:
        original = md_file.read_text(encoding="utf-8")
        cleaned = postprocess_markdown_text(original, title=md_file.stem) + "\n"
        if cleaned != original:
            tmp_path = md_file.with_suffix(".md.tmp")
            tmp_path.write_text(cleaned, encoding="utf-8")
            tmp_path.replace(md_file)
            updated += 1
    return updated


def build_consolidated_markdown(output_dir: Path, consolidated_name: str) -> tuple[Path, int] | None:
    """Une todos los .md individuales de output_dir en orden natural."""
    if not output_dir.exists():
        return None

    consolidated_path = output_dir / consolidated_name
    md_files = sorted(
        (
            p
            for p in output_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() == ".md"
            and p.name != consolidated_name
        ),
        key=natural_sort_key,
    )

    if not md_files:
        return None

    sections: list[str] = []
    for md_file in md_files:
        text = md_file.read_text(encoding="utf-8").strip()
        if text:
            sections.append(text)

    combined = "\n\n---\n\n".join(sections) + "\n"
    tmp_path = consolidated_path.with_suffix(".md.tmp")
    tmp_path.write_text(combined, encoding="utf-8")
    tmp_path.replace(consolidated_path)
    return consolidated_path, len(md_files)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convierte PDFs a Markdown limpio usando LlamaParse v2 (LlamaCloud)."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Carpeta con PDFs o archivo PDF individual (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Carpeta de salida para los archivos .md (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--tier",
        choices=("fast", "cost_effective", "agentic", "agentic_plus"),
        default=DEFAULT_TIER,
        help=f"Tier de LlamaParse v2 (default: {DEFAULT_TIER})",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_CUSTOM_PROMPT,
        help="Prompt personalizado para tiers agentic/agentic_plus (sobrescribe el prompt por defecto).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Cantidad máxima de PDFs en paralelo (default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help=f"Reintentos por archivo ante errores transitorios (default: {DEFAULT_RETRIES})",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Procesar solo PDFs cuyo nombre contenga alguno de estos textos (ej. --only 'Clase 2' 'Clase 11').",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Procesar solo los primeros N PDFs (en orden natural).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reconvertir incluso si ya existe el .md en la carpeta de salida.",
    )
    parser.add_argument(
        "--disable-cache",
        action="store_true",
        help="Desactivar caché de LlamaCloud y forzar un parseo nuevo.",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=DEFAULT_IMAGES_DIR,
        help=f"Subcarpeta dentro de --output para guardar imágenes (default: {DEFAULT_IMAGES_DIR})",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="No descargar archivos de imagen (dejar solo descripciones en texto).",
    )
    parser.add_argument(
        "--consolidated-name",
        type=str,
        default=DEFAULT_CONSOLIDATED_NAME,
        help=f"Nombre del archivo consolidado dentro de --output (default: {DEFAULT_CONSOLIDATED_NAME})",
    )
    parser.add_argument(
        "--no-consolidate",
        action="store_true",
        help="No generar el archivo Markdown consolidado.",
    )
    parser.add_argument(
        "--postprocess-only",
        action="store_true",
        help="Solo reaplicar limpieza sobre los .md ya existentes en --output y regenerar el consolidado (sin llamar a la API).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Mostrar qué archivos se procesarían u omitirían sin llamar a la API.",
    )
    return parser.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    if args.concurrency < 1:
        raise ValueError("--concurrency debe ser mayor o igual a 1.")
    if args.retries < 1:
        raise ValueError("--retries debe ser mayor o igual a 1.")

    if args.postprocess_only:
        updated = postprocess_existing_markdown(args.output, args.consolidated_name)
        print(f"Post-procesamiento aplicado: {updated} archivo(s) actualizado(s) en {args.output}")
        if not args.no_consolidate:
            consolidated = build_consolidated_markdown(args.output, args.consolidated_name)
            if consolidated:
                consolidated_path, doc_count = consolidated
                print(f"Consolidado generado: {consolidated_path} ({doc_count} documento(s))")
        return 0

    pdfs = discover_pdfs(args.input, only=args.only, limit=args.limit)
    if not pdfs:
        print(f"No se encontraron archivos PDF en {args.input}.")
        return 1

    save_images = not args.no_images
    print(
        f"Encontrados {len(pdfs)} PDF(s) | tier={args.tier} | "
        f"concurrencia={args.concurrency} | imágenes={'sí' if save_images else 'no'} | "
        f"caché={'desactivada' if args.disable_cache else 'activada'} | salida={args.output}"
    )

    if args.dry_run:
        for pdf in pdfs:
            md_path = args.output / f"{pdf.stem}.md"
            action = "CONVERTIR" if (args.force or not md_path.exists()) else "OMITIR (ya existe)"
            print(f"  - [{action}] {pdf.name} -> {md_path}")
        return 0

    api_key = load_api_key()
    semaphore = asyncio.Semaphore(args.concurrency)
    overall_start = time.monotonic()

    async with (
        AsyncLlamaCloud(api_key=api_key) as client,
        httpx.AsyncClient(timeout=60.0) as http_client,
    ):
        tasks = [
            parse_single_pdf(
                client,
                http_client,
                pdf_path=pdf,
                md_path=args.output / f"{pdf.stem}.md",
                tier=args.tier,
                custom_prompt=args.prompt,
                save_images=save_images,
                images_dir_name=args.images_dir,
                force=args.force,
                disable_cache=args.disable_cache,
                retries=args.retries,
                semaphore=semaphore,
            )
            for pdf in pdfs
        ]
        results = await asyncio.gather(*tasks)

    ok_count = sum(1 for r in results if r.status == "ok")
    skipped_count = sum(1 for r in results if r.status == "skipped")
    error_count = sum(1 for r in results if r.status == "error")
    total_pages = sum(r.pages for r in results)
    total_images = sum(r.images_saved for r in results)
    elapsed_total = time.monotonic() - overall_start

    print("\n--- Resumen ---")
    print(
        f"Convertidos: {ok_count} | Omitidos: {skipped_count} | "
        f"Errores: {error_count} | Páginas parseadas: {total_pages} | "
        f"Imágenes guardadas: {total_images} | Tiempo total: {elapsed_total:.1f}s"
    )

    if not args.no_consolidate:
        consolidated = build_consolidated_markdown(args.output, args.consolidated_name)
        if consolidated:
            consolidated_path, doc_count = consolidated
            print(f"Consolidado generado: {consolidated_path} ({doc_count} documento(s))")

    return 1 if error_count > 0 else 0


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        exit_code = asyncio.run(run(args))
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
