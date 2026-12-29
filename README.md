# llamaparse-pdf-to-md

> **English summary:** Modern Python 3.11+ (`uv`) CLI built on the official **LlamaParse v2 (`llama-cloud`) SDK** to batch-convert PDF collections into clean, RAG/LLM-ready Markdown. Supports parallel execution (`--concurrency`), transient-error retries, cache-aware resume, automatic image extraction & descriptions, natural-sort consolidated output, `--dry-run`, and offline `--postprocess-only` cleanup.

CLI en Python para convertir carpetas de PDFs a **Markdown limpio** optimizado para **LLM / RAG / NotebookLM** y lectura directa, usando el SDK oficial de **LlamaParse v2** (`llama-cloud`).

## Características

- **LlamaParse v2 (`agentic` por defecto):** alta fidelidad en tablas, columnas, listas y descripciones detalladas de diagramas y mapas.
- **Imágenes descargadas y descritas:** guarda las imágenes informativas en `output/images/<documento>/` (filtrando logos y adornos decorativos), las enlaza de forma relativa en el `.md` y agrega una descripción textual visible (`> **[Imagen]:** ...`).
- **Archivo consolidado automático:** genera un `.md` por cada PDF + un archivo único `output/_consolidado.md` con todos los documentos ordenados de forma natural (`Clase 1`, `Clase 2`, …, `Clase 10`).
- **Paralelismo, reintentos y reanudación:** procesa varios PDFs en paralelo (`--concurrency 3`), reintenta ante errores transitorios y omite automáticamente los PDFs que ya tienen su `.md` generado para no gastar créditos de más.
- **Post-procesamiento limpio:** normaliza jerarquía de encabezados (un único `#` por documento), limpia tablas, elimina bloques Mermaid/HTML vacíos, decodifica entidades HTML y reconstruye párrafos partidos entre páginas.

## Requisitos

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/)
- Una API key de [LlamaCloud](https://cloud.llamaindex.ai/)

## Instalación

```bash
uv sync
cp .env.example .env
# Editá .env y colocá tu LLAMA_CLOUD_API_KEY
```

*(También se acepta `API_KEY_LLAMAINDER` en `.env` por compatibilidad.)*

## Uso rápido

1. Colocá tus archivos `.pdf` dentro de la carpeta `input/`.
2. Ejecutá el conversor:

```bash
uv run python convert_pdfs.py
```

Los archivos `.md`, las imágenes (`output/images/...`) y el archivo consolidado (`output/_consolidado.md`) se generan en `output/`.

## Ejemplos de uso

```bash
# Usar carpetas personalizadas de entrada y salida
uv run python convert_pdfs.py -i mi-carpeta-pdfs -o mi-carpeta-md

# Ver qué archivos se convertirían u omitirían sin gastar créditos
uv run python convert_pdfs.py --dry-run

# Probar solo 1 o varios PDFs específicos antes de correr toda la carpeta
uv run python convert_pdfs.py --limit 1 --no-consolidate
uv run python convert_pdfs.py --only "Capitulo 1" "Capitulo 2"

# Cambiar de tier (fast | cost_effective | agentic | agentic_plus)
uv run python convert_pdfs.py --tier cost_effective

# Reconvertir archivos existentes ignorando caché de LlamaCloud
uv run python convert_pdfs.py --force --disable-cache

# Solo reaplicar limpieza local y regenerar _consolidado.md (sin llamar a la API)
uv run python convert_pdfs.py --postprocess-only

# Convertir sin descargar archivos de imagen (solo descripciones en texto)
uv run python convert_pdfs.py --no-images
```

## Opciones principales

| Flag | Default | Descripción |
| --- | --- | --- |
| `-i, --input` | `input` | Carpeta con PDFs o archivo PDF individual |
| `-o, --output` | `output` | Carpeta de salida para los `.md` e imágenes |
| `--tier` | `agentic` | Tier de LlamaParse v2 (`fast`, `cost_effective`, `agentic`, `agentic_plus`) |
| `--concurrency` | `3` | Cantidad máxima de PDFs procesados en paralelo |
| `--retries` | `3` | Reintentos por archivo ante errores transitorios |
| `--only` | `None` | Filtrar PDFs por una o más subcadenas en el nombre |
| `--limit` | `None` | Procesar solo los primeros `N` PDFs en orden natural |
| `--force` | `False` | Reconvertir aunque ya exista el `.md` en destino |
| `--disable-cache` | `False` | Desactivar la caché de 48 h de LlamaCloud |
| `--images-dir` | `images` | Subcarpeta dentro de `--output` para imágenes |
| `--no-images` | `False` | No descargar archivos de imagen |
| `--consolidated-name` | `_consolidado.md` | Nombre del archivo consolidado dentro de `--output` |
| `--no-consolidate` | `False` | Omitir la generación del consolidado |
| `--prompt` | *(incluido)* | Prompt personalizado para tiers `agentic` / `agentic_plus` |
| `--postprocess-only` | `False` | Reaplicar limpieza local y consolidado sin llamar a la API |
| `--dry-run` | `False` | Mostrar el plan de ejecución sin llamar a la API |
