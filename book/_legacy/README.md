# `_legacy/` — capítulos previos fuera del libro activo

Este directorio alberga las versiones anteriores (bilingües ES/EN) de los capítulos 7–44 del libro qang, en formato Markdown (`.md`).

**Motivo:** no están referenciados en ningún `_quarto.yml` de las ediciones activas (`book/en/`, `book/es/`), por lo que no se renderizan ni publican en `viny2030.github.io/qang/`. El alcance vigente del libro son los capítulos `cap01`–`cap06` y `qjax07`–`qjax91` (publicados como `.qmd` en `book/en/` y `book/es/`), verificados con `qang` 0.23.0.

**Origen:** versiones previas a la reescritura verificada (capítulos 7–44), mantenidas por referencia histórica. No se modifican.

Si se desea reintegrar algún capítulo al libro activo, conviertelo a `.qmd`, agréguelo al `_quarto.yml` correspondiente y ejecuta `tools/check_indices.py` y `tools/check_book_parity.py` para verificar paridad.
