# Verificación `qang` 0.23.0 — resultados reales (no `measured gain`)

**Estatus:** `exact`/`simulado` según cada check; **resto `unverified`**. **`qang` no reemplaza dominio ni prueba ventaja.** No se inventan resultados ni benchmarks. PowerShell 5.1 `.venv` `C:\Users\ASUS\PycharmProjects\qang`.

## Comandos ejecutados (salida copiada; no afirmar más)

### `pip install -e .`
```
Successfully built qang
Successfully installed qang-0.23.0
```
`pip show qang` → `Name: qang`, `Version: 0.23.0`, `Location: ...\.venv\Lib\site-packages`. `import qang` → `qang.__version__=0.23.0`, `qang.__file__=...\qang\qang\__init__.py`. `BuildBackendWarning` (carpeta raíz `qang/`). Reversible `pip uninstall qang`. `python tools\verify_cap31.py` **ya no requiere `PYTHONPATH`**.

### `pytest -q --tb=short` (suite completa, background; `sh_24d295571001fc6ywKno1KjEaj`)
```
1722 passed, 31 skipped in 1105.08s (0:18:25)
```
`100%`. **Nota honesta:** se lanzó antes de `pip install -e .`; no hay cambios de fuente; no inventar concurrencia.

### `pytest -q --tb=short tests\test_qfalsify.py`
```
4 passed
```

### `python tools\verify_cap31.py`
(Con `PYTHONIOENCODING=utf-8`; `chcp 65001`; PS5.1 `cp1252` `UnicodeEncodeError '\u2265'` sin encoding. Antes de instalar: `PYTHONPATH=...`.)
```
[1] SHA-256 = ec1f27a5b1d16582…; independiente del orden; cualquier cambio en 9/9 campos lo invalida
[2] P(X≥60 | n=100, p0=0.5) = 0.02844; P(X≥530 | n=1000) = 0.03101
    decisiones: confirmada | confirmada | refutada | no concluyente
[3] 20 hipótesis nulas, 3000 repeticiones: P(≥1 falso positivo) sin corregir = 0.656; con Holm = 0.042
[4] detectar 0.6 contra 0.5 (α=0.05): n=224 para potencia 0.90 (alcanzada 0.911); n=405 para 0.99
    detectar 0.52 contra 0.5: n=5435 (×24.3); es la regla n ∝ 1/Δ²
verify_cap31: OK
```
Payload `pred` **9 campos** `id,claim,metric,threshold,direction,alpha,seed,date,script`. `scipy.stats.binom` sólo **verifica** `qang.qfalsify`; **`qang.qfalsify` sólo biblioteca estándar.** Fuente `tools/verify_cap31.py`.

### `python tools\check_book_api.py`
```
bloques python: 343; llamadas a qang revisadas: 2877; desajustes: 0
```

### `python tools\check_baselines.py`
```
check_baselines: OK (10 dominios, 0 ganancias medidas, es/en de acuerdo)
```
**`10 dominios`, `0 ganancias medidas`.** No confirma matriz propuesta de 12.

### `ruff check --output-format=concise`
- `ruff check --output-format=concise qang` → **`Found 86 errors`; `[*] 30 fixable`.**
- `ruff check --output-format=concise` (repo) → **`Found 1747 errors`; `[*] 275 fixable`.**
**No limpio; no `--fix`; `qang.qfalsify` no aparece.** `check_book_api 0` ≠ `ruff`.

## Conteos no mezclar
- Matriz solicitada/propuesta **12 campos** (`unverified`, no artefacto original verificado).
- `qang.qfalsify` ejemplo `verify_cap31` **9/9 campos**.
- `check_baselines` **10 dominios**.
- `check_book_api` **343 bloques / 2877 llamadas / 0 desajustes**.

## `qang.qfalsify` (verificado `qang/qfalsify.py`)
`canonical`, `register`, `verify_registration`, `register_with_code`, `verify_registration_with_code`, `file_sha256`, `file_sha256_text`, `binom_upper`, `binom_lower`, `decide`, `holm`, `power`, `shots_for_power`. `decide` `confirmada/refutada/no concluyente`. `holm` Holm–Bonferroni. `P(X≥k)=binom_upper`, `P(X≤k)=binom_lower`. `shots_for_power(p0,p1,alpha=0.05,target=0.9,n_max=20000)`. **`P(X=k)` no exportado**; `P(X=k)=P(X≤k)−P(X≤k−1)`. `SHA-256` antes de medir. No prueba commit remoto ni ventaja.

## Unidades / límites
`qg_Z=2p0−1=cosθ∈[-1,1]`; `m-qg=1000qg_Z∈[-1000,1000]=2000p0−1000`; 1 m-qg=0.0005; `qg_S=H(p0)=H((1+qg_Z)/2)`; `qga=1000/turn`; `m-qga≠m-qg`. **`m-qg` no ángulo/energía/Tesla/nT/mHa/`$`/ρ/P/T/ρY_e/h_pq/h_pqrs; no reemplaza dominio; no `measured gain`.** `P_K`,`P_N`,`W`,`RBS`,`V_0`,`gradient_variance`,`N_eff`,`kept`,`P_K`,`P_N`… ver protocolo; no inventar funciones. `qang` no reemplaza PyTorch ni prueba ventaja; `m-qg` no Tesla/mHa/`$`.

## Estatus `qang.qledger.STATUSES`
`exact`,`measured gain`,`tested on hardware`,`mixed`,`no gain`,`against`,`unverified`,`not adopted`. Libros `exact`,`simulado`,`unverified`. `qang.qfalsify`,`qang.qaudit`,`qang.qledger`,`tools/verify_*`. **No `measured gain`.**
