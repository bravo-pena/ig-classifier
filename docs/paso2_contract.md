# Contrato Paso 2 (1.0, 2026-07-02)

El Paso 2 toma el Excel **Paso 1** (hoja `segments`, 21 columnas neutrales,
sidecar `*_technical.json` opcional) y produce un Excel con la clasificación
IG probabilística: hoja `planilla` (ancha, una fila por segmento, layout de la
planilla del equipo) + hoja `aims` (larga, **una fila por AIM**).

## Input

- Hoja `segments` del Excel Paso 1. Clave: `case_id` + `segment_id`;
  estructura vía `parent_segment_id`.
- Se procesan los segmentos con `has_own_aim_candidate == True` y
  `aim_text_candidate` no vacío. Cada candidato (separados por `" | "`) se
  **explota** a una fila con `aim_idx` 1-based.
- Sidecar técnico (junto al Excel, o vía `--technical`): aporta el **lemma**
  del trigger por span (`technical[segment_id].spans[i].lemma`) para
  `verb_normalized`. Sin sidecar la normalización degrada con gracia
  (lexicón + heurística de infinitivos).

## Output — hoja `planilla` (ancha, estilo equipo)

Una fila por segmento con ≥1 AIM candidato. Bloque de identidad (`case_id`,
`segment_id`, `article`, `excerpt` = texto del segmento, `AIM.n`), luego por
AIM i = 1..12 (cap del layout del equipo): `specificAIM.{i}`, `TYPE.{i}`,
`TYPE.{i}.conf`, `TAXON.{i}`, `TAXON.{i}.conf`, `LINK.typ.{i}`,
`LINK.{i}.prob`, `review.{i}`; cierre: `needs_review` (agregado del segmento),
`model_version`, `taxonomy_version`, `taxon_depth`. Los AIMs más allá del slot
12 (no observado en la práctica) quedan solo en `aims` y se cuentan en
`summary`.

## Output — hoja `aims` (formato largo)

| Columna | Contenido |
|---|---|
| `case_id, segment_id, parent_segment_id, segment_order, article` | Trazabilidad al Paso 1 (verbatim). |
| `aim_idx` | Índice 1..n del candidato dentro del segmento. |
| `aim_text` | Fragmento candidato (un elemento del split `" | "`). |
| `aim_trigger` | Trigger superficial del Paso 1 (alineado por índice si hay el mismo número de triggers). |
| `verb_normalized` | **Rule-based** (sin ML): lemma del sidecar → match exacto en lexicón (1.730 canónicos) → heurística de infinitivo es → raw lowercased. |
| `verb_type_lexicon` | TYPE sugerido por el lexicón para el verbo (feature auxiliar, NO la predicción). |
| `TYPE`, `type_confidence`, `type_probs` | Clasificador de 7 clases. `*_probs` = top-3 legible: `PAY 81% \| CHO 12% \| BOU 4%`. |
| `TAXON`, `taxon_confidence`, `taxon_probs` | A la profundidad pedida (`taxon_depth`), derivado por roll-up de la distribución sobre las 71 hojas fusionada con TYPE. |
| `rule_subtype` | Path terminal completo (argmax sobre hojas) — solo informativo cuando `taxon_depth != max`. |
| `LINK` | **Vacío en 1.0**: identificar el AIM relacionado es pair-matching (fase futura). |
| `has_link_prob` | P(el AIM participa en un link), binaria. |
| `LINK_typ`, `link_typ_probs` | Tokens canónicos multilabel (5 tipos) si `has_link_prob >= 0.5`; top-3 legible de los tokens. |
| `needs_review`, `review_reason` | Ver política abajo. |
| `model_version`, `taxonomy_version`, `taxon_depth`, `source_excel` | Procedencia. |

Hojas adicionales: `schema` (descripción por columna de `planilla` y `aims`)
y `summary` (conteos por TYPE, por TAXON a la profundidad pedida,
needs_review, confianzas medias). Con `--parquet` (requiere
`ig-classifier[parquet]`) se escribe un sidecar con la **distribución terminal
completa** (`leaf_probs`) por fila — cualquier profundidad se re-deriva sin
re-predecir.

### Profundidad flexible (`taxon_depth ∈ {1,2,3,4,max}`)

El modelo interno SIEMPRE predice sobre las 71 hojas terminales de la
taxonomía oficial V4.0 (`data/taxonomy/`). `P(nodo) = Σ P(hojas descendientes)`
(`Taxonomy.rollup`), por lo que los outputs a distintas profundidades son
coherentes entre sí por construcción. `taxon_depth=1` reporta los 7 tipos.

### Targets del entrenamiento (definición exacta)

- **TYPE** (multinomial, 7): columna `type` de la referencia; `BASE`/`base`/null
  quedan fuera del entrenamiento (conservados en el dataset con `type=null`).
- **TAXON** (multinomial, 71 hojas): `taxon` resuelto contra el árbol
  (`Taxonomy.resolve`): solo filas `taxon_resolution == "terminal"` entrenan;
  compuestos `;` usan el primer código válido + flag `taxon_multi`;
  `intermediate` NO se promueve a hoja (p.ej. `INF.net.sub` ≠ `INF.net.sub.acc`)
  pero SÍ se evalúa a profundidades ≤ su nivel vía roll-up.
- **has_link** (binaria): `link_typ_norm` no vacío.
- **link_typ** (multilabel OvR, 5 tokens canónicos): tokens deduplicados de
  `link_typ_norm` (`LINK-grammar;LINK-grammar` → `{LINK-grammar}`); entrena
  solo sobre filas con link.

### Política de calidad de labels

`label_confidence ∈ {clean, doubtful}` — doubtful si `data_quality != "clean"`
∨ `base_id ∈ relabel_queue_v2.csv` ∨ `link_typ_recognized == False`.
**Se entrena con ambas; se evalúa SOLO sobre clean** (secundario: con doubtful).

### needs_review (1.0)

`type_confidence < 0.50` ∨ `taxon_confidence` (a la profundidad pedida) `< 0.40`
∨ `verb_not_in_lexicon` ∨ `aim_text` vacío. El umbral se recalibra cuando haya
modelo definitivo (base limpia).

## Caveat de distribución train/predict

En entrenamiento `aim_text = specific_aim` (frase corta del codificador) y
`context_text = sentence` (excerpt de la base); en predicción
`aim_text = aim_text_candidate` (fragmento extraído por el modelo Paso 1) y
`context_text = segment_text`. Son distribuciones parecidas pero NO idénticas:
el demo end-to-end es ilustrativo; la evaluación válida es la CV por casos
sobre la referencia.
