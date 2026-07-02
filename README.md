# IG Classifier — Paso 2

Applies the official **Rules-taxonomy V4.0** to the institutional-statement
candidates produced by [IS Identifier (Paso 1)](https://github.com/bravo-pena/is-identifier):
every AIM candidate gets a rule **TYPE**, a hierarchical **TAXON** (with a
selectable reporting depth) and canonical **LINK.typ** tokens — all with
per-class probabilities (e.g. `PAY 81% | CHO 12% | BOU 4%`).

End-to-end flow:

```
regulation (.pdf/.docx/.md/.txt)
   └─ IS Identifier (Paso 1)  →  Excel: segments + AIM candidates
          └─ IG Classifier (Paso 2)  →  Excel: taxonomy + probabilities
```

Both steps run free of charge as Hugging Face Spaces:
[Paso 1](https://huggingface.co/spaces/bravo-pena/is-identifier) →
[Paso 2](https://huggingface.co/spaces/bravo-pena/ig-classifier).

> ⚠️ **Interim model (1.0).** Trained while the annotation base is still
> being completed — several terminal taxa have very few examples. Depth 1–2
> aggregates are reliable; deeper taxa are suggestions to review. The model
> will be retrained when the base reaches ≥10 examples per leaf.

## What it produces

One Excel with four sheets:

| Sheet | Content |
|---|---|
| `planilla` | Team-style wide layout: one row per segment — `excerpt`, `AIM.n`, then `specificAIM.i` / `TYPE.i` / `TYPE.i.conf` / `TAXON.i` / `TAXON.i.conf` / `LINK.typ.i` / `LINK.i.prob` / `review.i` per AIM (slots 1–12) |
| `aims` | One row per AIM: predictions plus readable top-3 probabilities |
| `schema` | Description of every column of both sheets |
| `summary` | Counts by TYPE / TAXON / needs_review |

Rows flagged `needs_review` (low confidence, verb outside the lexicon, …)
are highlighted in amber, mirroring the Paso 1 output style.

## Installation

```bash
pip install git+https://github.com/bravo-pena/ig-classifier.git
```

Requires Python ≥ 3.11. The model (~27 MB) is downloaded automatically from
[`bravo-pena/ig-classifier-1.0`](https://huggingface.co/bravo-pena/ig-classifier-1.0)
on first use and cached locally. No GPU needed — inference is scikit-learn
on CPU.

## CLI

```bash
ig-classifier paso1_output.xlsx                    # depth 4, <input>_paso2.xlsx
ig-classifier paso1_output.xlsx -d 1               # rule-type level only
ig-classifier paso1_output.xlsx -o result.xlsx     # explicit output path
ig-classifier paso1_output.xlsx --technical paso1_output_technical.json
ig-classifier paso1_output.xlsx -m ./local_model_dir
```

- `-d/--depth {1,2,3,4,max}` — reporting depth of the TAXON column.
  The model always predicts over the 71 terminal leaves; shallower depths
  are derived by rolling probabilities up the official tree, so every depth
  is consistent by construction. `4` (default) is the full practical detail;
  `max` additionally reports the few depth-5 leaves (advanced).
- `--technical` — the optional Paso 1 `*_technical.json` sidecar (per-span
  lemmas improve verb normalization). Auto-detected next to the input when
  omitted; the pipeline degrades gracefully without it.
- `--parquet` — also write a parquet sidecar with the full leaf-probability
  distribution (`pip install "ig-classifier[parquet]"`).
- Model resolution: `-m` argument > `IG_CLASSIFIER_MODEL` env var >
  `bravo-pena/ig-classifier-1.0`.

## Python API

```python
from ig_classifier import load_model, run_file

model, meta = load_model()          # downloads from the Hub (or local dir)
run_file(
    "paso1_output.xlsx", "paso2_output.xlsx", model,
    model_version="ig-classifier-1.0",
    depth=4,
)
```

Lower-level pieces: `read_paso1_excel()` (explodes the Paso 1 segments into
one row per AIM), `pipeline_paso2()` (adds predictions in place and returns
the raw probability arrays), `write_paso2_excel()` (planilla + aims writer),
`Taxonomy` (parse / resolve / roll-up of the official tree).

## Architecture

TF-IDF (word + char n-grams over the AIM fragment and its segment) + a
verb-lexicon TYPE one-hot + deontic flag, feeding four logistic-regression
heads: TYPE (7 classes), TAXON (terminal leaves), has_link (binary) and
link_typ (one-vs-rest over 5 canonical tokens). At inference the TYPE
distribution is fused into the leaf distribution
(`P'(leaf) ∝ P_taxon(leaf) × P_type(branch(leaf))`); every reported depth is
a roll-up of that single fused distribution.

## Validation (provisional)

5-fold cross-validation grouped by case, evaluated on clean-label rows only
(June 2026 corrected base, 6,496 AIMs):

| Metric | Value |
|---|---|
| TYPE macro-F1 (7 classes) | **0.580** |
| TAXON depth-1 macro-F1 (fused) | 0.587 |
| TAXON terminal-leaf macro-F1 (fused) | 0.187 |
| has_link F1 | 0.690 |

Numbers are provisional (under-supported leaves, base under revision) and
will be frozen after retraining on the completed base. LINK pair-matching
(which AIM links to which) is not implemented yet — only `LINK.typ`.

## Repository contents

| Path | Purpose |
|---|---|
| `src/ig_classifier/taxonomy.py` | Rules-taxonomy V4.0: parser, label resolution, probability roll-up |
| `src/ig_classifier/model.py` | `Paso2Baseline` (4 heads + fusion + depth roll-up) |
| `src/ig_classifier/features.py` | TF-IDF + lexicon features (train/predict parity) |
| `src/ig_classifier/paso2_io.py` | Paso 1 reader (explode to AIMs) + Excel writer (planilla/aims) |
| `src/ig_classifier/pipeline.py` | `pipeline_paso2()` / `run_file()` |
| `src/ig_classifier/model_hub.py` | Model loading (local dir or Hugging Face Hub) |
| `src/ig_classifier/cli.py` | `ig-classifier` entry point |
| `src/ig_classifier/data/taxonomy/` | Bundled taxonomy markdown (CC0) |
| `space/` | Hugging Face Space (Gradio) |
| `huggingface/README.md` | Model card |
| `scripts/smoke_test.py` | Pre-release check with the real weights |
| `tests/` | Offline unit suite (synthetic fixtures, tiny trained model) |

## Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

The suite is fully offline: fixtures generate a synthetic Paso 1 Excel and
train a tiny model in-process. `scripts/smoke_test.py` additionally exercises
the published weights end-to-end and is run before every release.

## Data confidentiality

The training base (annotated regulations) is **private** and is not part of
this repository — the package is inference-only. Training and evaluation
happen in a separate laboratory environment; only the fitted model
(`paso2_baseline.joblib` + `meta.json`) is published.

## Attribution

- Rules-taxonomy V4.0: [ResilientRules/Rules-taxonomy](https://github.com/ResilientRules/Rules-taxonomy) (CC0-1.0).
- Paso 1: [bravo-pena/is-identifier](https://github.com/bravo-pena/is-identifier).

## License

MIT — see [LICENSE](LICENSE).
