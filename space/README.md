# Hugging Face Space files

Deploy by copying these files to the Space repo (`bravo-pena/ig-classifier`,
SDK: Gradio):

- `app.py`
- `requirements.txt`
- a `README.md` in the Space repo with this frontmatter:

```yaml
---
title: IG Classifier — Paso 2
emoji: 🏷️
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: mit
---
```

The model is downloaded from the Hub on first run. Override the model repo
with the `IG_CLASSIFIER_MODEL` Space variable (default:
`bravo-pena/ig-classifier-1.0`).

End-to-end flow: regulation → [IS Identifier Space](https://huggingface.co/spaces/bravo-pena/is-identifier)
→ Paso 1 Excel → this Space → Paso 2 Excel (taxonomy + probabilities).
