"""IG Classifier — Paso 2 of the IS Identifier pipeline.

Takes the Paso 1 Excel (neutral segments + AIM candidates, produced by
`is-identifier`) and assigns TYPE / TAXON (hierarchical, flexible output
depth) / LINK.typ with probabilities. Output: a reviewable Excel with a
team-style wide `planilla` sheet plus a long `aims` sheet (one row per AIM).
"""

__version__ = "1.0.0"

from .model import Paso2Baseline
from .model_hub import DEFAULT_MODEL_REF, load_model
from .paso2_io import PASO2_COLUMNS, read_paso1_excel, write_paso2_excel
from .pipeline import pipeline_paso2, run_file
from .taxonomy import Taxonomy

__all__ = [
    "DEFAULT_MODEL_REF",
    "PASO2_COLUMNS",
    "Paso2Baseline",
    "Taxonomy",
    "__version__",
    "load_model",
    "pipeline_paso2",
    "read_paso1_excel",
    "run_file",
    "write_paso2_excel",
]
