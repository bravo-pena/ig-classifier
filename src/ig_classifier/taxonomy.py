"""Official Rules-taxonomy V4.0 as a tree + label resolution + prob roll-up.

Source: github.com/ResilientRules/Rules-taxonomy, `2 RULES TAXONOMY V4.0.md`
(CC0-1.0; snapshot bundled as package data in `data/taxonomy/`).
7 root types, 71 terminal leaves, codes are dot-paths of 3-letter segments
(`CHO.mee.set.tim.fre`).

Three responsibilities:

* parse the markdown table into a tree (names + definitions kept for docs);
* `resolve()` observed coder labels against the tree, repairing the variants
  seen in the base (segment typos like `freq` -> `fre`, stray spaces such as
  the repo's own `PAY. cri`, `;`/`&` compounds — plus `,`/`<` separators and
  the `PAY.son.san` typo observed in the 2026-06-29 corrected base);
* `rollup()` a probability distribution over leaves to any depth — the heart
  of the flexible-depth output: every reported depth derives from the same
  leaf distribution, so levels are consistent by construction.

Intermediate labels are NEVER auto-promoted to a leaf, even when a single
leaf descends from them (e.g. `INF.net.sub`, 164 rows in the base, has only
`INF.net.sub.acc` below it — but Subject != Accuracy semantically). They are
excluded from leaf-level training and still evaluated at depths <= their own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TAXONOMY_MD = Path(__file__).resolve().parent / "data" / "taxonomy" / "2 RULES TAXONOMY V4.0.md"

_TYPE_NAMES = {
    "AGGREGATION": "AGG", "BOUNDARY": "BOU", "CHOICE": "CHO",
    "INFORMATION": "INF", "PAYOFF": "PAY", "POSITION": "POS", "SCOPE": "SCO",
}
_CODE_RE = re.compile(r"^[A-Z]{3}(\.[a-z]{3})*$")

# Whole-token typos observed in coder labels that segment rules cannot repair.
_TOKEN_TYPOS = {"PAY.SON.SAN": "PAY.con.san"}

RESOLUTIONS = ("terminal", "intermediate", "unrecognized", "missing")


@dataclass
class Node:
    code: str
    name: str
    definition: str
    parent: str | None
    children: list[str] = field(default_factory=list)

    @property
    def depth(self) -> int:
        return self.code.count(".") + 1


@dataclass
class Resolution:
    """Outcome of resolving one raw coder label against the tree."""
    raw: str
    primary: str | None          # first valid code found (canonical form)
    resolution: str              # terminal | intermediate | unrecognized | missing
    codes: list[str]             # all valid codes found (compounds)
    multi: bool                  # >= 2 distinct valid codes in the cell


class Taxonomy:
    def __init__(self, nodes: dict[str, Node], version: str = "V4.0"):
        self.nodes = nodes
        self.version = version

    # ── construction ──────────────────────────────────────────────
    @classmethod
    def from_markdown(cls, path: str | Path = DEFAULT_TAXONOMY_MD) -> "Taxonomy":
        nodes: dict[str, Node] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip().startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) < 5 or cells[1].lower() in ("order", "------", ""):
                if len(cells) < 5 or not re.match(r"^\d", cells[1]):
                    continue
            type_name, _order, subname, acronym, definition = cells[:5]
            root = _TYPE_NAMES.get(type_name.upper().strip())
            if root and not acronym:
                nodes[root] = Node(root, type_name.title(), definition, None)
                continue
            code = acronym.replace(" ", "")
            if not _CODE_RE.match(code):
                continue
            parent = code.rsplit(".", 1)[0]
            nodes[code] = Node(code, subname, definition, parent)
            if parent in nodes:
                nodes[parent].children.append(code)
        if set(n for n in nodes if "." not in n) != set(_TYPE_NAMES.values()):
            raise ValueError(f"taxonomy parse failed: roots={[n for n in nodes if '.' not in n]}")
        return cls(nodes)

    # ── tree queries ──────────────────────────────────────────────
    def terminals(self) -> list[str]:
        return sorted(c for c, n in self.nodes.items() if not n.children)

    def roots(self) -> list[str]:
        return sorted(c for c in self.nodes if "." not in c)

    def max_depth(self) -> int:
        return max(n.depth for n in self.nodes.values())

    @staticmethod
    def truncate(code: str, depth: int) -> str:
        return ".".join(code.split(".")[:depth])

    @staticmethod
    def type_of(code: str) -> str:
        return code.split(".", 1)[0]

    # ── label resolution ──────────────────────────────────────────
    def _normalize_token(self, token: str) -> str | None:
        """One raw token -> canonical code, or None."""
        t = re.sub(r"\s+", "", str(token)).strip(".")
        if not t:
            return None
        t = _TOKEN_TYPOS.get(t.upper(), t)
        segs = t.split(".")
        head = segs[0].upper()
        if head not in self.nodes:
            return None
        code = head
        for seg in segs[1:]:
            seg = seg.lower()[:3]  # canonical segments are 3 letters: freq -> fre
            cand = f"{code}.{seg}"
            if cand not in self.nodes:
                return None
            code = cand
        return code

    def resolve(self, raw: object) -> Resolution:
        try:
            if raw is None or raw != raw:  # None / float NaN
                return Resolution("", None, "missing", [], False)
        except TypeError:  # pandas.NA: comparisons return NA, bool(NA) raises
            return Resolution("", None, "missing", [], False)
        s = str(raw).strip()
        if not s or s.lower() in ("nan", "none", "<na>"):  # pandas NA spellings
            return Resolution("", None, "missing", [], False)
        codes: list[str] = []
        for token in re.split(r"[;&,<]", s):
            code = self._normalize_token(token)
            if code and code not in codes:
                codes.append(code)
        if not codes:
            return Resolution(s, None, "unrecognized", [], False)
        primary = codes[0]
        res = "terminal" if not self.nodes[primary].children else "intermediate"
        return Resolution(s, primary, res, codes, len(codes) >= 2)

    # ── probability roll-up (flexible output depth) ───────────────
    def rollup(self, leaf_probs: dict[str, float], depth: int | None) -> dict[str, float]:
        """Aggregate a distribution over leaves to `depth` dot-segments.

        depth=None or >= max depth returns the input unchanged. A leaf
        shallower than `depth` (e.g. CHO.act at depth 3) keeps its own code.
        """
        if depth is None or depth >= self.max_depth():
            return dict(leaf_probs)
        out: dict[str, float] = {}
        for code, p in leaf_probs.items():
            key = self.truncate(code, depth)
            out[key] = out.get(key, 0.0) + p
        return out

    def label_at_depth(self, code: str, depth: int | None) -> str:
        return code if depth is None else self.truncate(code, depth)
