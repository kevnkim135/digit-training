"""The curated discrete-math / set-theory symbol set and its LaTeX mapping.

HASYv2 has 369 classes, many of them near-duplicates that are impossible to
tell apart from a drawing alone (e.g. ``\\varnothing`` vs ``\\emptyset``, ``|``
vs ``\\mid``, ``\\mathds{R}`` vs ``\\mathbb{R}``). Each class below lists the
HASY labels merged into it; ``latex`` is the exact string emitted to the user.

The class index used by the model is the position in ``SYMBOLS``. Training
writes this table to ``models/labels.json``, which is what the server reads, so
reordering this list requires retraining.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Symbol:
    latex: str  # exact LaTeX emitted to the user
    name: str  # human-readable description
    unicode: str  # glyph used for display in the UI
    hasy_labels: tuple[str, ...]  # HASYv2 `latex` column values merged into this class


def _s(latex: str, name: str, glyph: str, *aliases: str) -> Symbol:
    return Symbol(latex=latex, name=name, unicode=glyph, hasy_labels=(latex, *aliases))


SYMBOLS: tuple[Symbol, ...] = (
    # --- Set theory ---
    _s(r"\in", "element of", "∈"),
    _s(r"\notin", "not an element of", "∉"),
    _s(r"\ni", "contains as member", "∋"),
    _s(r"\subset", "proper subset", "⊂"),
    _s(r"\subseteq", "subset or equal", "⊆"),
    _s(r"\supset", "proper superset", "⊃"),
    _s(r"\supseteq", "superset or equal", "⊇"),
    _s(r"\nsubseteq", "not a subset", "⊈"),
    _s(r"\cup", "union", "∪"),
    _s(r"\cap", "intersection", "∩"),
    _s(r"\emptyset", "empty set", "∅", r"\varnothing", r"\O"),
    _s(r"\setminus", "set difference", "∖", r"\backslash"),
    _s(r"\times", "Cartesian product", "×"),
    _s(r"\mathcal{P}", "power set", "𝒫"),
    _s(r"\aleph", "aleph (cardinality)", "ℵ"),
    _s(r"\{", "left brace", "{"),
    _s(r"\}", "right brace", "}"),
    _s(r"\mathbb{N}", "natural numbers", "ℕ", r"\mathds{N}"),
    _s(r"\mathbb{Z}", "integers", "ℤ", r"\mathds{Z}"),
    _s(r"\mathbb{Q}", "rationals", "ℚ", r"\mathds{Q}"),
    _s(r"\mathbb{R}", "reals", "ℝ", r"\mathds{R}"),
    _s(r"\mathbb{C}", "complex numbers", "ℂ", r"\mathds{C}"),
    # --- Logic ---
    _s(r"\forall", "for all", "∀"),
    _s(r"\exists", "there exists", "∃"),
    _s(r"\nexists", "there does not exist", "∄"),
    _s(r"\neg", "negation", "¬"),
    _s(r"\wedge", "logical and", "∧"),
    _s(r"\vee", "logical or", "∨"),
    _s(r"\oplus", "exclusive or", "⊕"),
    _s(r"\Rightarrow", "implies", "⇒", r"\Longrightarrow"),
    _s(r"\Leftrightarrow", "if and only if", "⇔", r"\Longleftrightarrow"),
    _s(r"\rightarrow", "maps to / tends to", "→", r"\longrightarrow", r"\shortrightarrow"),
    _s(r"\leftrightarrow", "bidirectional arrow", "↔"),
    _s(r"\mapsto", "maps to (element)", "↦", r"\longmapsto"),
    _s(r"\top", "tautology / top", "⊤"),
    _s(r"\bot", "contradiction / bottom", "⊥", r"\perp"),
    _s(r"\vdash", "proves", "⊢"),
    _s(r"\models", "models / entails", "⊨", r"\vDash"),
    _s(r"\therefore", "therefore", "∴"),
    _s(r"\because", "because", "∵"),
    # --- Relations ---
    _s(r"\leq", "less than or equal", "≤", r"\leqslant"),
    _s(r"\geq", "greater than or equal", "≥", r"\geqslant"),
    _s("<", "less than", "<"),
    _s(">", "greater than", ">"),
    _s(r"\neq", "not equal", "≠"),
    _s(r"\equiv", "congruent / equivalent", "≡"),
    _s(r"\sim", "equivalence relation", "∼"),
    _s(r"\mid", "divides", "∣", "|"),
    _s(r"\nmid", "does not divide", "∤"),
    _s(r"\circ", "function composition", "∘"),
    # --- Operators & delimiters ---
    _s(r"\sum", "summation", "∑"),
    _s(r"\prod", "product", "∏"),
    _s(r"\infty", "infinity", "∞"),
    _s(r"\lfloor", "left floor", "⌊"),
    _s(r"\rfloor", "right floor", "⌋"),
    _s(r"\lceil", "left ceiling", "⌈"),
    _s(r"\rceil", "right ceiling", "⌉"),
)

NUM_CLASSES = len(SYMBOLS)


def hasy_label_to_class() -> dict[str, int]:
    """Maps every HASYv2 label in the curated set to its class index."""
    mapping: dict[str, int] = {}
    for idx, sym in enumerate(SYMBOLS):
        for label in sym.hasy_labels:
            if label in mapping:
                raise ValueError(f"HASY label {label!r} is assigned to two classes")
            mapping[label] = idx
    return mapping


def labels_payload() -> list[dict[str, str]]:
    """The serialisable class table written next to the trained model."""
    return [{"latex": s.latex, "name": s.name, "unicode": s.unicode} for s in SYMBOLS]
