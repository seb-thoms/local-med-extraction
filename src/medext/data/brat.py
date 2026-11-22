"""Minimal reader for brat standoff files (.txt + .ann), shared by MACCROBAT and,
later, the n2c2 loaders. Parsing only: no dataset-specific logic here.

brat format: https://brat.nlplab.org/standoff.html
  T  text-bound span:  T3<TAB>Dosage 120 125<TAB>40 mg   (discontinuous: "120 125;130 134")
  E  event:            E1<TAB>Medication:T5 Arg:T6
  R  relation:         R1<TAB>MODIFY Arg1:T3 Arg2:E1
  *  equivalence:      *<TAB>IDENTICAL T1 T2
  A/M attribute, N normalization, # note: kept as raw lines, unused here
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Span:
    """A text-bound annotation. `pieces` holds every fragment of a discontinuous span;
    `text` is read from the document (fragments joined by a space, as brat does), so it
    always matches the note. `ann_text` is the text as written in the .ann file."""
    id: str
    type: str
    start: int
    end: int
    text: str
    pieces: list[tuple[int, int]] = field(default_factory=list)
    ann_text: str = ""


@dataclass
class Doc:
    doc_id: str
    text: str
    spans: dict[str, Span] = field(default_factory=dict)
    events: dict[str, tuple[str, str, list[tuple[str, str]]]] = field(default_factory=dict)
    relations: list[tuple[str, str, str]] = field(default_factory=list)  # (type, arg1, arg2)
    equivalences: list[tuple[str, list[str]]] = field(default_factory=list)

    def node_span(self, node_id: str) -> Span | None:
        """The text span for a T id, or an E id's trigger span."""
        if node_id in self.spans:
            return self.spans[node_id]
        if node_id in self.events:
            return self.spans.get(self.events[node_id][1])
        return None

    def node_type(self, node_id: str) -> str | None:
        if node_id in self.events:
            return self.events[node_id][0]
        span = self.spans.get(node_id)
        return span.type if span else None


def text_disagreements(doc: Doc) -> list[Span]:
    """Spans whose .ann text differs from the document text (ignoring whitespace)."""
    norm = lambda t: " ".join(t.split())
    return [s for s in doc.spans.values() if norm(s.ann_text) != norm(s.text)]


def parse_ann(doc_id: str, text: str, ann: str) -> Doc:
    doc = Doc(doc_id, text)
    for line in ann.splitlines():
        if not line.strip():
            continue
        ident, _, rest = line.partition("\t")
        kind = ident[:1]
        if kind == "T":
            meta, _, span_text = rest.partition("\t")
            span_type, locs = meta.split(" ", 1)
            pieces = [tuple(map(int, p.split())) for p in locs.split(";")]
            doc_text = " ".join(text[a:b] for a, b in pieces)
            doc.spans[ident] = Span(ident, span_type, pieces[0][0], pieces[-1][1],
                                    doc_text, pieces, span_text)
        elif kind == "E":
            parts = rest.split()
            ev_type, trigger = parts[0].split(":")
            args = [tuple(p.split(":", 1)) for p in parts[1:]]
            doc.events[ident] = (ev_type, trigger, args)
        elif kind == "R":
            rel_type, a1, a2 = rest.split()[:3]
            doc.relations.append((rel_type, a1.split(":", 1)[1], a2.split(":", 1)[1]))
        elif kind == "*":
            parts = rest.split()
            doc.equivalences.append((parts[0], parts[1:]))
    return doc


def read_dir(root: Path) -> list[Doc]:
    """Every .ann file under root with its .txt partner, sorted by document id."""
    docs = []
    for ann_path in sorted(root.rglob("*.ann")):
        txt_path = ann_path.with_suffix(".txt")
        # read with newline="" so character offsets match the file exactly
        text = txt_path.open(encoding="utf-8", newline="").read()
        ann = ann_path.open(encoding="utf-8", newline="").read()
        docs.append(parse_ann(ann_path.stem, text, ann))
    return docs
