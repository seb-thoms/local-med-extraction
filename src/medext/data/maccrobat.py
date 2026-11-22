"""MACCROBAT 

Raw files are read from $MEDEXT_MACCROBAT_DIR, or data/raw/maccrobat/ by default.

How attributes are linked to drugs: MACCROBAT labels Dosages. Frequency is also used
for symptoms , so only spans LINKED to a Medication are kept.
Run `python -m medext.data.maccrobat --inspect` to see which relation types connect
which labels, and set LINK_RELATIONS from that output.

    python -m medext.data.maccrobat --inspect    # how labels connect (public data)
    python -m medext.data.maccrobat              # load and summarize
"""
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from medext.data.brat import Doc, read_dir, text_disagreements
from medext.eval.normalize import normalize_drug
from medext.schema import Example

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLD_FIELDS = ["drug", "dose", "route", "frequency"]
MED_TYPE = "Medication"
ATTR_FIELDS = {"Dosage": "dose", "Administration": "route",
               "Frequency": "frequency", "Duration": "duration"}
# Confirmed from --inspect on MACCROBAT2020 (Nov 20): attributes point to the drug
# (MODIFY: Dosage -> Medication), and IDENTICAL marks aliases and coreference.
LINK_RELATIONS = {"MODIFY"}
ALIAS_RELATIONS = {"IDENTICAL"}
COREF_TYPE = "Coreference"
# The figshare download contains both releases; we use the second (improved) one.
VERSION = "MACCROBAT2020"


def raw_dir() -> Path:
    return Path(os.environ.get("MEDEXT_MACCROBAT_DIR", REPO_ROOT / "data" / "raw" / "maccrobat"))


def nodes(doc: Doc) -> list[str]:
    """Annotation ids to count once each, events, plus spans that aren't event triggers."""
    triggers = {trigger for _, trigger, _ in doc.events.values()}
    return [n for n in doc.spans if n not in triggers] + list(doc.events)


def medications(doc: Doc) -> tuple[list[dict], Counter]:
    """Gold medications for one document, plus counts of attribute spans dropped
    because no relation linked them to a medication.

      * MODIFY attaches Dosage/Administration/Frequency/Duration to a Medication.
      * IDENTICAL between two Medications marks aliases: merged into one medication.
      * IDENTICAL between a Coreference ("the drug") and a Medication: attributes
        that MODIFY the Coreference belong to that Medication.
      * An attribute that MODIFYs an attribute of a medication belongs to the same medication.
      * Medications with the same normalized name in one document are merged, using the
        scorer's normalize_drug (SPEC 10.1, D12), as the CASI loader does (D17).
    """
    all_nodes = nodes(doc)
    med_nodes = [n for n in all_nodes if doc.node_type(n) == MED_TYPE]
    meds_set = set(med_nodes)

    parent = {n: n for n in med_nodes}          
    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def union(a, b):
        parent[find(a)] = find(b)

    pairs = [(a1, a2) for t, a1, a2 in doc.relations if t in ALIAS_RELATIONS]
    for eq_type, members in doc.equivalences:
        if eq_type in ALIAS_RELATIONS:
            pairs += list(zip(members, members[1:]))
    coref_owner = {}
    for a, b in pairs:
        if a in meds_set and b in meds_set:
            union(a, b)
        for coref, med in ((a, b), (b, a)):
            if doc.node_type(coref) == COREF_TYPE and med in meds_set:
                coref_owner[coref] = med
    by_name = {}
    for n in med_nodes:
        key = normalize_drug(doc.node_span(n).text)
        if key in by_name:
            union(n, by_name[key])
        else:
            by_name[key] = n

    def owner(node):
        """The medication a node stands for, if any."""
        if node in meds_set:
            return node
        return coref_owner.get(node)

    attr_owner: dict[str, str] = {}
    links = [(a1, a2) for t, a1, a2 in doc.relations if t in LINK_RELATIONS]
    for _ in range(2):   # second pass follows attribute -> attribute -> medication
        for a1, a2 in links:
            for attr, target in ((a1, a2), (a2, a1)):
                if doc.node_type(attr) not in ATTR_FIELDS or attr in attr_owner:
                    continue
                med = owner(target) or attr_owner.get(target)
                if med is not None:
                    attr_owner[attr] = med

    groups: dict[str, dict] = {}
    for n in sorted(med_nodes, key=lambda n: doc.node_span(n).start):
        span = doc.node_span(n)
        med = groups.setdefault(find(n), {"names": [], "dose": [], "route": [],
                                          "frequency": [], "duration": [], "reason": [],
                                          "status": None, "spans": []})
        if span.text not in med["names"]:
            med["names"].append(span.text)
        med["spans"] += [_span(a, b, "drug", doc.text) for a, b in span.pieces]
    for attr in sorted(attr_owner, key=lambda a: doc.node_span(a).start):
        a = doc.node_span(attr)
        field = ATTR_FIELDS[doc.node_type(attr)]
        med = groups[find(attr_owner[attr])]
        entries = [_span(x, y, field, doc.text) for x, y in a.pieces]
        if entries[0] not in med["spans"]:
            med[field].append(a.text)
            med["spans"] += entries
    meds = list(groups.values())   # already in order of first name mention
    for med in meds:
        med["spans"].sort(key=lambda s: (s["start"], s["end"]))

    dropped = Counter(doc.node_type(n) for n in all_nodes
                      if doc.node_type(n) in ATTR_FIELDS and n not in attr_owner)
    return meds, dropped


def _span(start: int, end: int, field: str, text: str) -> dict:
    """A gold span (schema Span) whose text is read from the note."""
    return {"start": start, "end": end, "field": field, "text": text[start:end]}


def build_record(doc: Doc) -> dict:
    meds, _ = medications(doc)
    return {"id": f"maccrobat_{doc.doc_id}", "source": "maccrobat", "split": "test",
            "text": doc.text, "gold_fields": GOLD_FIELDS, "gold": {"medications": meds}}


def data_dir() -> Path:
    root = raw_dir()
    matches = [p for p in root.rglob(VERSION) if p.is_dir()]
    if matches:
        return matches[0]
    if any(p.is_dir() for p in root.rglob("MACCROBAT2018")):
        raise FileNotFoundError(f"Only MACCROBAT2018 found under {root}; we use {VERSION} "
                                "(figshare Version 2)")
    return root


def read_docs() -> list[Doc]:
    docs = read_dir(data_dir())
    if not docs:
        raise FileNotFoundError(f"No .ann files under {data_dir()}; see data/DATA.md")
    ids = Counter(d.doc_id for d in docs)
    dupes = sorted(i for i, n in ids.items() if n > 1)
    if dupes:
        raise ValueError(f"{len(dupes)} document ids appear more than once under "
                         f"{data_dir()} (two releases mixed?): {dupes[:5]}")
    return docs


@lru_cache(maxsize=None)
def _load() -> tuple[Example, ...]:
    docs = read_docs()
    return tuple(Example.model_validate(build_record(d)) for d in docs)


def load_maccrobat() -> list[Example]:
    """All 200 documents, test split only. Never use for prompt or rule development."""
    return [ex.model_copy(deep=True) for ex in _load()]


def relation_patterns(docs: list[Doc]) -> Counter:
    """(relation type, arg1 label, arg2 label) counts, to choose LINK_RELATIONS."""
    return Counter((t, doc.node_type(a1), doc.node_type(a2))
                   for doc in docs for t, a1, a2 in doc.relations)


if __name__ == "__main__":
    docs = read_docs()
    print(f"{len(docs)} documents under {data_dir()}")
    if "--inspect" in sys.argv:
        types = Counter(doc.node_type(n) for doc in docs for n in nodes(doc))
        print("\nLabel counts (spans + events):")
        for t in [MED_TYPE, *ATTR_FIELDS]:
            print(f"  {t}: {types.get(t, 0)}")
        print("\nRelations touching Medication or its attributes (type, arg1, arg2): count")
        wanted = {MED_TYPE, *ATTR_FIELDS}
        for (t, l1, l2), n in relation_patterns(docs).most_common():
            if l1 in wanted or l2 in wanted:
                print(f"  {t}: {l1} -> {l2}: {n}")
        ev_med = sum(1 for d in docs for e in d.events.values() if e[0] == MED_TYPE)
        print(f"\nMedication annotated as events (E lines): {ev_med}")
        sys.exit()
    total_dropped = Counter()
    for doc in docs:
        total_dropped += medications(doc)[1]
    exs = load_maccrobat()
    meds = [m for e in exs for m in e.gold.medications]
    print(f"{len(exs)} examples, {len(meds)} medications")
    for f in ("dose", "route", "frequency", "duration"):
        print(f"  with {f}: {sum(bool(getattr(m, f)) for m in meds)}")
    print(f"Attribute spans not linked to any medication (dropped): {dict(total_dropped)}")
    bad = [f"{e.id} {s}" for e in exs for m in e.gold.medications for s in m.spans
           if e.text[s.start:s.end] != s.text]
    print(f"Span offset mismatches: {len(bad)}")
    disagree = [(d.doc_id, s) for d in docs for s in text_disagreements(d)]
    print(f"Labels whose .ann text differs from the note (values use the note's text): "
          f"{len(disagree)}")
    for doc_id, s in disagree[:10]:
        print(f"  {doc_id} {s.type} {s.pieces}: ann={s.ann_text!r} note={s.text!r}")
