#!/usr/bin/env python3
"""
Export Verspoor 2013 (BigBio KB) -> JSON mit Mapping auf {GENE, SPECIES, DISEASE, CELL_LINE, CHEMICAL}.

Ausgabe: verspoor_2013_bigbio_kb.json
Format pro Record:
{
  "id": <str>,
  "text": <str>,
  "gold_entities": [{"start": int, "end": int, "label": str}, ...]
}
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset
from tqdm.auto import tqdm

# --------------------------
# Label-Mapping & -Filter
# --------------------------
def _norm(lbl: str) -> str:
    return (lbl or "").strip().lower().replace(" ", "_")

RAW2TGT = {
    # GENE (zusammengelegt wie bei HunFlair2: gene/protein)
    "gene": "GENE",
    "genes": "GENE",
    "protein": "GENE",
    "proteins": "GENE",

    # DISEASE
    "disease": "DISEASE",
    "disorder": "DISEASE",
    "diseases": "DISEASE",
    "disorders": "DISEASE",

    # SPECIES
    "species": "SPECIES",
    "organism": "SPECIES",
    "organisms": "SPECIES",

    # CELL_LINE
    "cell-line": "CELL_LINE",
    "cell_line": "CELL_LINE",
    "cellline": "CELL_LINE",
    "cell_lines": "CELL_LINE",

    # CHEMICAL
    "chemical": "CHEMICAL",
    "chemicals": "CHEMICAL",
    "drug": "CHEMICAL",
    "drugs": "CHEMICAL",
    "compound": "CHEMICAL",
    "compounds": "CHEMICAL",
    "small_molecule": "CHEMICAL",
    "small_molecules": "CHEMICAL",
}

# Alles, was nicht in RAW2TGT ist, wird verworfen – insbesondere Variome-spezifische Typen:
DROP_HINTS = {
    "mutation", "body-part", "body_part", "anatomy",
    "cohort-patient", "cohort_patient", "patient", "cohort",
    "age", "gender", "size",
    "concepts_ideas", "concepts-ideas", "physiology", "phenomena",
    "tissue", "method", "assay"
}

def example_to_text_and_entities(example: Dict) -> Tuple[str, List[Dict]]:
    # 1) Text aus BigBio-KB "passages" zusammensetzen
    if "passages" in example:
        parts: List[str] = []
        for p in example["passages"]:
            t = p.get("text")
            if isinstance(t, list):
                parts.extend([s for s in t if isinstance(s, str)])
            elif isinstance(t, str):
                parts.append(t)
        text = " ".join(parts)
    elif "text" in example:
        text = example["text"]
    else:
        raise ValueError("Unknown text structure")

    # 2) Entitäten mappen & deduplizieren
    gold_entities: List[Dict] = []
    seen = set()
    for ent in example.get("entities", []):
        offs = ent.get("offsets")
        if not offs or not isinstance(offs, list) or not offs[0]:
            continue
        start, end = offs[0]
        raw_lbl = _norm(ent.get("type") or ent.get("entity_type") or "")

        # früh verwerfen, falls klar nicht Zielklasse
        if raw_lbl in DROP_HINTS:
            continue

        mapped = RAW2TGT.get(raw_lbl)
        if not mapped:
            # manche Quellen variieren mit Bindestrich/Underscore – versuch alternierende Normalisierung
            alt = raw_lbl.replace("-", "_") if "-" in raw_lbl else raw_lbl.replace("_", "-")
            mapped = RAW2TGT.get(alt)
        if not mapped:
            continue

        key = (int(start), int(end), mapped)
        if key in seen:
            continue
        seen.add(key)
        gold_entities.append({"start": int(start), "end": int(end), "label": mapped})

    return text, gold_entities


def main() -> None:
    out_path = Path("verspoor_2013_bigbio_kb.json")
    print("Lade Dataset: bigbio/verspoor_2013 [verspoor_2013_bigbio_kb/train] ...")
    ds = load_dataset(
        "bigbio/verspoor_2013",
        "verspoor_2013_bigbio_kb",
        split="train",          # der Loader definiert nur TRAIN
        trust_remote_code=True,
    )

    records: List[Dict] = []
    kept_ents = 0
    dropped_ents = 0

    for ex in tqdm(ds, desc="Konvertiere", unit="ex"):
        text, ents = example_to_text_and_entities(ex)
        kept_ents += len(ents)
        dropped_ents += max(0, len(ex.get("entities", [])) - len(ents))

        record = {
            "id": ex.get("id") or ex.get("document_id") or ex.get("pmid"),
            "text": text,
            "gold_entities": ents,
        }
        records.append(record)

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"✓ Fertig. Datei geschrieben: {out_path.resolve()}")
    print(f"   Gemappte Entitäten: {kept_ents} | Verworfen (nicht in Zielklassen): {dropped_ents}")


if __name__ == "__main__":
    main()
