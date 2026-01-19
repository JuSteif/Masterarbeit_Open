#!/usr/bin/env python3
"""
Export SourceData-NLP (BigBio KB) – Test-Split – nach JSON.

Ausgabe: sourcedata_nlp_bigbio_kb.json
Format pro Record:
{
  "id": <str|int>,
  "text": <str>,
  "gold_entities": [{"start": int, "end": int, "label": str}, ...]
}
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset
from tqdm.auto import tqdm


def example_to_text_and_entities(example: Dict) -> Tuple[str, List[Dict]]:
    """
    Rekonstruiert Fließtext und Entitäten aus einem BigBio-KB-Beispiel.
    """
    # 1) Text zusammensetzen
    if "passages" in example:
        parts: List[str] = []
        for p in example["passages"]:
            if isinstance(p.get("text"), list):
                parts.extend(p["text"])
            elif isinstance(p.get("text"), str):
                parts.append(p["text"])
        text = " ".join(parts)
    elif "text" in example:
        text = example["text"]
    else:
        raise ValueError("Unknown text structure")

    # 2) Gold-Entitäten: auf 5 Zielklassen mappen, Rest verwerfen
    SRC2TGT = {
        "GENEPROD": "GENE",
        "SMALL_MOLECULE": "CHEMICAL",
        "DISEASE": "DISEASE",
        "ORGANISM": "SPECIES",
        "CELL_LINE": "CELL_LINE",
    }
    DROP = {"MEASURED_VAR", "CONTROLLED_VAR", "CELL_TYPE", "TISSUE", "SUBCELLULAR", "EXP_ASSAY"}

    gold_entities: List[Dict] = []
    seen = set()  # zur Deduplizierung identischer Spans/Labels

    for ent in example.get("entities", []):
        if not ent.get("offsets"):
            continue
        start, end = ent["offsets"][0]
        raw = (ent.get("type") or ent.get("entity_type") or "").upper()

        if raw in DROP:
            continue
        mapped = SRC2TGT.get(raw)
        if not mapped:
            continue

        key = (int(start), int(end), mapped)
        if key in seen:
            continue
        seen.add(key)
        gold_entities.append({"start": int(start), "end": int(end), "label": mapped})

    return text, gold_entities


def main() -> None:
    out_path = Path("sourcedata_nlp_bigbio_kb.json")
    print("Lade Dataset: bigbio/sourcedata_nlp [sourcedata_nlp_bigbio_kb/test] ...")
    ds = load_dataset(
        "bigbio/sourcedata_nlp",
        "sourcedata_nlp_bigbio_kb",
        split="test",
        trust_remote_code=True,  # BigBio nutzt custom code
    )

    records: List[Dict] = []
    for ex in tqdm(ds, desc="Konvertiere", unit="ex"):
        text, gold_entities = example_to_text_and_entities(ex)
        record = {
            "id": ex.get("id") or ex.get("document_id") or ex.get("pmid"),
            "text": text,
            "gold_entities": gold_entities,
        }
        records.append(record)

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"✓ Fertig. Datei geschrieben: {out_path.resolve()}")


if __name__ == "__main__":
    main()
