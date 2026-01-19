#!/usr/bin/env python3
"""
Export tmVar v3 (BigBio KB) – Test-Split – nach JSON mit Mapping auf {GENE, SPECIES}.
Verwirf Mutations-Typen (SNP/DNAMutation/ProteinMutation/...).
Ausgabe: tmvar_v3_bigbio_kb.json
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from datasets import load_dataset
from tqdm.auto import tqdm

# Mapping & Drop-Listen
RAW2TGT = {
    "Gene": "GENE",
    "Species": "SPECIES",
    "Protein": "GENE"
}
DROP = {
    "SNP", "DNAMutation", "ProteinMutation",
    "RNA", "RNASequence", "Allele", "CopyNumberVariant"
}

def _join_passages(example: Dict) -> str:
    """Sichere Text-Rekonstruktion aus BigBio-KB-Passages."""
    text_parts: List[str] = []
    for p in example.get("passages", []) or []:
        t = p.get("text")
        if isinstance(t, list):
            text_parts.extend([s for s in t if isinstance(s, str)])
        elif isinstance(t, str):
            text_parts.append(t)
    if not text_parts and "text" in example and isinstance(example["text"], str):
        text_parts.append(example["text"])
    return " ".join(text_parts).strip()

def _map_entities(example: Dict) -> List[Dict]:
    """Mappt auf {GENE, SPECIES} und wirft andere Typen weg; dedupliziert identische Spans."""
    out: List[Dict] = []
    seen = set()
    for ent in example.get("entities", []) or []:
        offs = ent.get("offsets")
        if not offs or not isinstance(offs, list) or not offs[0]:
            continue
        start, end = offs[0]
        raw = (ent.get("type") or ent.get("entity_type") or "").strip()
        if raw in DROP:
            continue
        mapped = RAW2TGT.get(raw)
        if not mapped:
            continue
        key = (int(start), int(end), mapped)
        if key in seen:
            continue
        seen.add(key)
        out.append({"start": int(start), "end": int(end), "label": mapped})
    return out

def example_to_text_and_entities(example: Dict) -> Tuple[str, List[Dict]]:
    """
    Gibt IMMER (text, gold_entities) zurück – nie None.
    """
    text = _join_passages(example)
    ents = _map_entities(example)
    return text, ents

def main() -> None:
    out_path = Path("tmvar_v3_bigbio_kb.json")
    print("Lade Dataset: bigbio/tmvar_v3 [tmvar_v3_bigbio_kb/test] ...")
    ds = load_dataset(
        "bigbio/tmvar_v3", "tmvar_v3_bigbio_kb", split="test", trust_remote_code=True
    )

    records: List[Dict] = []
    skipped = 0
    for ex in tqdm(ds, desc="Konvertiere", unit="ex"):
        try:
            text, gold_entities = example_to_text_and_entities(ex)
        except Exception as e:
            skipped += 1
            # Falls du debuggen willst: print(f"Skip wegen Fehler: {e}")
            continue

        record = {
            "id": ex.get("id") or ex.get("document_id") or ex.get("pmid"),
            "text": text if text is not None else "",
            "gold_entities": gold_entities if gold_entities is not None else [],
        }
        records.append(record)

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"✓ Fertig. Datei geschrieben: {out_path.resolve()}")
    if skipped:
        print(f"⚠️  Übersprungene Beispiele wegen Fehlern: {skipped}")

if __name__ == "__main__":
    main()
