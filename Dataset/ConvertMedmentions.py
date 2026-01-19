#!/usr/bin/env python3
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from datasets import load_dataset
from tqdm.auto import tqdm

# Map UMLS STY (TUI) -> deine Zielklassen
TUI_TO_LABEL = {
    # SPECIES
    "T005": "SPECIES",   # Virus
    "T007": "SPECIES",   # Bacterium
    "T204": "SPECIES",   # Eukaryote
    # CHEMICAL
    "T103": "CHEMICAL",  # Chemical
    # (Optional für andere Korpora, in MedMentions ST21pv nicht vorhanden:)
    "T028": "GENE",      # Gene or Genome
    "T047": "DISEASE",   # Disease or Syndrome
    # "CELL_LINE" hat keinen eigenen UMLS-STY; kommt i.d.R. aus anderen Schemata (z.B. Cellosaurus).
}

def map_label(tui: str) -> Optional[str]:
    return TUI_TO_LABEL.get(tui)

def example_to_text_and_entities(example: Dict) -> Tuple[str, List[Dict]]:
    # 1) Text zusammenbauen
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

    # 2) Entitäten: nur erste Span-Offset, Label auf Zielklassen mappen
    gold_entities: List[Dict] = []
    for ent in example.get("entities", []):
        if ent.get("offsets"):
            start, end = ent["offsets"][0]
            tui = ent.get("type") or ent.get("entity_type")  # z.B. "T033"
            mapped = map_label(str(tui))
            if mapped is None:
                continue  # nicht in {GENE, SPECIES, DISEASE, CELL_LINE, CHEMICAL} -> überspringen
            gold_entities.append({"start": int(start), "end": int(end), "label": mapped})
    return text, gold_entities

def main() -> None:
    out_path = Path("medmentions_st21pv_bigbio_kb.json")
    print("Lade bigbio/medmentions [medmentions_st21pv_bigbio_kb/test] ...")
    ds = load_dataset(
        "bigbio/medmentions",
        "medmentions_st21pv_bigbio_kb",
        split="test",
        trust_remote_code=True,
    )

    kept, dropped = 0, 0
    records: List[Dict] = []
    i = 0
    for ex in tqdm(ds, desc="Konvertiere", unit="ex"):
        text, ents = example_to_text_and_entities(ex)
        kept += len(ents)
        # Dropped = alle Entities minus ents mit Mapping
        dropped += max(0, len(ex.get("entities", [])) - len(ents))
        record = {
            "id": i,
            "text": text,
            "gold_entities": ents,
        }
        # optional: nur Sätze mit mindestens einer gemappten Entität behalten
        # if not ents: continue
        records.append(record)

        i += 1

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"✓ Fertig: {out_path.resolve()}")
    print(f"   Gemappte Entitäten: {kept} | Verworfen (ohne Mapping): {dropped}")

if __name__ == "__main__":
    main()
