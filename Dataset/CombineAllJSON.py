#!/usr/bin/env python3
import json
import random
import argparse
import sys
from pathlib import Path

# Deine Dateien (wie angegeben)
files = [
    "medmentions_st21pv_bigbio_kb.json",
    "sourcedata_nlp_bigbio_kb.json",
    "tmvar_v3_bigbio_kb.json",
    "verspoor_2013_bigbio_kb.json",
]

def load_json_array(path: Path):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} enthält kein JSON-Array.")
    return data

def main(seed: int, out_path: Path):
    merged = []
    for fp in files:
        p = Path(fp)
        try:
            records = load_json_array(p)
            merged.extend(records)
        except Exception as e:
            print(f"⚠️  Datei übersprungen ({p}): {e}", file=sys.stderr)

    # reproduzierbar mischen
    rng = random.Random(seed)
    rng.shuffle(merged)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"✓ {len(merged)} Records -> {out_path.resolve()} (Seed={seed})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge NER-JSONs und mische Reihenfolge reproduzierbar.")
    parser.add_argument("--seed", type=int, default=42, help="Seed für das Shuffling (Default: 42)")
    parser.add_argument("--out", type=Path, default=Path("merged_biomed_ner.json"),
                        help="Ausgabedatei (Default: merged_biomed_ner.json)")
    args = parser.parse_args()
    main(args.seed, args.out)
