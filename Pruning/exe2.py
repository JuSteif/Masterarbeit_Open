#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
execute.py (Evaluation-Only)

Führt N Läufe über einen JSON-Korpus aus, misst Energie/Leistung/Memory (EnergyMeter),
berechnet F1/P/R pro Klasse (F1Score.py) und schreibt pro Lauf + Average-Zeile in eine CSV.

Beispiel:
  python execute.py \
    --model ./hunflair2_pruned/model.pt \
    --json data/dev.json \
    --csv runs/dev_results.csv \
    --runs 5 \
    --device cuda \
    --debug
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Set

# ------------------------- Optionales Flair-Loading -------------------------
try:
    from flair.models.prefixed_tagger import PrefixedSequenceTagger
    HAVE_PREFIXED = True
except Exception:
    HAVE_PREFIXED = False

from flair.nn import Classifier
from flair.data import Sentence

# Satzsplitter: Segtok, sonst Default
try:
    from flair.splitter import SegtokSentenceSplitter
except Exception:
    SegtokSentenceSplitter = None  # type: ignore[assignment]
from flair.splitter import SentenceSplitter as _SentenceSplitter

# ------------------------- Lokale Module (Energy/F1) ------------------------
cur_dir = os.path.dirname(__file__)
top_dir = os.path.abspath(os.path.join(cur_dir, '..'))
if top_dir not in sys.path:
    sys.path.insert(0, top_dir)

from EnergyMeter import EnergyMeter
from F1Score import compute_f1_score_contains_bipartite

# ------------------------- Klassen & Utils ----------------------------------
CLASSES = ["GENE", "CHEMICAL", "DISEASE", "SPECIES", "CELL_LINE"]

def normalize_label(lbl: str) -> str | None:
    """Mappt HunFlair2-Labels robust auf {GENE, CHEMICAL, DISEASE, SPECIES, CELL_LINE}."""
    if not lbl:
        return None
    u = lbl.strip().upper().replace("-", "_").replace(" ", "_")
    if u in {"CELL_LINE", "CELLLINE"}: return "CELL_LINE"
    if u in {"GENE", "PROTEIN", "GENE_PROTEIN", "GENE/PROTEIN"}: return "GENE"
    if u in {"CHEMICAL", "DRUG", "COMPOUND"}: return "CHEMICAL"
    if u in {"DISEASE", "DISORDER"}: return "DISEASE"
    if u in {"SPECIES", "ORGANISM"}: return "SPECIES"
    return None

def build_splitter():
    if SegtokSentenceSplitter is not None:
        try:
            return SegtokSentenceSplitter()
        except Exception as exc:
            print(
                f"[Warn] SegtokSentenceSplitter konnte nicht initialisiert werden ({exc}). "
                "Fallback auf Standardsatzsegmentierung.",
                file=sys.stderr,
            )
    return _SentenceSplitter()

def load_tagger(model_path: str):
    """Lädt einen (Prefixed)SequenceTagger/Classifier kompatibel zum HunFlair2-Checkpoint."""
    if HAVE_PREFIXED:
        try:
            return PrefixedSequenceTagger.load(model_path)
        except Exception:
            return Classifier.load(model_path)
    return Classifier.load(model_path)

def run_hunflair_global(text: str, tagger, splitter, debug: bool=False) -> Set[Tuple[int,int,str]]:
    """
    Splitte Text in Sätze, führe Vorhersage satzweise durch,
    rechne globale Zeichen-Offsets aus und gib Entitäten als Set((start,end,label)) zurück.
    """
    sentences = splitter.split(text)

    # Robuste globale Offsets (simple Heuristik)
    global_offset = 0
    for s in sentences:
        stext = s.to_plain_string()
        found = text.find(stext, global_offset)
        if found == -1:
            found = global_offset
        s.global_offset = found
        global_offset = found + len(stext)

    tagger.predict(sentences)
    label_type = getattr(tagger, "label_type", "ner")

    if debug:
        print(f"[DEBUG] #Sätze={len(sentences)} | label_type={label_type}")

    ents: Set[Tuple[int,int,str]] = set()
    for s in sentences:
        for span in s.get_spans(label_type):
            mapped = normalize_label(span.labels[0].value if span.labels else None)
            if not mapped:
                continue
            # Flair-API: start_position / end_position sind Zeichen-Offsets (end exklusiv)
            start = s.global_offset + int(span.start_position)
            end   = s.global_offset + int(span.end_position)
            ents.add((start, end, mapped))
    return ents

def load_converted_json(json_file: str):
    with open(json_file, "r", encoding="utf-8") as f:
        return json.load(f)

# ------------------------- Evaluation (Mehrlauf) ----------------------------
def eval_mode(args):
    tagger = load_tagger(args.model)
    if args.device:
        try:
            tagger.to(args.device)
        except Exception as e:
            print(f"[Warn] Konnte Gerät nicht setzen: {e}. Nutze Default.", file=sys.stderr)

    splitter = build_splitter()
    print(f"Splitter: {splitter.__class__.__name__} | Modell: {args.model}")

    header = [
        "Run", "Runtime (s)", "CPU Energy (J)", "GPU Energy (J)",
        "CPU Power (avg, W)", "GPU Power (avg, W)", "GPU Power (max, W)",
        "CPU RAM (avg, MB)", "GPU VRAM (avg, MB)", "CPU RAM (max, MB)", "GPU VRAM (max, MB)"
    ]
    for c in CLASSES:
        header += [f"{c}_F1", f"{c}_P", f"{c}_R"]
    header += ["MacroF1"]

    rows: List[List[str]] = []
    json_path = args.json

    for run in range(1, args.runs + 1):
        corpus = load_converted_json(json_path)
        if args.debug:
            print(f"[DEBUG] Run {run}/{args.runs} | Beispiele: {len(corpus)}")

        with EnergyMeter() as meter:
            for i, entry in enumerate(corpus, start=1):
                if args.debug and (i == 1 or i % max(1, len(corpus)//10) == 0):
                    pct = 100.0 * i / max(1, len(corpus))
                    print(f"[DEBUG] Progress: {i}/{len(corpus)} ({pct:.1f}%)")
                text = entry.get("text", "") or ""
                preds = run_hunflair_global(text, tagger, splitter, debug=False)
                entry["pred_entities"] = list(preds)

        # Metriken je Klasse
        class_metrics: Dict[str, Tuple[float, float, float]] = {}
        f1s: List[float] = []
        for c in CLASSES:
            f1, p, r = compute_f1_score_contains_bipartite(corpus, c)
            class_metrics[c] = (f1, p, r)
            f1s.append(f1)
        macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

        row = [
            run,
            f"{meter.runtime:.4f}",
            f"{getattr(meter, 'cpu_energy', 0.0):.6f}",
            f"{getattr(meter, 'gpu_energy', 0.0):.6f}",
            f"{getattr(meter, 'cpu_power_avg', 0.0):.6f}",
            f"{getattr(meter, 'gpu_power_avg', 0.0):.6f}",
            f"{getattr(meter, 'gpu_power_max', 0.0):.6f}",
            f"{getattr(meter, 'cpu_memory_avg', 0.0):.2f}",
            f"{getattr(meter, 'gpu_memory_avg', 0.0):.2f}",
            f"{getattr(meter, 'cpu_memory_max', 0.0):.2f}",
            f"{getattr(meter, 'gpu_memory_max', 0.0):.2f}",
        ]
        for c in CLASSES:
            f1, p, r = class_metrics[c]
            row += [f"{f1:.4f}", f"{p:.4f}", f"{r:.4f}"]
        row += [f"{macro_f1:.4f}"]
        rows.append(row)

        # Konsolen-Kurzbericht
        class_str = " | ".join([f"{c}: F1 {class_metrics[c][0]:.3f} (P {class_metrics[c][1]:.3f}/R {class_metrics[c][2]:.3f})"
                                for c in CLASSES])
        print(f"Run {run:2d} | Runtime {meter.runtime:.2f}s | {class_str} | MacroF1 {macro_f1:.3f}")

    # Averages über alle Runs
    header_index = {h: i for i, h in enumerate(header)}
    def avg(col_name: str) -> float:
        idx = header_index[col_name]
        vals = [float(r[idx]) for r in rows]
        return sum(vals) / len(vals) if vals else 0.0

    avg_row = ["Average",
               f"{avg('Runtime (s)'):.4f}",
               f"{avg('CPU Energy (J)'):.6f}",
               f"{avg('GPU Energy (J)'):.6f}",
               f"{avg('CPU Power (avg, W)'):.6f}",
               f"{avg('GPU Power (avg, W)'):.6f}",
               f"{avg('GPU Power (max, W)'):.6f}",
               f"{avg('CPU RAM (avg, MB)'):.2f}",
               f"{avg('GPU VRAM (avg, MB)'):.2f}",
               f"{avg('CPU RAM (max, MB)'):.2f}",
               f"{avg('GPU VRAM (max, MB)'):.2f}"]
    for c in CLASSES:
        avg_row += [f"{avg(f'{c}_F1'):.4f}", f"{avg(f'{c}_P'):.4f}", f"{avg(f'{c}_R'):.4f}"]
    avg_row += [f"{avg('MacroF1'):.4f}"]

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
        writer.writerow(avg_row)

    print(f"✓ Evaluation gespeichert: {out.resolve()}")

# ------------------------- CLI ---------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="HunFlair2 Evaluation (EnergyMeter & F1Score).")
    ap.add_argument("--json", required=True, help="Pfad zu Eingabe-JSON (Array von Records).")
    ap.add_argument("--csv", required=True, help="Pfad zur Output-CSV.")
    ap.add_argument("--runs", type=int, default=1, help="Anzahl der Läufe.")
    ap.add_argument("--model", default="hunflair/hunflair2-ner",
                    help="HF-Model-ID oder Pfad zu Flair-Tagger (z. B. ./hunflair2_pruned/model.pt).")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None,
                    help="Optional 'cpu' oder 'cuda' erzwingen.")
    ap.add_argument("--debug", action="store_true", help="Zusätzliche Debug-Ausgaben.")
    ap.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batchgröße für Kalibrierung und optionales Inferenzdumping.",
    )
    args = ap.parse_args()

    if args.runs < 1:
        print("[Fehler] --runs muss >= 1 sein.", file=sys.stderr)
        sys.exit(1)

    print(f"Starte Evaluations-Modus | runs={args.runs} | json={args.json} | csv={args.csv}")
    eval_mode(args)

if __name__ == "__main__":
    main()
