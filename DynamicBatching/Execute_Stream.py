#!/usr/bin/env python3
import csv
import json
import argparse
import os
import sys
import threading
import queue
from pathlib import Path
import time

from flair.nn import Classifier

# Optionaler Prefixed-Loader
try:
    from flair.models.prefixed_tagger import PrefixedSequenceTagger

    HAVE_PREFIXED = True
except Exception:
    HAVE_PREFIXED = False

from flair.splitter import NewlineSentenceSplitter, SegtokSentenceSplitter

# --- lokale Imports ---
cur_dir = os.path.dirname(__file__)
top_dir = os.path.abspath(os.path.join(cur_dir, '..'))
if top_dir not in sys.path:
    sys.path.insert(0, top_dir)

from EnergyMeter import EnergyMeter
from F1Score import compute_f1_score_contains_bipartite

CLASSES = ["GENE", "CHEMICAL", "DISEASE", "SPECIES", "CELL_LINE"]


def normalize_label(lbl: str) -> str | None:
    if not lbl: return None
    u = lbl.strip().upper().replace("-", "_").replace(" ", "_")
    if u in {"CELL_LINE", "CELLLINE"}: return "CELL_LINE"
    if u in {"GENE", "PROTEIN", "GENE_PROTEIN", "GENE/PROTEIN"}: return "GENE"
    if u in {"CHEMICAL", "DRUG", "COMPOUND"}: return "CHEMICAL"
    if u in {"DISEASE", "DISORDER"}: return "DISEASE"
    if u in {"SPECIES", "ORGANISM"}: return "SPECIES"
    return None


def load_converted_json(json_file: str):
    with open(json_file, "r", encoding="utf-8") as f:
        return json.load(f)


def build_splitter():
    try:
        return SegtokSentenceSplitter(), "SegTok"
    except Exception:
        return NewlineSentenceSplitter(), "Newline"


def run_threaded_dynamic_inference(corpus, tagger, splitter, max_tokens, max_sentences):
    """
    Producer-Consumer Pattern:
    - Thread 1 (Producer): Splittet Text und erstellt dynamische Batches (nach Token-Limit).
    - Thread 2 (Main/GPU): Führt Inferenz auf den Batches aus.
    Kein globales Smart-Bucketing, sondern klassisches Streaming.
    """
    label_type = getattr(tagger, "label_type", "ner")
    predictions = [set() for _ in corpus]

    # Queue limitiert auf 10 Batches, damit der RAM nicht voll läuft,
    # falls die GPU langsamer ist als die CPU.
    batch_queue = queue.Queue(maxsize=10)

    # --- Producer Thread (CPU Work) ---
    def producer():
        current_batch = []
        current_tokens = 0

        limit_tokens = max_tokens if max_tokens > 0 else 999999
        limit_sents = max_sentences if max_sentences > 0 else 999999

        for idx, entry in enumerate(corpus):
            text = entry.get("text", "")
            if not text: continue

            # Text splitten
            sents = splitter.split(text)
            global_offset = 0

            for sent in sents:
                plain = sent.to_plain_string()
                found = text.find(plain, global_offset)
                if found == -1: found = global_offset

                # Metadaten anhängen
                setattr(sent, "_entry_idx", idx)
                setattr(sent, "_global_offset", found)
                sent_len = len(sent)

                # Check Limits: Ist der Batch voll?
                # Wenn ja, ab in die Queue
                if current_batch and (
                        (current_tokens + sent_len > limit_tokens) or
                        (len(current_batch) >= limit_sents)
                ):
                    batch_queue.put(current_batch)
                    current_batch = []
                    current_tokens = 0

                current_batch.append(sent)
                current_tokens += sent_len
                global_offset = found + len(plain)

        # Letzten Batch senden
        if current_batch:
            batch_queue.put(current_batch)

        # Ende signalisieren
        batch_queue.put(None)

    # Thread starten
    t = threading.Thread(target=producer, daemon=True)
    t.start()

    print(f"Streaming Dynamic Batching (Threaded) | Tokens: {max_tokens} | MaxSents: {max_sentences}...")

    # --- Consumer Loop (GPU Work) ---
    total_processed = 0
    while True:
        batch = batch_queue.get()
        if batch is None:
            break  # Fertig

        # Kleiner Performance-Trick: Sortieren NUR innerhalb des aktuellen Batches.
        # Das ist kein "Smart Bucketing" (global), sondern lokales Optimieren.
        # Verhindert, dass ein kurzer Satz unnötig auf die Länge eines langen Satzes im gleichen Batch gepadded wird.
        batch.sort(key=lambda s: len(s), reverse=True)

        tagger.predict(batch, verbose=False)
        total_processed += len(batch)
        print(f"  Processed {total_processed} sentences...", end="\r")

        # Ergebnisse extrahieren
        for sent in batch:
            e_idx = getattr(sent, "_entry_idx")
            base_offset = getattr(sent, "_global_offset")

            for span in sent.get_spans(label_type):
                mapped = normalize_label(span.labels[0].value)
                if mapped:
                    predictions[e_idx].add((base_offset + span.start_position,
                                            base_offset + span.end_position,
                                            mapped))
            # Speicher freigeben
            sent.clear_embeddings()

    t.join()
    print("\nFertig.")

    # In Korpus schreiben
    for entry, preds in zip(corpus, predictions):
        entry["pred_entities"] = list(preds)


def resolve_model_path(model_path: str) -> str:
    path = Path(model_path)
    if not path.exists() or path.is_file():
        return str(path)
    for candidate in ("best-model.pt", "final-model.pt", "pytorch_model.bin"):
        c = path / candidate
        if c.exists(): return str(c)
    return str(path)


def load_tagger(model_path: str):
    resolved = resolve_model_path(model_path)
    if HAVE_PREFIXED:
        return PrefixedSequenceTagger.load(resolved)
    return Classifier.load(resolved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Input-JSON")
    ap.add_argument("--csv", required=True, help="Output-CSV")
    ap.add_argument("--model", default="./models/hunflair2-ner")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])

    # Wichtige Parameter für Dynamic Batching
    ap.add_argument("--max_tokens_per_batch", type=int, default=8000,
                    help="Max Tokens pro Batch (z.B. 8000 für 12GB VRAM, 16000 für 24GB)")
    ap.add_argument("--max_sentences_per_batch", type=int, default=256,
                    help="Max Sätze pro Batch (Limitierung für CPU-Overhead)")

    args = ap.parse_args()

    tagger = load_tagger(args.model)
    if args.device:
        try:
            tagger.to(args.device)
        except Exception:
            pass

    splitter, splitter_name = build_splitter()
    print(f"Splitter: {splitter_name} | Modell: {args.model}")

    header = [
        "Run", "Runtime (s)", "CPU Energy (J)", "GPU Energy (J)",
        "CPU Power (avg, W)", "GPU Power (avg, W)", "GPU Power (max, W)",
        "CPU RAM (avg, MB)", "GPU VRAM (avg, MB)", "CPU RAM (max, MB)", "GPU VRAM (max, MB)",
    ]
    for c in CLASSES: header += [f"{c}_F1", f"{c}_P", f"{c}_R"]
    header += ["MacroF1"]

    rows = []
    for run in range(1, args.runs + 1):
        print(f"Run: {run}")
        corpus = load_converted_json(args.json)

        with EnergyMeter() as meter:
            run_threaded_dynamic_inference(
                corpus,
                tagger,
                splitter,
                args.max_tokens_per_batch,
                args.max_sentences_per_batch
            )

        class_metrics = {}
        f1s = []
        for c in CLASSES:
            f1, p, r = compute_f1_score_contains_bipartite(corpus, c)
            class_metrics[c] = (f1, p, r)
            f1s.append(f1)
        macro = sum(f1s) / len(f1s) if f1s else 0.0

        row = [
            run,
            f"{meter.runtime:.4f}",
            f"{meter.cpu_energy:.6f}",
            f"{meter.gpu_energy:.6f}",
            f"{getattr(meter, 'cpu_power_avg', 0):.6f}",
            f"{getattr(meter, 'gpu_power_avg', 0):.6f}",
            f"{getattr(meter, 'gpu_power_max', 0):.6f}",
            f"{getattr(meter, 'cpu_memory_avg', 0):.2f}",
            f"{getattr(meter, 'gpu_memory_avg', 0):.2f}",
            f"{getattr(meter, 'cpu_memory_max', 0):.2f}",
            f"{getattr(meter, 'gpu_memory_max', 0):.2f}",
        ]
        for c in CLASSES:
            f1, p, r = class_metrics[c]
            row += [f"{f1:.4f}", f"{p:.4f}", f"{r:.4f}"]
        row += [f"{macro:.4f}"]
        rows.append(row)

        print(f"Run {run} done. Runtime: {meter.runtime:.2f}s | MacroF1: {macro:.3f}")

    def avg(col_idx):
        vals = [float(r[col_idx]) for r in rows]
        return sum(vals) / len(vals) if vals else 0.0

    # Indizes ermitteln
    idx_runtime = header.index("Runtime (s)")
    idx_cpuE    = header.index("CPU Energy (J)")
    idx_gpuE    = header.index("GPU Energy (J)")
    idx_cpuP    = header.index("CPU Power (avg, W)")
    idx_gpuP    = header.index("GPU Power (avg, W)")
    idx_gpuPmx  = header.index("GPU Power (max, W)")
    idx_cpuMem  = header.index("CPU RAM (avg, MB)")
    idx_gpuMem  = header.index("GPU VRAM (avg, MB)")
    idx_cpuMem_max = header.index("CPU RAM (max, MB)")
    idx_gpuMem_max = header.index("GPU VRAM (max, MB)")
    class_idx = {c: (header.index(f"{c}_F1"), header.index(f"{c}_P"), header.index(f"{c}_R")) for c in CLASSES}
    idx_macro   = header.index("MacroF1")

    avg_row = ["Average",
               f"{avg(idx_runtime):.4f}",
               f"{avg(idx_cpuE):.4f}",
               f"{avg(idx_gpuE):.4f}",
               f"{avg(idx_cpuP):.4f}",
               f"{avg(idx_gpuP):.4f}",
               f"{avg(idx_gpuPmx):.4f}",
               f"{avg(idx_cpuMem):.2f}",
               f"{avg(idx_gpuMem):.2f}",
               f"{avg(idx_cpuMem_max):.2f}",
               f"{avg(idx_gpuMem_max):.2f}"]
    for c in CLASSES:
        i_f1, i_p, i_r = class_idx[c]
        avg_row += [f"{avg(i_f1):.4f}", f"{avg(i_p):.4f}", f"{avg(i_r):.4f}"]
    avg_row += [f"{avg(idx_macro):.4f}"]

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
        writer.writerow(avg_row)

    print(f"✓ Gespeichert: {out.resolve()}")


if __name__ == "__main__":
    main()