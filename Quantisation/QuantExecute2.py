#!/usr/bin/env python3
import csv
import json
import argparse
import os
import sys
from pathlib import Path

import torch
import torchao.quantization

# Wichtig: Flair Imports
from flair.data import Sentence
from flair.models import SequenceTagger
from flair.embeddings import TransformerWordEmbeddings
from flair.embeddings.base import load_embeddings
from flair.splitter import SentenceSplitter

# --- Setup Imports ---
try:
    from flair.splitter import SegtokSentenceSplitter

    HAVE_SEGTOK = True
except Exception:
    HAVE_SEGTOK = False

# --- Lokale Imports ---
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
    if HAVE_SEGTOK:
        return SegtokSentenceSplitter()
    return SentenceSplitter()


def resolve_model_path(model_path: str) -> str:
    base_dir = Path(__file__).resolve().parent
    path = Path(model_path)
    if not path.exists():
        candidate = base_dir / path
        if candidate.exists():
            path = candidate
    if path.is_dir():
        for fname in ("model.pt", "final-model.pt", "best-model.pt"):
            candidate = path / fname
            if candidate.is_file():
                return str(candidate)
    return str(path)


def load_tagger_forced_assign(model_path: str, device_str: str):
    """
    Lädt ein Flair Modell und erzwingt strikte Device-Gleichheit für assign=True.
    """
    resolved_path = resolve_model_path(model_path)

    # 1. Erstelle ein konkretes Device-Objekt.
    # Das verhindert den "cuda" vs "cuda:0" Konflikt.
    if device_str == "cuda" and torch.cuda.is_available():
        target_device = torch.device("cuda:0")
    else:
        target_device = torch.device(device_str)

    print(f"Lade Checkpoint: {resolved_path} auf {target_device}...", file=sys.stderr)

    # 2. State Dict laden (direkt auf das target_device)
    state = torch.load(resolved_path, map_location=target_device, weights_only=False)

    if "instance_parameters" in state:
        del state["instance_parameters"]

    # 3. Embeddings fixen (Dict -> Objekt)
    embeddings = state.get("embeddings")
    if isinstance(embeddings, dict):
        print("Konvertiere Embeddings-Dictionary in Objekt...", file=sys.stderr)
        embeddings = load_embeddings(embeddings)

    # 4. Modell initialisieren
    tagger = SequenceTagger(
        embeddings=embeddings,
        tag_dictionary=state.get("tag_dictionary"),
        tag_type=state.get("tag_type"),
        use_crf=state.get("use_crf"),
        use_rnn=state.get("use_rnn"),
        rnn_layers=state.get("rnn_layers"),
        hidden_size=state.get("hidden_size"),
        dropout=state.get("use_dropout", 0.0),
        word_dropout=state.get("use_word_dropout", 0.0),
        locked_dropout=state.get("use_locked_dropout", 0.0),
        rnn_type=state.get("rnn_type", "LSTM"),
        reproject_embeddings=state.get("reproject_embeddings", True),
        loss_weights=state.get("weight_dict"),
        tag_format=state.get("tag_format", "BIOES"),
        train_initial_hidden_state=state.get("train_initial_hidden_state", False),
        init_from_state_dict=True
    )

    # 5. Modell-Container auf das exakte Device schieben
    tagger.to(target_device)

    # 6. State Dict vorbereiten
    if "state_dict" in state:
        state_dict = state["state_dict"]
    else:
        state_dict = state

    if tagger.use_crf and "transitions" in state_dict and "crf.transitions" not in state_dict:
        state_dict["crf.transitions"] = state_dict["transitions"]

    # 7. CRITICAL FIX: Alle Tensoren im State-Dict explizit auf das target_device mappen.
    # Selbst wenn sie da schon sind, vereinheitlicht das die Metadaten ("cuda" -> "cuda:0").
    print("Synchronisiere State-Dict Devices für assign=True...", file=sys.stderr)
    from torchao.dtypes import AffineQuantizedTensor

    sanitized_state_dict = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            # Bei AffineQuantizedTensor ist .to() manchmal tricky, aber map_location oben
            # sollte die Arbeit erledigt haben. Wir setzen es sicherheitshalber nicht nochmal,
            # wenn es schon passt, um torchao-Logik nicht zu stören.
            # ABER: Bei normalen Tensoren müssen wir es erzwingen.
            if v.device != target_device:
                sanitized_state_dict[k] = v.to(target_device)
            else:
                sanitized_state_dict[k] = v
        else:
            sanitized_state_dict[k] = v

    # Da Int4-Tensoren oft Probleme mit .to() haben, vertrauen wir darauf,
    # dass map_location=target_device beim load() korrekt war.
    # Der Fehler entsteht oft nur bei Metadaten. Wir versuchen es jetzt mit dem Original-Dict,
    # da wir map_location=target_device oben strikt gesetzt haben.

    print("Wende state_dict an...", file=sys.stderr)
    try:
        tagger.load_state_dict(sanitized_state_dict, assign=True, strict=False)
    except Exception as e:
        print(f"Fehler bei load_state_dict: {e}", file=sys.stderr)
        raise e

    return tagger


def run_hunflair_global(text: str, tagger, splitter, *, max_sentences_per_batch: int = 16):
    sentences = splitter.split(text)
    global_offset = 0
    for s in sentences:
        stext = s.to_plain_string()
        found = text.find(stext, global_offset)
        if found == -1: found = global_offset
        s.global_offset = found
        global_offset = found + len(stext)

    label_type = getattr(tagger, "label_type", "ner")

    if sentences:
        tagger.predict(sentences, mini_batch_size=max_sentences_per_batch, verbose=False)

    ents = set()
    for s in sentences:
        for span in s.get_spans(label_type):
            mapped = normalize_label(span.labels[0].value if span.labels else None)
            if mapped:
                start = s.global_offset + int(span.start_position)
                end = s.global_offset + int(span.end_position)
                ents.add((start, end, mapped))
    return ents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="merged_biomed_ner.json")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-sentences-per-batch", type=int, default=16)
    args = ap.parse_args()

    # Device String
    device_str = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")

    tagger = load_tagger_forced_assign(args.model, device_str)
    splitter = build_splitter()

    print(f"Modell geladen. Start Evaluation auf {device_str}...")

    header = [
        "Run", "Runtime (s)", "CPU Energy (J)", "GPU Energy (J)",
        "CPU Power (avg, W)", "GPU Power (avg, W)", "GPU Power (max, W)",
        "CPU RAM (avg, MB)", "GPU VRAM (avg, MB)", "CPU RAM (max, MB)", "GPU VRAM (max, MB)",
    ]
    for c in CLASSES:
        header += [f"{c}_F1", f"{c}_P", f"{c}_R"]
    header += ["MacroF1"]

    rows = []

    print("Warmup...", end="\r")
    try:
        run_hunflair_global("Warmup sentence.", tagger, splitter)
    except Exception as e:
        print(f"\nWarmup warning: {e}")

    for run in range(1, args.runs + 1):
        print(f"Run {run}/{args.runs}")
        json_path = os.path.join(cur_dir, args.json)
        corpus = load_converted_json(json_path)

        with EnergyMeter() as meter:
            for i, entry in enumerate(corpus):
                print(f"Progress: {i / len(corpus) * 100:.1f}%", end='\r')
                preds = run_hunflair_global(
                    entry.get("text", ""),
                    tagger,
                    splitter,
                    max_sentences_per_batch=args.max_sentences_per_batch,
                )
                entry["pred_entities"] = list(preds)
            print(" " * 20, end='\r')

        class_metrics = {}
        f1s = []
        for c in CLASSES:
            f1, p, r = compute_f1_score_contains_bipartite(corpus, c)
            class_metrics[c] = (f1, p, r)
            f1s.append(f1)
        macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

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
            val = class_metrics[c]
            row += [f"{val[0]:.4f}", f"{val[1]:.4f}", f"{val[2]:.4f}"]
        row += [f"{macro_f1:.4f}"]
        rows.append(row)
        print(f"Run {run}: Runtime {meter.runtime:.2f}s | MacroF1 {macro_f1:.3f}")

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Fertig. Ergebnisse in {out}")


if __name__ == "__main__":
    main()