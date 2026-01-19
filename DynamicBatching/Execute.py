#!/usr/bin/env python3
import csv
import json
import argparse
import os
import sys
from pathlib import Path

from flair.nn import Classifier

# Optionaler Prefixed-Loader (falls vorhanden)
try:
    from flair.models.prefixed_tagger import PrefixedSequenceTagger
    HAVE_PREFIXED = True
except Exception:
    HAVE_PREFIXED = False

# SciSpaCy-Splitter, sonst Fallback
from flair.splitter import NewlineSentenceSplitter, SegtokSentenceSplitter

# --- lokale Imports (EnergyMeter, F1Score) ---
cur_dir = os.path.dirname(__file__)
top_dir = os.path.abspath(os.path.join(cur_dir, '..'))
if top_dir not in sys.path:
    sys.path.insert(0, top_dir)

from EnergyMeter import EnergyMeter
from F1Score import compute_f1_score_contains_bipartite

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
    return None  # alles andere verwerfen

def load_converted_json(json_file: str):
    with open(json_file, "r", encoding="utf-8") as f:
        return json.load(f)

def build_splitter():
    try:
        return SegtokSentenceSplitter(), "SegTok"
    except Exception as exc:
        print(f"Warnung: Konnte SegtokSentenceSplitter nicht initialisieren ({exc}). Fallback auf Newline.")
    return NewlineSentenceSplitter(), "Newline"

def _annotate_sentences_for_entry(entry_idx: int, text: str, splitter):
    """
    Zerlegt einen Eintrag in Sätze und annotiert jeden Satz mit globalem Offset,
    Dokument-Index sowie vorberechneter Token-Anzahl.
    """
    sentences = splitter.split(text)
    global_offset = 0
    annotated = []
    for sent in sentences:
        plain = sent.to_plain_string()
        found = text.find(plain, global_offset)
        if found == -1:
            found = global_offset
        setattr(sent, "_entry_idx", entry_idx)
        setattr(sent, "_global_offset", found)
        setattr(sent, "_token_count", max(len(sent), 1))
        global_offset = found + len(plain)
        annotated.append(sent)
    return annotated


def build_corpus_sentences(corpus, splitter):
    """Bereitet alle Sätze im Korpus vor und versieht sie mit den nötigen Metadaten."""
    all_sentences = []
    for idx, entry in enumerate(corpus):
        text = entry.get("text", "")
        all_sentences.extend(_annotate_sentences_for_entry(idx, text, splitter))
    return all_sentences


def iter_dynamic_batches(sentences, max_tokens, max_sentences):
    """
    Erzeugt Batches, deren Anzahl an Tokens und Sätzen die gesetzten Limits nicht überschreiten.
    Ein Limit von <= 0 bedeutet 'unbegrenzt'.
    """
    max_tokens = max_tokens or 0
    max_sentences = max_sentences or 0

    batch = []
    token_count = 0
    for sent in sentences:
        sent_tokens = getattr(sent, "_token_count", max(len(sent), 1))

        def limit_reached():
            if not batch:
                return False
            if max_tokens > 0 and (token_count + sent_tokens) > max_tokens:
                return True
            if max_sentences > 0 and len(batch) >= max_sentences:
                return True
            return False

        if limit_reached():
            yield batch
            batch = []
            token_count = 0

        if max_tokens > 0 and sent_tokens > max_tokens:
            # Satz ist größer als das Tokenlimit -> eigener Batch
            if batch:
                yield batch
                batch = []
                token_count = 0
            yield [sent]
            continue

        batch.append(sent)
        token_count += sent_tokens

    if batch:
        yield batch


def run_dynamic_inference(corpus, tagger, splitter, max_tokens, max_sentences):
    """
    Führt die HunFlair-Vorhersage über dynamische Batches aus und schreibt die Ergebnisse in den Korpus.
    """
    sentences = build_corpus_sentences(corpus, splitter)
    if not sentences:
        for entry in corpus:
            entry["pred_entities"] = []
        return

    label_type = getattr(tagger, "label_type", "ner")
    predictions = [set() for _ in corpus]
    total_sentences = len(sentences)
    processed = 0

    print(
        f"Dynamic batching: {total_sentences} sentences | "
        f"max_tokens={max_tokens or '∞'} | max_sentences={max_sentences or '∞'}"
    )
    for batch_idx, batch in enumerate(iter_dynamic_batches(sentences, max_tokens, max_sentences), start=1):
        tagger.predict(batch)
        processed += len(batch)
        for sent in batch:
            entry_idx = getattr(sent, "_entry_idx", None)
            if entry_idx is None:
                continue
            base_offset = getattr(sent, "_global_offset", 0)
            for span in sent.get_spans(label_type):
                mapped = normalize_label(span.labels[0].value if span.labels else None)
                if not mapped:
                    continue
                start = base_offset + int(span.start_position)
                end = base_offset + int(span.end_position)
                predictions[entry_idx].add((start, end, mapped))
            sent.clear_embeddings()
        print(f"  Batch {batch_idx:5d}: {processed}/{total_sentences} sentences processed", end="\r", flush=True)
    print()

    for entry, preds in zip(corpus, predictions):
        entry["pred_entities"] = list(preds)

def resolve_model_path(model_path: str) -> str:
    """
    Flair erwartet häufig eine konkrete Modelldatei. Wenn nur ein Ordner angegeben wird,
    versuche einige typische Dateinamen zu finden (z.B. pytorch_model.bin).
    """
    path = Path(model_path)
    if not path.exists() or path.is_file():
        return str(path)

    for candidate in ("best-model.pt", "final-model.pt", "pytorch_model.bin"):
        candidate_path = path / candidate
        if candidate_path.exists():
            return str(candidate_path)

    return str(path)


def load_tagger(model_path: str):
    resolved = resolve_model_path(model_path)
    if HAVE_PREFIXED:
        return PrefixedSequenceTagger.load(resolved)
    return Classifier.load(resolved)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="Input-JSON (Array von Records)")
    ap.add_argument("--csv", required=True, help="Output-CSV")
    ap.add_argument("--model", default="./models/hunflair2-ner", help="Lokaler Ordner oder Repo-ID")
    ap.add_argument("--runs", type=int, default=10, help="Wiederholungen")
    ap.add_argument("--device", default=None, choices=[None, "cpu", "cuda"], help="Optional .to(device)")
    ap.add_argument("--max_tokens_per_batch", type=int, default=5000,
                    help="Maximale Anzahl Tokens pro dynamischem Batch (<=0 deaktiviert)")
    ap.add_argument("--max_sentences_per_batch", type=int, default=64,
                    help="Maximale Anzahl Sätze pro Batch (<=0 deaktiviert)")
    args = ap.parse_args()

    tagger = load_tagger(args.model)
    if args.device:
        try:
            tagger.to(args.device)
        except Exception as e:
            print(f"Warnung: Konnte Gerät nicht setzen ({e}). Nutze Default.")

    splitter, splitter_name = build_splitter()
    print(f"Splitter: {splitter_name} | Modell: {args.model}")

    # CSV-Header bauen: Laufzeit/Energie + pro Klasse F1/P/R + Macro-F1
    header = [
        "Run", "Runtime (s)", "CPU Energy (J)", "GPU Energy (J)",
        "CPU Power (avg, W)", "GPU Power (avg, W)", "GPU Power (max, W)",
        "CPU RAM (avg, MB)", "GPU VRAM (avg, MB)", "CPU RAM (max, MB)", "GPU VRAM (max, MB)",
    ]
    for c in CLASSES:
        header += [f"{c}_F1", f"{c}_P", f"{c}_R"]
    header += ["MacroF1"]

    rows = []
    for run in range(1, args.runs + 1):
        print(f"Run: {run}")
        corpus = load_converted_json(args.json)

        with EnergyMeter() as meter:
            run_dynamic_inference(
                corpus,
                tagger,
                splitter,
                args.max_tokens_per_batch,
                args.max_sentences_per_batch,
            )

        # pro Klasse auswerten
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
            f1, p, r = class_metrics[c]
            row += [f"{f1:.4f}", f"{p:.4f}", f"{r:.4f}"]
        row += [f"{macro_f1:.4f}"]
        rows.append(row)

        print(
            f"Run {run:2d} | Runtime {meter.runtime:.2f}s | "
            + " | ".join([f"{c}: F1 {class_metrics[c][0]:.3f} (P {class_metrics[c][1]:.3f} / R {class_metrics[c][2]:.3f})"
                          for c in CLASSES])
            + f" | MacroF1 {macro_f1:.3f}"
        )

    # Averages berechnen (über Runs)
    def avg(col):
        vals = [float(r[col]) for r in rows]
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

    # CSV schreiben
    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
        writer.writerow(avg_row)

    print(f"✓ Evaluation gespeichert: {out.resolve()}")

if __name__ == "__main__":
    main()
