#!/usr/bin/env python3
import csv
import json
import argparse
import os
import sys
from pathlib import Path

import torch
import torchao.quantization

from flair.embeddings.base import load_embeddings
from flair.data import Sentence
from flair.nn import Classifier
from flair.splitter import SentenceSplitter

# Optionaler Prefixed-Loader (falls vorhanden)
try:
    from flair.models.prefixed_tagger import PrefixedSequenceTagger
    HAVE_PREFIXED = True
except Exception:
    HAVE_PREFIXED = False

# Flair-Workaround: ältere/quantisierte Checkpoints enthalten teils einen Schlüssel
# "instance_parameters", den aktuelle HF-Modelle nicht verstehen. Entfernen wir
# diesen beim Laden, bevor er an AutoModel durchgereicht wird.
def _patch_flair_instance_parameters():
    try:
        from flair.embeddings import transformer as _t

        def _safe_create_from_state(cls, **state):
            state.pop("instance_parameters", None)
            return cls(**state)

        _t.TransformerBaseEmbeddings.create_from_state = classmethod(_safe_create_from_state)
    except Exception as exc:  # best-effort: fehlgeschlagener Patch soll das Skript nicht stoppen
        print(f"[Warn] Konnte Flair-Lader nicht patchen ({exc}).", file=sys.stderr)

_patch_flair_instance_parameters()

try:
    from flair.splitter import SegtokSentenceSplitter  # type: ignore
    HAVE_SEGTOK = True
except Exception:
    SegtokSentenceSplitter = None  # type: ignore
    HAVE_SEGTOK = False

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
    if HAVE_SEGTOK and SegtokSentenceSplitter is not None:
        try:
            return SegtokSentenceSplitter()
        except Exception as exc:
            print(f"[Warn] SegtokSentenceSplitter nicht verfügbar ({exc}). Fallback auf SentenceSplitter.", file=sys.stderr)
    return SentenceSplitter()

def run_hunflair_global(text: str, tagger, splitter, *, max_sentences_per_batch: int = 16):
    """
    Satzweise vorhersagen, globale Offsets rekonstruieren und Entitäten als Set((start,end,label)) zurückgeben.
    """
    sentences = splitter.split(text)

    # globale Offsets (simple, aber robuste Heuristik)
    global_offset = 0
    for s in sentences:
        stext = s.to_plain_string()
        found = text.find(stext, global_offset)
        if found == -1:
            found = global_offset
        s.global_offset = found
        global_offset = found + len(stext)

    label_type = getattr(tagger, "label_type", "ner")
    if sentences:
        batch_size = max(1, max_sentences_per_batch)
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start : start + batch_size]
            if not batch:
                continue
            tagger.predict(batch, mini_batch_size=len(batch), label_name=label_type, verbose=False)

    ents = set()
    for s in sentences:
        for span in s.get_spans(label_type):
            mapped = normalize_label(span.labels[0].value if span.labels else None)
            if not mapped:
                continue
            start = s.global_offset + int(span.start_position)
            end   = s.global_offset + int(span.end_position)
            ents.add((start, end, mapped))
    return ents

def resolve_model_path(model_path: str) -> str:
    """
    Resolvte den vom Nutzer übergebenen Modellpfad auf eine konkrete Datei.
    Behandelt lokale Fallbacks und Unterordner mit gängigen Checkpoint-Namen.
    """
    base_dir = Path(__file__).resolve().parent
    path = Path(model_path)

    # Falls der Pfad relativ zu diesem Skript existiert, diesen verwenden.
    if not path.exists():
        candidate = base_dir / path
        if candidate.exists():
            path = candidate

    # Wenn ein Ordner übergeben wurde, nach einer passenden .pt-Datei darin suchen.
    if path.is_dir():
        for fname in ("final-model.pt", "best-model.pt", "model.pt"):
            candidate = path / fname
            if candidate.is_file():
                print(
                    f"INFO: Using model checkpoint '{candidate}' inside directory '{path}'.",
                    file=sys.stderr,
                )
                path = candidate
                break
        else:
            # If we are in a directory and no model file is found, Flair might still be able to load it.
            # We return the directory path.
            print(
                f"INFO: No explicit model file found in '{path}'. Passing directory to Flair.",
                file=sys.stderr,
            )

    if not path.exists():
        raise FileNotFoundError(f"Modell-Pfad '{model_path}' konnte nicht aufgelöst werden.")

    return str(path)

def get_internal_transformer_components(tagger):
    """Extrahiert Model, Tokenizer und Config."""
    embedding_layer = None
    if hasattr(tagger.embeddings, "embeddings"):
        for emb in tagger.embeddings.embeddings:
            if hasattr(emb, "model") and isinstance(emb.model, torch.nn.Module):
                embedding_layer = emb
                break
    elif hasattr(tagger.embeddings, "model"):
        embedding_layer = tagger.embeddings

    if embedding_layer:
        return embedding_layer.model, embedding_layer.tokenizer, embedding_layer.model.config
    return None, None, None


def load_tagger(model_path: str):
    """
    Lädt ein Tagger-Modell. Enthält eine spezielle Behandlungslogik für mit
    torchao statisch quantisierte Float8-Modelle, um Kompatibilitätsprobleme
    mit dem Standard-Ladevorgang von Flair zu umgehen.
    """
    resolved_path = resolve_model_path(model_path)

    def load_sequence_tagger_with_assign(state):
        """
        Lädt SequenceTagger-Modelle mit quantisierten Tensors, ohne dass torch.load_state_dict
        auf ein nicht unterstütztes copy_ zugreifen muss (assign=True).
        """
        from flair.models import SequenceTagger

        # auf Kopien arbeiten, um den Original-State nicht zu verändern
        state = dict(state)
        state_dict = dict(state.get("state_dict", {}))
        state["state_dict"] = state_dict

        # Kompatibilität für ältere CRF-Schlüssel
        if state.get("use_crf") and "transitions" in state_dict:
            state_dict["crf.transitions"] = state_dict.pop("transitions")

        embeddings = state.get("embeddings")
        if isinstance(embeddings, dict):
            embeddings = load_embeddings(embeddings)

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
            init_from_state_dict=True,
            tag_format=state.get("tag_format", "BIOES"),
            train_initial_hidden_state=state.get("train_initial_hidden_state", False),
        )
        tagger.load_state_dict(state_dict, assign=True)
        return tagger

    # --- Spezielle Ladelogik für torchao static float8 Modelle ---
    try:
        import torch.nn as nn
        from flair.models import SequenceTagger
        from torchao.dtypes import AffineQuantizedTensor
        # Dynamische Importe, um Fehler zu vermeiden, wenn torchao nicht für alle Modelle benötigt wird
        from torchao.quantization.quant_api import (
            Float8StaticActivationFloat8WeightConfig,
        )
        from torchao.quantization.weight_tensor_linear_activation_quantization import (
            WeightTensorWithLinearActivationQuantizationMetadata,
        )
        from torchao.quantization import quantize_

        # 1. Checkpoint laden, um state_dict zu inspizieren
        state = torch.load(resolved_path, map_location="cpu", weights_only=False)
        state_dict = state.get("state_dict", {})

        # 2. Prüfen, ob es sich um das problematische Modell handelt
        first_weight_key = "embeddings.model.encoder.layer.0.attention.self.query.weight"
        weight_tensor = state_dict.get(first_weight_key)
        if isinstance(weight_tensor, AffineQuantizedTensor):
            print("INFO: Detected affine-quantized torchao weights. Using assign=True loader.", file=sys.stderr)
            return load_sequence_tagger_with_assign(state)

        if isinstance(weight_tensor, WeightTensorWithLinearActivationQuantizationMetadata):
            print("INFO: Applying special loading logic for torchao static float8 model.", file=sys.stderr)

            # 3. Original-Modellarchitektur laden
            tagger = SequenceTagger.load("hunflair/hunflair2-ner")
            model, _, _ = get_internal_transformer_components(tagger)

            # 4. Lineare Layer für die Re-Quantisierung finden
            linear_modules = {}
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear) and "pooler" not in name and "classifier" not in name:
                    linear_modules[name] = module
            
            # 5. Quantisierung auf die neue Architektur mit Skalen aus dem Checkpoint anwenden
            checkpoint_state_dict = state_dict
            for key, value in checkpoint_state_dict.items():
                if not key.endswith(".weight"):
                    continue
                
                module_name = key.replace("embeddings.model.", "").replace(".weight", "")
                if module_name in linear_modules and hasattr(value, 'scale'):
                    module_to_quantize = linear_modules[module_name]
                    
                    config = Float8StaticActivationFloat8WeightConfig(scale=value.scale)
                    quantize_(module_to_quantize, config)

            # 6. state_dict in die jetzt passende Architektur laden
            tagger.load_state_dict(checkpoint_state_dict, assign=True)
            return tagger
    except Exception as e:
        print(f"WARN: Special loader for torchao failed ({e}). Falling back to default Flair loader.", file=sys.stderr)

    # --- Fallback / Standard-Ladelogik für alle anderen Modelle ---
    print("INFO: Using default Flair loader.", file=sys.stderr)
    if HAVE_PREFIXED:
        try:
            return PrefixedSequenceTagger.load(resolved_path)
        except Exception:
            pass
    return Classifier.load(resolved_path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="merged_biomed_ner.json", help="Input-JSON (Array von Records)")
    ap.add_argument("--csv", required=True, help="Output-CSV")
    ap.add_argument("--model", required=True, help="Lokaler Ordner oder Repo-ID des quantisierten Modells")
    ap.add_argument("--runs", type=int, default=10, help="Wiederholungen")
    ap.add_argument("--device", default=None, choices=[None, "cpu", "cuda"], help="Optional .to(device)")
    ap.add_argument("--max-sentences-per-batch", type=int, default=16, help="Sätze pro Minibatch für Flair-Inferenz")
    args = ap.parse_args()

    tagger = load_tagger(args.model)
    if args.device:
        try:
            tagger.to(args.device)
        except Exception as e:
            print(f"Warnung: Konnte Gerät nicht setzen ({e}). Nutze Default.")

    splitter = build_splitter()
    print(f"Splitter: {splitter.__class__.__name__} | Modell: {args.model}")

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
        json_path = os.path.join(cur_dir, args.json)
        corpus = load_converted_json(json_path)

        with EnergyMeter() as meter:
            for i, entry in enumerate(corpus):
                print(f"Entry: {i / len(corpus) * 100:.2f}%", end='\r')
                preds = run_hunflair_global(
                    entry.get("text", ""),
                    tagger,
                    splitter,
                    max_sentences_per_batch=args.max_sentences_per_batch,
                )
                entry["pred_entities"] = list(preds)
            print() # for newline after progress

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
    if len(rows) > 1:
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
        rows.append(avg_row)


    # CSV schreiben
    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"✓ Evaluation gespeichert: {out.resolve()}")

if __name__ == "__main__":
    main()
