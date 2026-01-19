#!/usr/bin/env python3
"""Evaluiere vorquantisierte HunFlair2 Modelle für Energie- und Genauigkeitsmetriken."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import logging
import warnings

import torch
from flair.models import SequenceTagger
from torchao.quantization import (
    quantize_,
    Int8WeightOnlyConfig,
    Float8WeightOnlyConfig,
)
from torchao.dtypes.affine_quantized_tensor import AffineQuantizedTensor

# Lokale Pfade bereitstellen (EnergyMeter, F1Score)
CUR_DIR = os.path.dirname(__file__)
TOP_DIR = os.path.abspath(os.path.join(CUR_DIR, ".."))
if TOP_DIR not in sys.path:
    sys.path.insert(0, TOP_DIR)

from EnergyMeter import EnergyMeter  # noqa: E402
from F1Score import compute_f1_score_contains_bipartite  # noqa: E402

try:
    from flair.splitter import SciSpacySentenceSplitter

    HAVE_SCISPACY = True
except Exception:  # pragma: no cover - SciSpacy optional
    SciSpacySentenceSplitter = None  # type: ignore[assignment]
    HAVE_SCISPACY = False

from flair.splitter import SegtokSentenceSplitter

# We don't need `quantization_cli` here as the model is already quantized.
# from Quantisation import quantization_cli as qcli  # noqa: E402

CLASSES = ["GENE", "CHEMICAL", "DISEASE", "SPECIES", "CELL_LINE"]
QUANT_METHODS = {
    "int8": Int8WeightOnlyConfig,
    "float8": Float8WeightOnlyConfig,
}


def normalize_label(label: str) -> Optional[str]:
    if not label:
        return None
    upper = label.strip().upper().replace("-", "_").replace(" ", "_")
    if upper in {"CELL_LINE", "CELLLINE"}:
        return "CELL_LINE"
    if upper in {"GENE", "PROTEIN", "GENE_PROTEIN", "GENE/PROTEIN"}:
        return "GENE"
    if upper in {"CHEMICAL", "DRUG", "COMPOUND"}:
        return "CHEMICAL"
    if upper in {"DISEASE", "DISORDER"}:
        return "DISEASE"
    if upper in {"SPECIES", "ORGANISM"}:
        return "SPECIES"
    return None


def build_splitter():
    if HAVE_SCISPACY and SciSpacySentenceSplitter is not None:
        try:
            return SciSpacySentenceSplitter()
        except Exception as exc:  # pragma: no cover - fallback path
            print(
                f"[Warn] SciSpacySentenceSplitter konnte nicht initialisiert werden ({exc}). "
                "Wechsle auf die Standard-Satzsegmentierung.",
                file=sys.stderr,
            )
    return SegtokSentenceSplitter()


def run_model_on_text(
    text: str,
    model: SequenceTagger,
    splitter,
    *,
    max_sentences_per_batch: int,
    collect_details: bool = False,
) -> Tuple[Set[Tuple[int, int, str]], Optional[List[Dict[str, object]]]]:
    if not text or not text.strip():
        return set(), [] if collect_details else None

    sentences = splitter.split(text)
    global_offset = 0
    for sent in sentences:
        sent_text = sent.to_plain_string()
        found = text.find(sent_text, global_offset)
        if found == -1:
            found = global_offset
        sent.global_offset = found
        global_offset = found + len(sent_text)

    label_type = getattr(model, "label_type", "ner")
    if sentences:
        batch_size = max(1, max_sentences_per_batch)
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start : start + batch_size]
            if not batch:
                continue
            model.predict(
                batch,
                mini_batch_size=len(batch),
                verbose=False,
                label_name=label_type,
            )

    matched: Set[Tuple[int, int, str]] = set()
    details: List[Dict[str, object]] = []
    for sent in sentences:
        offset = getattr(sent, "global_offset", 0)
        for span in sent.get_spans(label_type):
            mapped = normalize_label(span.labels[0].value if span.labels else span.tag)
            if not mapped:
                continue
            start = offset + int(span.start_position)
            end = offset + int(span.end_position)
            matched.add((start, end, mapped))
            if collect_details:
                details.append(
                    {
                        "text": span.text,
                        "label": span.tag,
                        "score": float(span.score),
                        "start": start,
                        "end": end,
                    }
                )
    return matched, details if collect_details else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Analysiert ein vorquantisiertes HunFlair2 Modell.")
    )
    parser.add_argument("--csv", type=Path, required=True, help="Ziel-CSV für Laufmetriken.")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        required=True,
        help="JSON-Korpus mit Feldern 'id', 'text', 'gold_entities'.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Pfad zum bereits quantisierten und/oder gepruneten Flair Modell (z.B. model.pt).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Anzahl Evaluationsläufe (Energie + F1).",
    )
    parser.add_argument(
        "--device",
        choices=[None, "cpu", "cuda"],
        default=None,
        help="Optional Gerät erzwingen (wirkt nach Laden des Modells).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="JSON-Datei für Vorhersagen (Default: predictions_<model_name>.json).",
    )
    parser.add_argument(
        "--skip-prediction-dump",
        action="store_true",
        help="Wenn gesetzt, werden keine Vorhersagen als JSON mitgeloggt.",
    )
    parser.add_argument(
        "--max-sentences-per-batch",
        type=int,
        default=16,
        help="Obere Grenze an Sätzen pro Mini-Batch bei der Inferenz (Speicherbegrenzung).",
    )
    return parser.parse_args()


def ensure_runs_positive(runs: int) -> None:
    if runs < 1:
        raise ValueError("--runs muss >= 1 sein.")


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for line in [header, *rows]:
            writer.writerow(line)


def compute_average_row(header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    index = {name: idx for idx, name in enumerate(header)}

    def avg(col: str) -> float:
        idx = index[col]
        values = [float(r[idx]) for r in rows]
        return sum(values) / len(values) if values else 0.0

    summary = [
        "Average",
        f"{avg('Runtime (s)'):.4f}",
        f"{avg('CPU Energy (J)'):.6f}",
        f"{avg('GPU Energy (J)'):.6f}",
        f"{avg('CPU Power (avg, W)'):.6f}",
        f"{avg('GPU Power (avg, W)'):.6f}",
        f"{avg('GPU Power (max, W)'):.6f}",
        f"{avg('CPU RAM (avg, MB)'):.2f}",
        f"{avg('GPU VRAM (avg, MB)'):.2f}",
        f"{avg('CPU RAM (max, MB)'):.2f}",
        f"{avg('GPU VRAM (max, MB)'):.2f}",
    ]
    for clazz in CLASSES:
        summary.extend(
            [
                f"{avg(f'{clazz}_F1'):.4f}",
                f"{avg(f'{clazz}_P'):.4f}",
                f"{avg(f'{clazz}_R'):.4f}",
            ]
        )
    summary.append(f"{avg('MacroF1'):.4f}")
    return summary


def _read_quant_method(model_file: Path) -> Optional[str]:
    meta_path = model_file.parent / "processing_info.json"
    if not meta_path.is_file():
        return None
    try:
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        method = meta.get("quantization_config", {}).get("method")
        return method.lower() if isinstance(method, str) else None
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[Warn] Quantisierungs-Metadaten konnten nicht gelesen werden: {exc}", file=sys.stderr)
        return None


def _load_state_with_dequant(model_file: Path) -> Tuple[dict, bool]:
    try:
        state = torch.load(model_file, map_location="cpu", weights_only=False)
    except Exception as exc:  # pragma: no cover - defensive
        raise RuntimeError(f"Checkpoint {model_file} konnte nicht geladen werden: {exc}") from exc

    had_quantized = False
    cleaned_state: Dict[str, object] = {}
    for name, tensor in state.get("state_dict", {}).items():
        if isinstance(tensor, AffineQuantizedTensor):
            had_quantized = True
            cleaned_state[name] = tensor.dequantize()
        else:
            cleaned_state[name] = tensor

    if had_quantized:
        state["state_dict"] = cleaned_state
        print("Quantisierte Gewichte erkannt – dequantisiere Checkpoint zum Laden.")

    return state, had_quantized


def _maybe_apply_weight_only_quantization(
    model: SequenceTagger,
    quant_method: Optional[str],
    device: torch.device,
) -> bool:
    if not quant_method:
        return False

    config_cls = QUANT_METHODS.get(quant_method.lower())
    if config_cls is None:
        print(f"[Warn] Unbekannte Quantisierungsmethode '{quant_method}' – überspringe Requantisierung.", file=sys.stderr)
        return False
    if device.type != "cuda":
        print(
            f"[Warn] Quantisierung '{quant_method}' wird übersprungen, da kein CUDA-Gerät aktiv ist.",
            file=sys.stderr,
        )
        return False

    try:
        model.to(device)
        model.to(dtype=torch.bfloat16)
        quantize_(model.embeddings, config_cls())
        print(f"{quant_method} Weight-Only Quantisierung erneut angewendet.")
        return True
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[Warn] Quantisierung '{quant_method}' konnte nicht angewendet werden: {exc}", file=sys.stderr)
        return False


def load_and_prepare_model(
    args: argparse.Namespace,
    device: torch.device,
) -> SequenceTagger:
    model_path = args.model_path
    
    # If the provided path is a directory, look for 'model.pt' inside it.
    if model_path.is_dir():
        print(f"'{model_path}' is a directory, searching for 'model.pt' inside.")
        model_file = model_path / "model.pt"
        if not model_file.is_file():
            raise FileNotFoundError(
                f"'model.pt' not found in the specified directory: {model_path}"
            )
        model_path = model_file
    
    quant_method = _read_quant_method(model_path)
    state, had_quantized = _load_state_with_dequant(model_path)
    print(f"Lade Modell von '{model_path}'...")
    model = SequenceTagger.load(state) # load from state dict (dequantized if needed)

    target_device = torch.device(args.device) if args.device else device
    try:
        model.to(target_device) # Move to device
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[Warn] Gerät konnte nicht gesetzt werden: {exc}.", file=sys.stderr)
        target_device = device
        model.to(target_device)

    if had_quantized:
        applied = _maybe_apply_weight_only_quantization(model, quant_method, target_device)
        if not applied and quant_method is None:
            print(
                "[Warn] Quantisierte Gewichte erkannt, aber keine Methode angegeben – nutze dequantisiertes Modell.",
                file=sys.stderr,
            )

    return model


def load_dataset(dataset_path: Path) -> List[Dict[str, object]]:
    with dataset_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def evaluate_model(
    model: SequenceTagger,
    args: argparse.Namespace,
    splitter,
) -> Tuple[List[List[str]], List[Dict[str, object]]]:
    skip_prediction_dump = getattr(args, "skip_prediction_dump", False)
    header = [
        "Run",
        "Runtime (s)",
        "CPU Energy (J)",
        "GPU Energy (J)",
        "CPU Power (avg, W)",
        "GPU Power (avg, W)",
        "GPU Power (max, W)",
        "CPU RAM (avg, MB)",
        "GPU VRAM (avg, MB)",
        "CPU RAM (max, MB)",
        "GPU VRAM (max, MB)",
    ]
    for clazz in CLASSES:
        header.extend([f"{clazz}_F1", f"{clazz}_P", f"{clazz}_R"])
    header.append("MacroF1")

    rows: List[List[str]] = []
    last_predictions: List[Dict[str, object]] = []

    for run in range(1, args.runs + 1):
        corpus = load_dataset(args.dataset_path) # Use local load_dataset
        gather_details = run == args.runs and not skip_prediction_dump

        with EnergyMeter() as meter:
            for idx, entry in enumerate(corpus):
                text = entry.get("text", "")
                matched, details = run_model_on_text(
                    text,
                    model,
                    splitter,
                    max_sentences_per_batch=args.max_sentences_per_batch,
                    collect_details=gather_details,
                )
                entry["pred_entities"] = list(matched)
                if gather_details and details is not None:
                    entry_id = entry.get("id", idx)
                    last_predictions.append({"id": entry_id, "entities": details})

        per_class = {}
        f1_scores: List[float] = []
        for clazz in CLASSES:
            f1, precision, recall = compute_f1_score_contains_bipartite(
                corpus, clazz
            )
            per_class[clazz] = (f1, precision, recall)
            f1_scores.append(f1)
        macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

        row: List[str] = [
            str(run),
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
        report_parts = []
        for clazz in CLASSES:
            f1, precision, recall = per_class[clazz]
            row.extend(
                [
                    f"{f1:.4f}",
                    f"{precision:.4f}",
                    f"{recall:.4f}",
                ]
            )
            report_parts.append(
                f"{clazz}: F1 {f1:.3f} (P {precision:.3f} / R {recall:.3f})"
            )
        row.append(f"{macro_f1:.4f}")
        rows.append(row)

        print(
            f"Run {run:02d} | Runtime {meter.runtime:.2f}s | "
            + " | ".join(report_parts)
            + f" | MacroF1 {macro_f1:.3f}"
        )

    rows.append(compute_average_row(header, rows))
    return rows, last_predictions


def dump_predictions(
    predictions: Iterable[Dict[str, object]],
    args: argparse.Namespace,
) -> None:
    predictions = list(predictions)
    if not predictions:
        print("Keine Vorhersagen zum Speichern vorhanden.")
        return
    
    # Generate a default output path if not provided
    if args.output_path is None:
        model_name = args.model_path.stem # Use the filename of the model as part of the default
        output_path = args.model_path.parent / f"predictions_{model_name}.json"
    else:
        output_path = args.output_path

    output_path.write_text(
        json.dumps(list(predictions), indent=2),
        encoding="utf-8",
    )
    print(f"Vorhersagen gespeichert unter {output_path.resolve()}")


def configure_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        print(f"Nutze CUDA-Gerät {torch.cuda.current_device()} für Inferenz.")
    else:
        print("Warnung: Keine CUDA-GPU gefunden – Ausführung erfolgt auf CPU.")
    return device


def main() -> None:
    args = parse_args()
    ensure_runs_positive(args.runs)

    if not args.dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {args.dataset_path}")
    if not args.model_path.exists():
        raise FileNotFoundError(f"Model not found at {args.model_path}")

    device = configure_device()

    model = load_and_prepare_model(args, device)
    model.eval()

    splitter = build_splitter()
    print(
        f"Splitter: {'SciSpacy' if HAVE_SCISPACY else 'Default'} "
    )

    rows, predictions = evaluate_model(model, args, splitter)

    header = [
        "Run",
        "Runtime (s)",
        "CPU Energy (J)",
        "GPU Energy (J)",
        "CPU Power (avg, W)",
        "GPU Power (avg, W)",
        "GPU Power (max, W)",
        "CPU RAM (avg, MB)",
        "GPU VRAM (avg, MB)",
        "CPU RAM (max, MB)",
        "GPU VRAM (max, MB)",
    ]
    for clazz in CLASSES:
        header.extend([f"{clazz}_F1", f"{clazz}_P", f"{clazz}_R"])
    header.append("MacroF1")

    write_csv(args.csv, header, rows)
    print(f"✓ Evaluation gespeichert: {args.csv.resolve()}")

    if not args.skip_prediction_dump:
        dump_predictions(predictions, args)
    else:
        print("Vorhersage-Tracking wurde deaktiviert (--skip-prediction-dump).")


if __name__ == "__main__":
    main()

# Logging and warning suppression (optional, can be refined if needed)
warnings.filterwarnings(
    "ignore",
    message="An empty Sentence was created! Are there empty strings in your dataset?",
)

class _SuppressEmptySentenceFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "An empty Sentence was created!" not in record.getMessage()

for name in ("flair", "flair.data"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.ERROR)
    logger.addFilter(_SuppressEmptySentenceFilter())
    if name == "flair.data":
        logger.disabled = True
