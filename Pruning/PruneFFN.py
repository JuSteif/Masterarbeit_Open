#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prune_ffn_channels.py

Strukturelles FFN-Channel-Pruning (Zeilen & Spalten) für HunFlair2-Backbone:
- Pro Encoder-Layer werden FFN-Zwischenkanäle auf Zielgröße reduziert.
- Entspricht dem Entfernen von Zeilen in FFN1 (intermediate.dense / lin1)
  und den korrespondierenden Spalten in FFN2 (output.dense / lin2).

Beispiel:
  # 60% der FFN-Kanäle pro Layer entfernen (d.h. 40% behalten), min. 256 Kanäle
  python prune_ffn_channels.py \
    --model-id hunflair/hunflair2-ner \
    --output-dir ./hunflair2_ffn_pruned \
    --ffn-prune-percent 60 \
    --min-channels 256 \
    --warmup-text "TP53 mutations cause Li-Fraumeni syndrome."
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple

def _find_hf_submodel(tagger):
    # Flair-PrefixedSequenceTagger -> embeddings.model (HF AutoModel)
    cand = getattr(tagger, "embeddings", None)
    if hasattr(cand, "model"):
        cand = cand.model
    if not (hasattr(cand, "config") and hasattr(cand, "get_input_embeddings")):
        for m in tagger.modules():
            if hasattr(m, "config") and hasattr(m, "get_input_embeddings"):
                cand = m
                break
    return cand

def _get_base_and_encoder(hf_model) -> Tuple[object, Optional[object]]:
    # Übliche Backbones
    for name in ["bert", "roberta", "deberta", "distilbert", "xlm_roberta"]:
        if hasattr(hf_model, name):
            base = getattr(hf_model, name)
            enc = getattr(base, "encoder", None) or getattr(base, "transformer", None)
            return base, enc
    # Fallback
    return hf_model, getattr(hf_model, "encoder", None) or getattr(hf_model, "transformer", None)

def _get_ffn_pair_from_layer(layer):
    """
    Versucht robuste Zuordnung der beiden FFN-Linears im Layer:
      - BERT/Roberta/XLM-R/DeBERTa: layer.intermediate.dense, layer.output.dense
      - DistilBERT:                layer.ffn.lin1, layer.ffn.lin2
    Fallback: heuristische Suche nach zwei Linears mit passender Ketten-Dimension.
    """
    import torch.nn as nn

    # 1) direkte Pfade
    intm = getattr(getattr(layer, "intermediate", None), "dense", None)
    outd = getattr(getattr(layer, "output", None), "dense", None)
    if isinstance(intm, nn.Linear) and isinstance(outd, nn.Linear):
        return intm, outd, "bert_like"

    ffn = getattr(layer, "ffn", None)
    lin1 = getattr(ffn, "lin1", None) if ffn is not None else None
    lin2 = getattr(ffn, "lin2", None) if ffn is not None else None
    if isinstance(lin1, nn.Linear) and isinstance(lin2, nn.Linear):
        return lin1, lin2, "distilbert_like"

    # 2) Fallback: suche zwei Linears deren (out_features == in_features) aneinander passen
    cands = [m for m in layer.modules() if isinstance(m, nn.Linear)]
    for a in cands:
        for b in cands:
            if a is b:
                continue
            if a.out_features == b.in_features:
                return a, b, "heuristic"
    raise RuntimeError("Konnte FFN-Paar (Linear1, Linear2) im Layer nicht bestimmen.")

def _compute_scores_ffn(lin1, lin2):
    """
    Score je Zwischenkanal i basierend auf L2-Normen:
      score_i = 0.5*(||W1[i,:]||_2 + ||W2[:,i]||_2)
    """
    import torch
    with torch.no_grad():
        # lin1.weight: [d_ff, d_model],   Zeile i -> Kanal i
        # lin2.weight: [d_model, d_ff],   Spalte i -> Kanal i
        row_norms = torch.linalg.norm(lin1.weight, dim=1)  # (d_ff,)
        col_norms = torch.linalg.norm(lin2.weight, dim=0)  # (d_ff,)
        scores = 0.5 * (row_norms + col_norms)
    return scores

def _prune_ffn_pair(lin1, lin2, keep_idx):
    """
    Schneidet lin1 (dim=0) und lin2 (dim=1) auf keep_idx zu und gibt neue Module zurück.
    Nutzt transformers.pytorch_utils.prune_linear_layer (physisches Pruning).
    """
    from transformers.pytorch_utils import prune_linear_layer
    new_lin1 = prune_linear_layer(lin1, keep_idx, dim=0)  # behalte Zeilen = Kanäle
    new_lin2 = prune_linear_layer(lin2, keep_idx, dim=1)  # behalte Spalten = Kanäle
    return new_lin1, new_lin2

def main():
    ap = argparse.ArgumentParser(description="Strukturelles FFN-Channel-Pruning für HunFlair2-Backbone (pro Layer).")
    ap.add_argument("--model-id", dest="model_id", default="hunflair/hunflair2-ner",
                    help="HF/Flair Modell-ID oder Pfad. Standard: hunflair/hunflair2-ner")
    ap.add_argument("--output-dir", default="hunflair2_ffn_pruned",
                    help="Zielordner für das geprunede Modell.")
    ap.add_argument("--ffn-prune-percent", type=float, required=True,
                    help="Pro Layer zu ENTFERNENDER Prozentanteil der FFN-Kanäle (z.B. 60 für 60%%).")
    ap.add_argument("--min-channels", type=int, default=128,
                    help="Untere Schranke für FFN-Zwischengröße pro Layer (Schutz gegen Überpruning).")
    ap.add_argument("--warmup-text", default=None, help="Optional kurzer Test-Text.")
    args = ap.parse_args()

    if not (0.0 < args.ffn_prune_percent < 100.0):
        print("[Fehler] --ffn-prune-percent muss in (0,100) liegen, z.B. 60.", file=sys.stderr)
        sys.exit(1)

    try:
        from flair.models.prefixed_tagger import PrefixedSequenceTagger
        from flair.data import Sentence
        from transformers import AutoModel, AutoTokenizer
        import torch
    except Exception as e:
        print(f"[Fehler] Pakete fehlen: {e}\nBitte 'pip install flair transformers torch' ausführen.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = out_dir / "hf_ffn_pruned"; hf_dir.mkdir(parents=True, exist_ok=True)

    print("[Info] Lade Flair-Tagger ...", file=sys.stderr)
    tagger = PrefixedSequenceTagger.load(args.model_id)

    hf_model = _find_hf_submodel(tagger)
    if hf_model is None:
        print("[Fehler] Transformer-Backbone im Flair-Tagger nicht gefunden.", file=sys.stderr); sys.exit(1)
    base, encoder = _get_base_and_encoder(hf_model)
    if encoder is None:
        print("[Fehler] Kein Encoder im HF-Backbone gefunden – Abbruch.", file=sys.stderr); sys.exit(1)

    layers = getattr(encoder, "layer", None)
    if not isinstance(layers, (list, tuple)) and not hasattr(layers, "__len__"):
        print("[Fehler] encoder.layer ist nicht iterierbar – Abbruch.", file=sys.stderr); sys.exit(1)

    removed_per_layer = []
    kept_size = None  # final einheitliche FFN-Größe

    # ---------- Pro Layer FFN-Kanäle prunen ----------
    for li, layer in enumerate(layers):
        lin1, lin2, kind = _get_ffn_pair_from_layer(layer)
        d_ff = lin1.weight.shape[0]  # out_features von lin1

        # Zielgröße bestimmen (selbe für alle Layer, basierend auf erstem Layer)
        if kept_size is None:
            target = int(round(d_ff * (1.0 - args.ffn_prune_percent / 100.0)))
            kept_size = max(args.min_channels, min(target, d_ff - 1))  # mind. 1 übrig lassen
            print(f"[Info] FFN-Zielgröße je Layer: {kept_size} (aus d_ff={d_ff}, prune={args.ffn_prune_percent}%, min={args.min_channels})",
                  file=sys.stderr)

        if kept_size >= d_ff:
            print(f"[Warn] Layer {li}: kept_size ({kept_size}) >= d_ff ({d_ff}) – überspringe Pruning.", file=sys.stderr)
            removed_per_layer.append(0)
            continue

        scores = _compute_scores_ffn(lin1, lin2)
        # Top-K Indizes nach Score (absteigend)
        keep_idx = torch.topk(scores, k=kept_size, largest=True).indices.sort().values.cpu()

        new_lin1, new_lin2 = _prune_ffn_pair(lin1, lin2, keep_idx)

        # Zurück in den Layer schreiben
        if kind == "distilbert_like":
            layer.ffn.lin1 = new_lin1
            layer.ffn.lin2 = new_lin2
        else:
            layer.intermediate.dense = new_lin1
            layer.output.dense = new_lin2

        removed = d_ff - kept_size
        removed_per_layer.append(removed)
        print(f"[OK] Layer {li:02d}: FFN {d_ff} → {kept_size} (entfernt {removed}).", file=sys.stderr)

    # ---------- Config anpassen (einheitliche neue FFN-Größe) ----------
    cfg = getattr(base, "config", None) or getattr(hf_model, "config", None)
    if cfg is not None:
        if hasattr(cfg, "intermediate_size"):
            cfg.intermediate_size = kept_size
        elif hasattr(cfg, "hidden_dim"):  # DistilBERT
            cfg.hidden_dim = kept_size

    # ---------- Optionaler Warmup ----------
    if args.warmup_text:
        try:
            s = Sentence(args.warmup_text); tagger.predict(s)
            ex = [(e.text, e.tag, float(f"{e.score:.4f}")) for e in s.get_spans(getattr(tagger, "label_type", "ner"))]
            print("[OK] Warm-up:", ex)
        except Exception as e:
            print(f"[Warn] Warm-up fehlgeschlagen: {e}", file=sys.stderr)

    # ---------- HF-Backbone + Tokenizer speichern ----------
    try:
        tok = getattr(tagger.embeddings, "tokenizer", None)
        if tok is None:
            model_name = getattr(tagger.embeddings, "model_name", None)
            if not model_name:
                raise RuntimeError("Kein Tokenizer im Tagger und kein model_name verfügbar.")
            tok = AutoTokenizer.from_pretrained(model_name)
        tok.save_pretrained(hf_dir)
        hf_model.save_pretrained(hf_dir)
        print(f"[OK] HF-Backbone + Tokenizer gespeichert: {hf_dir}")
    except Exception as e:
        print(f"[Fehler] Speichern HF/Tokenizer fehlgeschlagen: {e}", file=sys.stderr); sys.exit(1)

    # ---------- Flair-Embeddings neu verdrahten ----------
    try:
        tagger.embeddings.model = AutoModel.from_pretrained(hf_dir)
        tagger.embeddings.tokenizer = AutoTokenizer.from_pretrained(hf_dir)
        tagger.embeddings.model_name = str(hf_dir)
    except Exception as e:
        print(f"[Fehler] Re-Wiring der Flair-Embeddings fehlgeschlagen: {e}", file=sys.stderr); sys.exit(1)

    # ---------- Ges. Flair-Tagger speichern ----------
    flair_path = Path(args.output_dir) / "model.pt"
    try:
        tagger.save(str(flair_path))
        print(f"[OK] Flair-Tagger gespeichert: {flair_path}")
    except Exception as e:
        print(f"[Fehler] Speichern des Flair-Taggers fehlgeschlagen: {e}", file=sys.stderr); sys.exit(1)

    # ---------- Metadaten ----------
    meta = {
        "pruning": "ffn_channel_structured",
        "ffn_prune_percent": float(args.ffn_prune_percent),
        "ffn_kept_size": int(kept_size),
        "removed_per_layer": removed_per_layer,
        "model_id_source": args.model_id,
        "hf_dir": str(hf_dir),
        "flair_model": str(flair_path),
    }
    with open(Path(args.output_dir) / "ffn_prune_info.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[OK] Metadaten gespeichert: {Path(args.output_dir) / 'ffn_prune_info.json'}")

if __name__ == "__main__":
    main()
