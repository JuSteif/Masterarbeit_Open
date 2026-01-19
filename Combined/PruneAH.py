#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
shrink_and_save_hunflair2.py

Entfernt *strukturell* Parameter im HunFlair2-Backbone:
- --keep-last-layers N : behält nur die letzten N Encoder-Layer (Layer-Drop)
- --prune-heads-per-layer H : entfernt pro Layer H Attention-Heads (HF: prune_heads)

Speichert:
  • Tokenizer + *geschrumpftes* HF-Backbone (save_pretrained)
  • kompletten Flair-Tagger (model.pt)

Beispiele:
  # 8 von 12 Layer behalten, je Layer 2 Köpfe entfernen
  python shrink_and_save_hunflair2.py \
    --model-id hunflair/hunflair2-ner \
    --output-dir ./hunflair2_small \
    --keep-last-layers 8 \
    --prune-heads-per-layer 2
"""

from __future__ import annotations
import argparse, sys, json
from pathlib import Path
from typing import Optional, Tuple

def _find_hf_submodel(tagger):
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
    # gängige Backbones
    for name in ["bert", "roberta", "deberta", "distilbert", "xlm_roberta"]:
        if hasattr(hf_model, name):
            base = getattr(hf_model, name)
            enc = getattr(base, "encoder", None) or getattr(base, "transformer", None)
            return base, enc
    # Fallback
    return hf_model, getattr(hf_model, "encoder", None) or getattr(hf_model, "transformer", None)

def _drop_layers(encoder, base, keep_last_layers: int):
    import torch.nn as nn
    layers = getattr(encoder, "layer", None)
    if not isinstance(layers, nn.ModuleList):
        raise RuntimeError("Konnte encoder.layer nicht finden – Layer-Drop nicht möglich.")
    total = len(layers)
    if keep_last_layers <= 0 or keep_last_layers > total:
        raise ValueError(f"--keep-last-layers muss 1..{total} sein (erhalten: {keep_last_layers}).")
    if keep_last_layers == total:
        return total, total
    encoder.layer = nn.ModuleList(list(layers)[-keep_last_layers:])
    # Config anpassen (sehr wichtig)
    if hasattr(base, "config"):
        base.config.num_hidden_layers = keep_last_layers
    return total, keep_last_layers

def _head_prune(base, heads_per_layer: int):
    # nutzt HF-internes prune_heads: entfernt Köpfe *physisch* (sliced Linear-Matrizen)
    n_layers = getattr(base.config, "num_hidden_layers", None)
    n_heads  = getattr(base.config, "num_attention_heads", None)
    if not n_layers or not n_heads:
        raise RuntimeError("Backbone-Config hat keine Head/Layer-Angaben – Head-Pruning nicht möglich.")
    if heads_per_layer <= 0:
        return {"per_layer": 0, "kept_per_layer": n_heads}
    if heads_per_layer >= n_heads:
        raise ValueError(f"--prune-heads-per-layer muss < num_attention_heads ({n_heads}) sein.")
    # einfache Heuristik: entferne die letzten H Head-Indizes je Layer
    to_prune = {i: list(range(n_heads - heads_per_layer, n_heads)) for i in range(n_layers)}
    # Diese API führt echtes Struktur-Pruning durch (Linear-Gewichte werden zugeschnitten).
    base.prune_heads(to_prune)  # HF implementiert das über prune_linear_layer / index_select
    return {"per_layer": heads_per_layer, "kept_per_layer": n_heads - heads_per_layer}

def main():
    ap = argparse.ArgumentParser(description="HunFlair2 strukturell schrumpfen (Layer-Drop & Head-Pruning) und korrekt speichern.")
    ap.add_argument("--model-id", dest="model_id", default="hunflair/hunflair2-ner",
                    help="HF/Flair Modell-ID oder Pfad. Standard: hunflair/hunflair2-ner")
    ap.add_argument("--output-dir", default="hunflair2_small", help="Zielordner für das geschrumpfte Modell.")
    ap.add_argument("--keep-last-layers", type=int, default=None,
                    help="Nur die letzten N Encoder-Layer behalten (entfernt frühere Layer physisch).")
    ap.add_argument("--prune-heads-per-layer", type=int, default=0,
                    help="Pro Layer so viele Attention-Heads entfernen (physisch).")
    ap.add_argument("--warmup-text", default=None, help="Optionaler kurzer Test-Text.")
    args = ap.parse_args()

    try:
        from flair.models.prefixed_tagger import PrefixedSequenceTagger
        from flair.data import Sentence
        from transformers import AutoModel, AutoTokenizer
    except Exception as e:
        print(f"[Fehler] Pakete fehlen: {e}\nBitte 'pip install flair transformers' ausführen.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = out_dir / "hf_shrunk"; hf_dir.mkdir(parents=True, exist_ok=True)

    print("[Info] Lade Flair-Tagger ...", file=sys.stderr)
    tagger = PrefixedSequenceTagger.load(args.model_id)

    hf_model = _find_hf_submodel(tagger)
    if hf_model is None:
        print("[Fehler] Transformer-Backbone im Flair-Tagger nicht gefunden.", file=sys.stderr); sys.exit(1)
    base, encoder = _get_base_and_encoder(hf_model)
    if encoder is None:
        print("[Fehler] Kein Encoder im HF-Backbone gefunden – Abbruch.", file=sys.stderr); sys.exit(1)

    meta = {}

    # 1) Layer-Drop (optional)
    if args.keep_last_layers is not None:
        total, kept = _drop_layers(encoder, base, args.keep_last_layers)
        meta.update({"original_layers": total, "kept_layers": kept})
        print(f"[OK] Layer-Drop: {total} -> {kept} Layer.")

    # 2) Head-Pruning (optional)
    if args.prune_heads_per_layer > 0:
        hp = _head_prune(base, args.prune_heads_per_layer)
        meta.update({"heads_removed_per_layer": hp["per_layer"], "heads_kept_per_layer": hp["kept_per_layer"]})
        print(f"[OK] Head-Pruning: pro Layer {hp['per_layer']} Köpfe entfernt.")

    # 3) Warm-up (optional)
    if args.warmup_text:
        try:
            s = Sentence(args.warmup_text); tagger.predict(s)
            examples = [(e.text, e.tag, float(f"{e.score:.4f}")) for e in s.get_spans("ner")]
            print("[OK] Warm-up:", examples)
        except Exception as e:
            print(f"[Warn] Warm-up fehlgeschlagen: {e}", file=sys.stderr)

    # 4) HF-Backbone + Tokenizer speichern (physisch geschrumpft)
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

    # 5) Flair-Embeddings auf den geschrumpften Backbone zeigen lassen
    try:
        tagger.embeddings.model = AutoModel.from_pretrained(hf_dir)
        tagger.embeddings.tokenizer = AutoTokenizer.from_pretrained(hf_dir)
        tagger.embeddings.model_name = str(hf_dir)
    except Exception as e:
        print(f"[Fehler] Re-Wiring der Flair-Embeddings fehlgeschlagen: {e}", file=sys.stderr); sys.exit(1)

    # 6) Gesamten Flair-Tagger speichern
    flair_path = out_dir / "model.pt"
    try:
        tagger.save(str(flair_path))
        print(f"[OK] Flair-Tagger gespeichert unter: {flair_path}")
    except Exception as e:
        print(f"[Fehler] Speichern des Flair-Taggers fehlgeschlagen: {e}", file=sys.stderr); sys.exit(1)

    # 7) Metadaten
    meta.update({
        "model_id_source": args.model_id,
        "output_dir": str(out_dir),
        "hf_dir": str(hf_dir),
        "flair_model_path": str(flair_path),
    })
    with open(out_dir / "shrink_info.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[OK] Metadaten gespeichert: {out_dir / 'shrink_info.json'}")

if __name__ == "__main__":
    main()
