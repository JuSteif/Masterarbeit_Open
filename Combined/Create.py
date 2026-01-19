
import flair
from flair.models import SequenceTagger
from flair.data import Sentence
import torch
from torchao.quantization import (
    quantize_,
    Int8WeightOnlyConfig,
    Float8WeightOnlyConfig,
)
import argparse
import sys
import os
from pathlib import Path
import json
from typing import Optional, Tuple

# --- Pruning Functions (from Pruning/PruneAH.py) ---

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
    for name in ["bert", "roberta", "deberta", "distilbert", "xlm_roberta"]:
        if hasattr(hf_model, name):
            base = getattr(hf_model, name)
            enc = getattr(base, "encoder", None) or getattr(base, "transformer", None)
            return base, enc
    return hf_model, getattr(hf_model, "encoder", None) or getattr(hf_model, "transformer", None)

def _drop_layers(encoder, base, keep_last_layers: int):
    import torch.nn as nn
    layers = getattr(encoder, "layer", None)
    if not isinstance(layers, nn.ModuleList):
        raise RuntimeError("Could not find encoder.layer - layer drop not possible.")
    total = len(layers)
    if keep_last_layers <= 0 or keep_last_layers > total:
        raise ValueError(f"--keep-last-layers must be 1..{total} (received: {keep_last_layers}).")
    if keep_last_layers == total:
        return total, total
    encoder.layer = nn.ModuleList(list(layers)[-keep_last_layers:])
    if hasattr(base, "config"):
        base.config.num_hidden_layers = keep_last_layers
    return total, keep_last_layers

def _head_prune(base, heads_per_layer: int):
    n_layers = getattr(base.config, "num_hidden_layers", None)
    n_heads = getattr(base.config, "num_attention_heads", None)
    if not n_layers or not n_heads:
        raise RuntimeError("Backbone config has no head/layer specs - head pruning not possible.")
    if heads_per_layer <= 0:
        return {"per_layer": 0, "kept_per_layer": n_heads}
    if heads_per_layer >= n_heads:
        raise ValueError(f"--prune-heads-per-layer must be < num_attention_heads ({n_heads}).")
    to_prune = {i: list(range(n_heads - heads_per_layer, n_heads)) for i in range(n_layers)}
    base.prune_heads(to_prune)
    return {"per_layer": heads_per_layer, "kept_per_layer": n_heads - heads_per_layer}

def apply_pruning(tagger, keep_last_layers, prune_heads_per_layer):
    """Applies structural pruning to the model in memory."""
    hf_model = _find_hf_submodel(tagger)
    if hf_model is None:
        raise RuntimeError("Transformer backbone in Flair tagger not found.")
    base, encoder = _get_base_and_encoder(hf_model)
    if encoder is None:
        raise RuntimeError("No encoder in HF backbone found - aborting.")

    meta = {}
    if keep_last_layers is not None:
        total, kept = _drop_layers(encoder, base, keep_last_layers)
        meta.update({"original_layers": total, "kept_layers": kept})
        print(f"[Pruning] Layer-Drop: {total} -> {kept} layers.")

    if prune_heads_per_layer > 0:
        hp = _head_prune(base, prune_heads_per_layer)
        meta.update({"heads_removed_per_layer": hp["per_layer"], "heads_kept_per_layer": hp["kept_per_layer"]})
        print(f"[Pruning] Head-Pruning: {hp['per_layer']} heads removed per layer.")
    
    return tagger, meta

# --- Quantization Functions (from Quantisation/CreateQuantWeightsOnly.py) ---

QUANT_CONFIGS = {
    "int8": Int8WeightOnlyConfig,
    "float8": Float8WeightOnlyConfig,
}

def apply_quantization(tagger, quant_config):
    """Applies weight-only quantization to the model in memory."""
    print("Converting full model to BFloat16 and moving to CUDA...")
    tagger.to("cuda")
    tagger.to(dtype=torch.bfloat16)
    
    print(f"Applying {quant_config.__name__} Weight-Only Quantization...")
    quantize_(tagger.embeddings, quant_config())
    return tagger

# --- Main Combined Script ---

def main():
    parser = argparse.ArgumentParser(
        description="Prune and quantize a HunFlair model."
    )
    # Pruning args
    parser.add_argument("--model-id", default="hunflair/hunflair2-ner", help="HF/Flair model ID or path.")
    parser.add_argument("--output-dir", default="combined_model", help="Output directory for the processed model.")
    parser.add_argument("--keep-last-layers", type=int, default=None, help="Keep only the last N encoder layers.")
    parser.add_argument("--prune-heads-per-layer", type=int, default=0, help="Prune H attention heads per layer.")

    # Quantization args
    parser.add_argument(
        "--quant-method",
        type=str,
        choices=QUANT_CONFIGS.keys(),
        required=True,
        help=f"The quantization method to use after pruning. Choices: {list(QUANT_CONFIGS.keys())}",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_backbone_dir = out_dir / "hf_backbone"
    hf_backbone_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Model
    print(f"Loading model '{args.model_id}'...")
    tagger = SequenceTagger.load(args.model_id)

    # 2. Prune Model in-memory
    print("Applying pruning...")
    tagger, prune_meta = apply_pruning(tagger, args.keep_last_layers, args.prune_heads_per_layer)
    if not prune_meta:
        print("No pruning steps were applied.")

    # 3. Save the pruned backbone before quantization
    print(f"Saving the pruned HF backbone to '{hf_backbone_dir}'...")
    hf_model = _find_hf_submodel(tagger)
    tokenizer = getattr(tagger.embeddings, "tokenizer", None)
    
    if not (hf_model and tokenizer):
        print("Error: Could not find HF model or tokenizer.", file=sys.stderr)
        sys.exit(1)
        
    hf_model.save_pretrained(hf_backbone_dir)
    tokenizer.save_pretrained(hf_backbone_dir)
    print(f"Saved HF backbone and tokenizer to '{hf_backbone_dir}'")

    # 4. Re-wire tagger to use the saved, pruned backbone for a clean state
    print("Reloading and re-wiring tagger with pruned backbone...")
    tagger.embeddings.model_name = str(hf_backbone_dir)
    from transformers import AutoModel
    tagger.embeddings.model = AutoModel.from_pretrained(hf_backbone_dir)
    tagger.embeddings.tokenizer = tokenizer # Already have the object

    # 5. Quantize the pruned model
    quant_name = args.quant_method
    quant_config = QUANT_CONFIGS.get(quant_name)
    if quant_config is None:
        print(f"Error: Unknown quantization method '{quant_name}'", file=sys.stderr)
        sys.exit(1)
    
    print(f"Applying quantization: {quant_name}")
    tagger = apply_quantization(tagger, quant_config)

    # 6. Save the final (pruned AND quantized) Flair tagger
    print(f"Saving the final processed model to '{out_dir}'...")
    model_save_path = out_dir / "model.pt"
    tagger.save(model_save_path)
    print(f"-> Full Flair model saved: {model_save_path}")

    # 7. Save Metadata
    meta = {
        "source_model": args.model_id,
        "pruning_config": prune_meta,
        "quantization_config": {
            "method": quant_name,
        },
        "output_directory": str(out_dir),
    }
    with open(out_dir / "processing_info.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"-> Metadata saved to {out_dir / 'processing_info.json'}")

    # 8. Test Prediction
    print("\nRunning test prediction with the final model...")
    text = "Patient presented with glioblastoma."
    sentence = Sentence(text)
    tagger.predict(sentence)
    print(f"Detected Entities: {[e.text for e in sentence.get_spans('ner')]}")


if __name__ == "__main__":
    main()
