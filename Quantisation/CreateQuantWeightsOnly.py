import flair
from flair.models import SequenceTagger
from flair.data import Sentence
import torch
# Import necessary quantization configurations and function from torchao
from torchao.quantization import (
    quantize_,
    Int8WeightOnlyConfig,
    Int4WeightOnlyConfig,
    Float8WeightOnlyConfig,
)
import argparse
import sys
import os

# Create a mapping from string identifiers to quantization configuration classes
QUANT_CONFIGS = {
    "int8": Int8WeightOnlyConfig,
    "int4": Int4WeightOnlyConfig,
    "float8": Float8WeightOnlyConfig,
}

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


def load_and_quantize_hunflair(quant_config, quant_name):
    """
    Loads the HunFlair model, applies the specified weight-only quantization,
    and saves the quantized model to a unique directory.
    """
    model_name = "hunflair/hunflair2-ner"
    output_dir = f"quantized_model_weights_only_{quant_name}"

    print(f"Lade {model_name} (Original)...")
    tagger = SequenceTagger.load(model_name)
    _, hf_tokenizer, hf_config = get_internal_transformer_components(tagger)

    print("Konvertiere gesamtes Modell zu BFloat16 und verschiebe auf CUDA...")

    # 1. Sicherstellen, dass wir auf CUDA sind
    tagger.to("cuda")

    # 2. ÄNDERUNG: Das GANZE Modell casten, damit auch der Classifier Head (Linear Layer)
    # bfloat16 ist. Sonst crasht es bei der Vorhersage.
    tagger.to(dtype=torch.bfloat16)

    print(f"Wende {quant_name} Weight-Only Quantisierung an...")

    # Quantisierung anwenden (torchao ignoriert Layer, die es nicht unterstützt, automatisch)
    # Wir wenden es explizit auf die Embeddings an, um sicherzugehen, dass der Transformer getroffen wird.
    quantize_(tagger.embeddings, quant_config())

    print(f"Speichere das quantisierte Modell nach '{output_dir}'...")
    os.makedirs(output_dir, exist_ok=True)
    model_save_path = os.path.join(output_dir, "model.pt")

    tagger.save(model_save_path)
    print(f"-> Modell gespeichert: {model_save_path}")

    if hf_tokenizer and hf_config:
        print("-> Speichere Tokenizer und Config Metadaten...")
        try:
            hf_tokenizer.save_pretrained(output_dir)
            hf_config.save_pretrained(output_dir)
        except Exception as e:
            print(f"Warnung beim Speichern von Config/Tokenizer: {e}")

    print("Speichern abgeschlossen.")
    return tagger

def main():
    """
    Parses command-line arguments to select a quantization method,
    applies it to the model, and runs a test prediction.
    """
    parser = argparse.ArgumentParser(
        description="Quantize a HunFlair model using different weight-only methods."
    )
    parser.add_argument(
        "--quant_method",
        type=str,
        choices=QUANT_CONFIGS.keys(),
        default="int8",
        help=f"The quantization method to use. Choices: {list(QUANT_CONFIGS.keys())}",
    )
    args = parser.parse_args()

    quant_name = args.quant_method
    quant_config = QUANT_CONFIGS.get(quant_name)

    if quant_config is None:
        print(f"Fehler: Unbekannte Quantisierungsmethode '{quant_name}'", file=sys.stderr)
        sys.exit(1)

    print(f"Gewählte Quantisierungsmethode: {quant_name}")
    tagger = load_and_quantize_hunflair(quant_config, quant_name)

    print("\nStarte Prediction mit dem quantisierten Modell...")
    text = "Patient presented with glioblastoma."
    sentence = Sentence(text)
    tagger.predict(sentence)

    print(f"Erkannte Entities: {[e.text for e in sentence.get_spans('ner')]}")


if __name__ == "__main__":
    main()
