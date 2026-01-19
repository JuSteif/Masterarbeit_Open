import flair
from flair.models import SequenceTagger
from flair.data import Sentence
import torch
# HIER GEÄNDERT: int8_weight_only importieren
from torchao.quantization import quantize_, Int8WeightOnlyConfig


def load_and_quantize_hunflair():
    model_name = "hunflair/hunflair2-ner"

    print(f"Lade {model_name} (Original)...")
    tagger = SequenceTagger.load(model_name)

    print("Wende Int8 Weight-Only Quantisierung an (im RAM)...")

    # HIER GEÄNDERT: int8_weight_only() verwenden
    # Das reduziert den RAM-Verbrauch der Gewichte, lässt aber die Berechnungen
    # (Activations) meist in Float32/Bfloat16 laufen.
    quantize_(tagger.embeddings, Int8WeightOnlyConfig())

    # HIER NEU: Speichere das quantisierte Modell
    print("Speichere das quantisierte Modell nach 'quantized_model_from_main6'...")
    tagger.save('quantized_model_from_main6')
    print("Speichern abgeschlossen.")

    return tagger


def main():
    tagger = load_and_quantize_hunflair()

    print("Starte Prediction...")
    text = "Patient presented with glioblastoma."
    sentence = Sentence(text)
    tagger.predict(sentence)

    print(f"Erkannte Entities: {[e.text for e in sentence.get_spans('ner')]}")


if __name__ == "__main__":
    main()