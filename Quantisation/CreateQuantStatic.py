import torch
import torch.nn as nn
from flair.models import SequenceTagger
from flair.data import Sentence
from torchao.quantization import quantize_
import os

# -----------------------------------------------------------------------------
# SETUP & IMPORTS
# -----------------------------------------------------------------------------

try:
    from torchao.quantization import Float8StaticActivationFloat8WeightConfig
except ImportError:
    try:
        from torchao.quantization.quant_api import Float8StaticActivationFloat8WeightConfig
    except ImportError:
        from torchao.quantization.utils import Float8StaticActivationFloat8WeightConfig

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

print("Lade HunFlair2 (Original)...")
tagger = SequenceTagger.load("hunflair/hunflair2-ner")
model, hf_tokenizer, hf_config = get_internal_transformer_components(tagger)

if model is None:
    raise ValueError("Internes Transformer-Modell nicht gefunden.")

model.to("cuda")

# ---------------------------------------------------------
# SCHRITT 1: VORBEREITUNG & HOOKS
# ---------------------------------------------------------
activation_stats = {}

def get_activation_hook(name):
    def hook(module, input, output):
        if isinstance(input, tuple): x = input[0]
        else: x = input
        current_max = x.abs().max().detach()
        if name in activation_stats:
            activation_stats[name] = torch.max(activation_stats[name], current_max)
        else:
            activation_stats[name] = current_max
    return hook

hooks = []
linear_layers_to_quantize = []

print("Setze Hooks...")
for name, module in model.named_modules():
    if isinstance(module, nn.Linear):
        # Pooler/Classifier auslassen für Stabilität
        if "pooler" in name or "classifier" in name:
            continue
        h = module.register_forward_hook(get_activation_hook(name))
        hooks.append(h)
        linear_layers_to_quantize.append((name, module))

# ---------------------------------------------------------
# SCHRITT 2: KALIBRIERUNG (40+ Sätze)
# ---------------------------------------------------------
print("Starte Kalibrierung...")

sentences_text = [
    # Chemicals
    "The patient was treated with daily doses of Aspirin.",
    "Metformin is commonly used to treat type 2 diabetes.",
    "Injection of sodium chloride solution showed no side effects.",
    "Cisplatin resistance is a major hurdle in cancer therapy.",
    "Exposure to benzene can cause severe health issues.",
    "The doctor prescribed Ibuprofen for the inflammation.",
    "Dopamine levels were measured in the striatum.",
    "Treatment with cyclosporine A prevented rejection.",
    "Lithium is used for bipolar disorder management.",
    "Ethanol consumption affects liver function.",
    # Diseases
    "The diagnosis confirmed acute myeloid leukemia.",
    "Symptoms include hypertension and tachycardia.",
    "He suffered from chronic kidney disease for years.",
    "Cases of malaria caused by Plasmodium falciparum are rising.",
    "Alzheimer's disease leads to progressive memory loss.",
    "The outbreak of SARS-CoV-2 changed global health policies.",
    "Patients with rheumatoid arthritis experience joint pain.",
    "Melanoma is the most dangerous form of skin cancer.",
    "Cystic fibrosis is a genetic disorder affecting the lungs.",
    "Myocardial infarction requires immediate medical attention.",
    # Genes
    "Mutations in the TP53 gene are found in many cancers.",
    "Expression of EGFR was upregulated in the tumor tissue.",
    "The BRCA1 gene is linked to breast cancer risk.",
    "Insulin receptor signaling is crucial for metabolism.",
    "TNF-alpha levels were elevated in the blood.",
    "We analyzed the mRNA levels of GAPDH as a control.",
    "The KRAS mutation was identified in the biopsy.",
    "HER2 overexpression is a target for specific therapies.",
    "Hemoglobin consists of alpha and beta subunits.",
    "Transcription of the MYC oncogene was suppressed.",
    # Species
    "Experiments were conducted on Wistar rats.",
    "Tissue samples from Mus musculus were analyzed.",
    "Escherichia coli was used for cloning purposes.",
    "The virus was isolated from Macaca mulatta.",
    "Drosophila melanogaster is a model for genetic studies.",
    "Staphylococcus aureus causes skin infections.",
    "Caenorhabditis elegans is used in aging research.",
    "Zebrafish (Danio rerio) embryos were observed.",
    "Yeast cells (Saccharomyces cerevisiae) were fermented.",
    "The vaccine was tested on guinea pigs.",
    # Cell Lines & Methods
    "HeLa cells were transfected with the plasmid.",
    "Viability of MCF-7 cells decreased after treatment.",
    "HEK293 cells were used for protein production.",
    "Jurkat T cells were stimulated with PMA.",
    "CHO cells are standard for antibody production.",
    "Histological staining revealed abnormal morphology.",
    "Western blot analysis confirmed protein presence.",
    "PCR was performed to amplify the DNA sequence."
]

calibration_sentences = [Sentence(s) for s in sentences_text]

with torch.no_grad():
    batch_size = 8
    for i in range(0, len(calibration_sentences), batch_size):
        batch = calibration_sentences[i:i + batch_size]
        tagger.predict(batch)

print(f"Kalibrierung abgeschlossen. Statistiken für {len(activation_stats)} Layer.")
for h in hooks: h.remove()

# ---------------------------------------------------------
# SCHRITT 3: QUANTISIERUNG
# ---------------------------------------------------------
print("Wende Static Float8 Quantisierung an...")

FLOAT8_MAX = 448.0
SAFETY_MARGIN = 0.8
TARGET_MAX = FLOAT8_MAX * SAFETY_MARGIN

count = 0
for name, module in linear_layers_to_quantize:
    if name in activation_stats:
        observed_max = activation_stats[name].float()
        if observed_max < 1e-6:
            observed_max = torch.tensor(1.0, device="cuda")

        scale_factor = TARGET_MAX / observed_max
        scale_tensor = scale_factor.to("cuda")

        config = Float8StaticActivationFloat8WeightConfig(scale=scale_tensor)
        quantize_(module, config)
        count += 1

print(f"{count} Layer erfolgreich quantisiert.")

# ---------------------------------------------------------
# SCHRITT 4: VALIDIERUNG
# ---------------------------------------------------------
print("\nTest-Inferenz:")
test_sentences = [
    Sentence("Intravenous injection of insulin caused hypoglycemia."),
    Sentence("Mutation in EGFR is associated with lung cancer.")
]
tagger.predict(test_sentences)

for s in test_sentences:
    print(f"Tags: {s.get_labels()}")

# ---------------------------------------------------------
# SCHRITT 5: SPEICHERN ALS model.pt
# ---------------------------------------------------------
OUTPUT_DIR = "hunflair2_quantized_float8"

print(f"\nSpeichere Modell in Ordner: {OUTPUT_DIR} ...")

# 1. Ordner erstellen
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Modell speichern als model.pt (Flair Standard)
model_save_path = os.path.join(OUTPUT_DIR, "model.pt")
tagger.save(model_save_path)
print(f"-> Modell gespeichert: {model_save_path}")

# 3. Tokenizer und Config auch speichern (optional, aber nützlich für Metadaten)
if hf_tokenizer and hf_config:
    print("-> Speichere Tokenizer und Config Metadaten...")
    try:
        hf_tokenizer.save_pretrained(OUTPUT_DIR)
        hf_config.save_pretrained(OUTPUT_DIR)
    except Exception as e:
        print(f"Warnung beim Speichern von Config/Tokenizer: {e}")

print("\nFertig! Laden mit:")
print(f"tagger = SequenceTagger.load('{model_save_path}')")