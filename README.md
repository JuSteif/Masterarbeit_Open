# Masterarbeit_Open

## Projektstruktur (Auswahl)
- `Baseline/Execute.py`: Baseline-Evaluation (F1, Energie, Speicher).
- `Baseline/DownloadModel.py`: HunFlair2 lokal herunterladen.
- `Pruning/PruneAH.py`, `Pruning/PruneFFN.py`: strukturelles Head- und FFN-Pruning; `Pruning/exe2.py` evaluiert die Modelle.
- `Quantisation/`: Quantisierung (weight-only, static/dynamic) und Evaluation, inkl. `Quantisation/quantization_cli.py` und `Quantisation/Execute.py`.
- `DynamicBatching/`: dynamisches Batching (Token- und Satzlimits) sowie Streaming; `ExecuteLog`/`ExecuteStreamLog` schreiben Energie-Logs.
- `Combined/`: kombiniertes Pruning + Quantisierung (`Combined/Create.py`, `Combined/Execute.py`).
- `Dataset/`: Konvertiert BigBio-Datensaetze (z.B. MedMentions, SourceData-NLP, tmVar v3, Verspoor 2013, BioID) in JSON; `Dataset/CombineAllJSON.py` mischt zu `merged_biomed_ner.json`.
- `EnergyMeter.py` und `LogEnergyTime.py`: CPU/GPU-Energie- und Speichertracking.
- `execute_all_exp.sh`: kompletter Experiment-Lauf (Baseline, Pruning, Quantisierung, Dynamic Batching, Combined).

## Datenformat
JSON-Array mit Records im Format:
`{"id": ..., "text": "...", "gold_entities": [{"start": 0, "end": 4, "label": "GENE"}, ...]}`

Die Evaluationsskripte schreiben Vorhersagen als `pred_entities` (Tuples `start,end,label`) in-memory
und exportieren CSVs mit F1, Laufzeit, Energie und Speicher.

## Schnellstart
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional: `.env` mit `HUGGINGFACE=<token>` fuer Modelle wie `MilosKosRad/BioNER`.

Beispiel Baseline:
```bash
python3 Baseline/Execute.py \
  --json Dataset/merged_biomed_ner.json \
  --csv Baseline/results_baseline.csv \
  --runs 10 \
  --model Baseline/hunflair2-ner \
  --device cuda
```

Komplette Experimente:
```bash
./execute_all_exp.sh
```

Hinweis: `execute_all_exp.sh` erwartet JSON-Datensaetze und Modelle an den in den Skripten
referenzierten Pfaden (z.B. `Baseline/merged_biomed_ner.json`, `Quantisation/merged_biomed_ner.json`).
Falls noetig, Pfade/Flags anpassen oder Dateien kopieren.
