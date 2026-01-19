#!/usr/bin/env bash
# continue on errors so all experiments are attempted
set +e
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Baseline: 10 Runs
python3 Baseline/Execute.py \
  --json Baseline/merged_biomed_ner.json \
  --csv Baseline/results_baseline.csv \
  --runs 10 \
  --max-sentences-per-batch 16 \
  --model Baseline/hunflair2-ner

# Helper: evaluate a model with exe2 (10 runs, GPU if available)
eval_model() {
  local model_path="$1"
  local csv_path="$2"
  python3 Pruning/exe2.py \
    --json Pruning/merged_biomed_ner.json \
    --csv "$csv_path" \
    --runs 10 \
    --model "$model_path" \
    --device cuda
}

# Pruning: Attention Heads (match existing folders)
for HEADS in 2 4 6; do
  OUT_DIR="Pruning/hunflair2_${HEADS}_HA"
  python3 Pruning/PruneAH.py \
    --model-id hunflair/hunflair2-ner \
    --output-dir "$OUT_DIR" \
    --prune-heads-per-layer "$HEADS"

  eval_model "$OUT_DIR/model.pt" "Pruning/results_${HEADS}_HA.csv"
done

# Pruning: FFN Channels (match existing folders)
for PCT in 10 20 25 30 40; do
  OUT_DIR="Pruning/hunflair2_${PCT}_FNN"
  python3 Pruning/PruneFFN.py \
    --model-id hunflair/hunflair2-ner \
    --output-dir "$OUT_DIR" \
    --ffn-prune-percent "$PCT" \
    --min-channels 128

  eval_model "$OUT_DIR/model.pt" "Pruning/results_${PCT}_FNN.csv"
done



# Quantization: create weight-only models (int8, int4, float8)
for QM in int8 int4 float8; do
  (cd Quantisation && python3 CreateQuantWeightsOnly.py --quant_method "$QM")
done

# Quantization: create static float8 model
(cd Quantisation && python3 CreateQuantStatic.py)

# Helper: evaluate quantized models
eval_quant_execute() {
  local model_path="$1"
  local csv_path="$2"
  (cd Quantisation && python3 QuantExecute.py \
    --json merged_biomed_ner.json \
    --csv "$csv_path" \
    --runs 10 \
    --model "$model_path" \
    --device cuda) || echo "[Warn] QuantExecute eval failed for $model_path"
}

eval_quant_execute2() {
  local model_path="$1"
  local csv_path="$2"
  (cd Quantisation && python3 QuantExecute2.py \
    --json merged_biomed_ner.json \
    --csv "$csv_path" \
    --runs 10 \
    --model "$model_path" \
    --device cuda) || echo "[Warn] QuantExecute2 eval failed for $model_path"
}

# Float16 baseline evaluation
(cd Quantisation && python3 QuantExecute16.py \
  --json merged_biomed_ner.json \
  --csv results_quant16.csv \
  --runs 10 \
  --model hunflair/hunflair2-ner \
  --device cuda) || echo "[Warn] QuantExecute16 failed"

# Evaluate quantized models
eval_quant_execute "quantized_model_weights_only_float8/model.pt" "results_weight_only_float8.csv"
eval_quant_execute "hunflair2_quantized_float8/model.pt" "results_static_float8.csv"
eval_quant_execute "quantized_model_weights_only_int8/model.pt" "results_weight_only_int8.csv"
eval_quant_execute2 "quantized_model_weights_only_int4/model.pt" "results_weight_only_int4.csv"




# Dynamic Batching evaluations (max_tokens_per_batch, max_sentences_per_batch)
python3 DynamicBatching/Execute.py \
  --json DynamicBatching/merged_biomed_ner.json \
  --csv DynamicBatching/results_1500_32.csv \
  --runs 10 \
  --model DynamicBatching/hunflair2-ner \
  --device cuda \
  --max_tokens_per_batch 1500 \
  --max_sentences_per_batch 32

python3 DynamicBatching/Execute.py \
  --json DynamicBatching/merged_biomed_ner.json \
  --csv DynamicBatching/results_5000_64.csv \
  --runs 10 \
  --model DynamicBatching/hunflair2-ner \
  --device cuda \
  --max_tokens_per_batch 5000 \
  --max_sentences_per_batch 64

python3 DynamicBatching/Execute.py \
  --json DynamicBatching/merged_biomed_ner.json \
  --csv DynamicBatching/results_10000_128.csv \
  --runs 10 \
  --model DynamicBatching/hunflair2-ner \
  --device cuda \
  --max_tokens_per_batch 10000 \
  --max_sentences_per_batch 128

python3 DynamicBatching/Execute.py \
  --json DynamicBatching/merged_biomed_ner.json \
  --csv DynamicBatching/results_15000_160.csv \
  --runs 10 \
  --model DynamicBatching/hunflair2-ner \
  --device cuda \
  --max_tokens_per_batch 15000 \
  --max_sentences_per_batch 160




# Dynamic Batching Stream evaluations (max_tokens_per_batch, max_sentences_per_batch)
python3 DynamicBatching/Execute_Stream.py \
  --json DynamicBatching/merged_biomed_ner.json \
  --csv DynamicBatching/results_1500_32_stream.csv \
  --runs 10 \
  --model DynamicBatching/hunflair2-ner \
  --device cuda \
  --max_tokens_per_batch 1500 \
  --max_sentences_per_batch 32

python3 DynamicBatching/Execute_Stream.py \
  --json DynamicBatching/merged_biomed_ner.json \
  --csv DynamicBatching/results_5000_64_stream.csv \
  --runs 10 \
  --model DynamicBatching/hunflair2-ner \
  --device cuda \
  --max_tokens_per_batch 5000 \
  --max_sentences_per_batch 64

python3 DynamicBatching/Execute_Stream.py \
  --json DynamicBatching/merged_biomed_ner.json \
  --csv DynamicBatching/results_10000_128_stream.csv \
  --runs 10 \
  --model DynamicBatching/hunflair2-ner \
  --device cuda \
  --max_tokens_per_batch 10000 \
  --max_sentences_per_batch 128

python3 DynamicBatching/Execute_Stream.py \
  --json DynamicBatching/merged_biomed_ner.json \
  --csv DynamicBatching/results_15000_160_stream.csv \
  --runs 10 \
  --model DynamicBatching/hunflair2-ner \
  --device cuda \
  --max_tokens_per_batch 15000 \
  --max_sentences_per_batch 160




#Combined

python3 Combined/PruneAH.py \
    --model-id hunflair/hunflair2-ner \
    --output-dir Combined/pq_pruned \
    --keep-last-layers 12 \
    --prune-heads-per-layer 2 \
    --warmup-text "Patient presented with glioblastoma."

python3 Combined/QuantExecute16.py \
    --json Combined/merged_biomed_ner.json \
    --csv Combined/results_pruned_fp16.csv \
    --model Combined/pq_pruned \
    --runs 10 \
    --device cuda \
    --max-sentences-per-batch 16

python3 Combined/Create.py \
    --model-id hunflair/hunflair2-ner \
    --output-dir Combined/pq_float8 \
    --keep-last-layers 12 \
    --prune-heads-per-layer 4 \
    --quant-method float8

python3 Combined/Execute.py \
    --csv Combined/results_pq_float8_eval.csv \
    --dataset-path Dataset/merged_biomed_ner.json \
    --model-path Combined/pq_float8 \
    --runs 10 \
    --device cuda

python3 Combined/Create.py \
    --model-id hunflair/hunflair2-ner \
    --output-dir Combined/pq_int8 \
    --keep-last-layers 12 \
    --prune-heads-per-layer 2 \
    --quant-method int8

python3 Combined/Execute.py \
    --csv Combined/results_pq_int8_eval.csv \
    --dataset-path Dataset/merged_biomed_ner.json \
    --model-path Combined/pq_int8 \
    --runs 10 \
    --device cuda