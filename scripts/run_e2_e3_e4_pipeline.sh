#!/usr/bin/env bash
# ==============================================================================
# 路线 A 一键流水线脚本：E2 (CA-THOR SFT) -> E3 (Random-DPO) -> E4 (Hard-DPO) -> E5 (置信度门控)
#
# 用法:
#   bash scripts/run_e2_e3_e4_pipeline.sh restaurants 42
#   bash scripts/run_e2_e3_e4_pipeline.sh laptops 42
#   # 后续跑 3 种子均值时，仅需把末尾 42 依次换成 1024 和 2026
# ==============================================================================

set -euo pipefail

DATASET="${1:-restaurants}"
SEED="${2:-42}"

ROOT_DIR="${HOME}/absa_project"
LF_DIR="${ROOT_DIR}/LlamaFactory"
BASE_MODEL="${ROOT_DIR}/models/Qwen2.5-7B-Instruct"
CFG_DIR="${ROOT_DIR}/configs/${DATASET}_s${SEED}"
SAVE_DIR="${ROOT_DIR}/saves/${DATASET}_s${SEED}"
MERGED_DIR="${ROOT_DIR}/models/merged_${DATASET}_s${SEED}"
LOG_DIR="${ROOT_DIR}/logs"

mkdir -p "${CFG_DIR}" "${SAVE_DIR}" "${MERGED_DIR}" "${LOG_DIR}"

echo "================================================================"
echo " Starting Route-A Pipeline | Dataset: ${DATASET} | Seed: ${SEED}"
echo "================================================================"

# ---------- 1. 生成 E2 (CA-THOR LoRA-SFT) 配置 ----------
cat > "${CFG_DIR}/sft.yaml" <<EOF
model_name_or_path: ${BASE_MODEL}
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target: all
dataset: ${DATASET}_ca_thor_sft
template: qwen
cutoff_len: 1024
overwrite_cache: true
preprocessing_num_workers: 8
output_dir: ${SAVE_DIR}/e2_sft
logging_steps: 20
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
gradient_checkpointing: true
seed: ${SEED}
EOF

cat > "${CFG_DIR}/merge_sft.yaml" <<EOF
model_name_or_path: ${BASE_MODEL}
adapter_name_or_path: ${SAVE_DIR}/e2_sft
template: qwen
export_dir: ${MERGED_DIR}/e2_sft_merged
export_size: 4
export_device: cpu
export_legacy_format: false
EOF

# ---------- 2. 生成 E3 (Random-Negative LoRA-DPO 对照组) 配置 ----------
cat > "${CFG_DIR}/dpo_rand.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
stage: dpo
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: all
pref_beta: 0.1
pref_loss: sigmoid
dataset: ${DATASET}_ca_thor_dpo_rand
template: qwen
cutoff_len: 1024
overwrite_cache: true
preprocessing_num_workers: 8
output_dir: ${SAVE_DIR}/e3_dpo_rand
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-6
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
gradient_checkpointing: true
seed: ${SEED}
EOF

cat > "${CFG_DIR}/merge_dpo_rand.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
adapter_name_or_path: ${SAVE_DIR}/e3_dpo_rand
template: qwen
export_dir: ${MERGED_DIR}/e3_dpo_rand_merged
export_size: 4
export_device: cpu
export_legacy_format: false
EOF

# ---------- 3. 生成 E4 (Hard-Sample LoRA-DPO 完整方法) 配置 ----------
cat > "${CFG_DIR}/dpo_hard.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
stage: dpo
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: all
pref_beta: 0.1
pref_loss: sigmoid
dataset: ${DATASET}_ca_thor_dpo_hard
template: qwen
cutoff_len: 1024
overwrite_cache: true
preprocessing_num_workers: 8
output_dir: ${SAVE_DIR}/e4_dpo_hard
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 5.0e-6
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
gradient_checkpointing: true
seed: ${SEED}
EOF

cat > "${CFG_DIR}/merge_dpo_hard.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
adapter_name_or_path: ${SAVE_DIR}/e4_dpo_hard
template: qwen
export_dir: ${MERGED_DIR}/e4_dpo_hard_merged
export_size: 4
export_device: cpu
export_legacy_format: false
EOF

# ---------- 执行阶段 E2: SFT 训练 -> 合并 -> 评测 ----------
echo ">>> [1/3] Running E2: CA-THOR LoRA-SFT ..."
cd "${LF_DIR}"
llamafactory-cli train "${CFG_DIR}/sft.yaml"
llamafactory-cli export "${CFG_DIR}/merge_sft.yaml"

cd "${ROOT_DIR}"
python scripts/eval_ca_thor_gated.py \
  --dataset "${DATASET}" \
  --model_path "${MERGED_DIR}/e2_sft_merged" \
  --tag "e2_sft_s${SEED}" \
  --seed "${SEED}" \
  --compare_log "${LOG_DIR}/e1_zeroshot_${DATASET}.jsonl"

# ---------- 执行阶段 E3: Random-DPO 训练 -> 合并 -> 评测 -> 清理大权重 ----------
echo ">>> [2/3] Running E3: Random-Negative LoRA-DPO (Ablation Control) ..."
cd "${LF_DIR}"
llamafactory-cli train "${CFG_DIR}/dpo_rand.yaml"
llamafactory-cli export "${CFG_DIR}/merge_dpo_rand.yaml"

cd "${ROOT_DIR}"
python scripts/eval_ca_thor_gated.py \
  --dataset "${DATASET}" \
  --model_path "${MERGED_DIR}/e3_dpo_rand_merged" \
  --tag "e3_dpo_rand_s${SEED}" \
  --seed "${SEED}" \
  --compare_log "${LOG_DIR}/e2_sft_s${SEED}_${DATASET}.jsonl"

# 释放 E3 合并权重磁盘空间（LoRA adapter 仍完整保留在 saves/ 中，可随时重新导出）
rm -rf "${MERGED_DIR}/e3_dpo_rand_merged"

# ---------- 执行阶段 E4 & E5: Hard-DPO 训练 -> 合并 -> 评测 + 置信度门控扫描 ----------
echo ">>> [3/3] Running E4 (Hard-Sample DPO) + E5 (Confidence-Gated Sweep) ..."
cd "${LF_DIR}"
llamafactory-cli train "${CFG_DIR}/dpo_hard.yaml"
llamafactory-cli export "${CFG_DIR}/merge_dpo_hard.yaml"

cd "${ROOT_DIR}"
python scripts/eval_ca_thor_gated.py \
  --dataset "${DATASET}" \
  --model_path "${MERGED_DIR}/e4_dpo_hard_merged" \
  --tag "e4_dpo_hard_s${SEED}" \
  --seed "${SEED}" \
  --run_gated \
  --compare_log "${LOG_DIR}/e2_sft_s${SEED}_${DATASET}.jsonl"

# 释放 SFT 中间合并权重（保留最终 E4 合并权重用于后续跨域迁移与案例分析）
rm -rf "${MERGED_DIR}/e2_sft_merged"

echo "================================================================"
echo " Pipeline Finished! Logs saved under ${LOG_DIR}"
echo "================================================================"