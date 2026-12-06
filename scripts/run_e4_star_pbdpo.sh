#!/usr/bin/env bash
# ==============================================================================
# 运行升级版 E4* (Prior-Balanced DPO + NLL Regularization, pref_ftx=1.0)
# 直接复用已训好的 E2 SFT LoRA 权重，单数据集仅需约 8–10 分钟！
#
# 用法:
#   bash scripts/run_e4_star_pbdpo.sh restaurants 42
#   bash scripts/run_e4_star_pbdpo.sh laptops 42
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
echo " Running E4* (PB-DPO + NLL Reg) | Dataset: ${DATASET} | Seed: ${SEED}"
echo "================================================================"

# 1. 构造先验均衡难样本 DPO 数据集（1 秒完成）
cd "${ROOT_DIR}"
python scripts/build_balanced_dpo.py --dataset "${DATASET}" --seed "${SEED}" --register_lf

# 2. 如果 e2_sft_merged 已被上一轮清理，则从 saves/e2_sft 快速重新合并（约 40 秒）
if [ ! -d "${MERGED_DIR}/e2_sft_merged" ]; then
  echo ">>> Re-merging E2 SFT adapter as DPO reference base..."
  cd "${LF_DIR}"
  llamafactory-cli export "${CFG_DIR}/merge_sft.yaml"
fi

# 3. 写入 PB-DPO 配置（关键改进：pref_beta=0.2, pref_ftx=1.0 防止 chosen 概率坍塌, lr=3e-6）
cat > "${CFG_DIR}/dpo_pbdpo.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
stage: dpo
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: all
pref_beta: 0.2
pref_ftx: 1.0
pref_loss: sigmoid
dataset: ${DATASET}_ca_thor_dpo_balanced
template: qwen
cutoff_len: 1024
overwrite_cache: true
preprocessing_num_workers: 8
output_dir: ${SAVE_DIR}/e4_pbdpo
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 3.0e-6
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
gradient_checkpointing: true
seed: ${SEED}
EOF

cat > "${CFG_DIR}/merge_pbdpo.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
adapter_name_or_path: ${SAVE_DIR}/e4_pbdpo
template: qwen
export_dir: ${MERGED_DIR}/e4_pbdpo_merged
export_size: 4
export_device: cpu
export_legacy_format: false
EOF

# 4. 训练 PB-DPO -> 合并 -> 统一评测 + E5 置信度门控扫描
cd "${LF_DIR}"
llamafactory-cli train "${CFG_DIR}/dpo_pbdpo.yaml"
llamafactory-cli export "${CFG_DIR}/merge_pbdpo.yaml"

cd "${ROOT_DIR}"
python scripts/eval_ca_thor_gated.py \
  --dataset "${DATASET}" \
  --model_path "${MERGED_DIR}/e4_pbdpo_merged" \
  --tag "e4_pbdpo_s${SEED}" \
  --seed "${SEED}" \
  --run_gated \
  --compare_log "${LOG_DIR}/e2_sft_s${SEED}_${DATASET}.jsonl"

# 清理中间 SFT 合并权重（保留最终 PB-DPO 合并权重）
rm -rf "${MERGED_DIR}/e2_sft_merged"

echo "================================================================"
echo " E4* PB-DPO Finished! Logs saved under ${LOG_DIR}"
echo "================================================================"