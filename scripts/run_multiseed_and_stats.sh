#!/usr/bin/env bash
# ==============================================================================
# 审稿大修必做实验一键脚本（第二批：补跑 seed=1024 与 seed=2026，输出 3 种子 Mean ± Std）
#
# 彻底回应审稿人 Major Concern #5（单一种子方差与统计稳健性）：
#   在 restaurants 与 laptops 上补跑 seed=1024 和 seed=2026 的：
#   - E2 (CA-THOR LoRA-SFT)
#   - E3 (Random-Negative LoRA-DPO)
#   - E4* (Prior-Balanced DPO + NLL Reg, Ours)
#   并自动合并已有的 seed=42 结果，计算 3 种子 Mean ± Std 及多样本池化配对 t 检验！
#
# 用法:
#   nohup bash scripts/run_multiseed_and_stats.sh restaurants > logs/multiseed_rest.log 2>&1 &
#   nohup bash scripts/run_multiseed_and_stats.sh laptops > logs/multiseed_lap.log 2>&1 &
# ==============================================================================

set -euo pipefail

DATASET="${1:-restaurants}"
ROOT_DIR="${HOME}/absa_project"
LF_DIR="${ROOT_DIR}/LlamaFactory"
BASE_MODEL="${ROOT_DIR}/models/Qwen2.5-7B-Instruct"
LOG_DIR="${ROOT_DIR}/logs"

for SEED in 1024 2026; do
  echo "================================================================"
  echo " Multi-Seed Run | Dataset: ${DATASET} | Seed: ${SEED}"
  echo "================================================================"

  CFG_DIR="${ROOT_DIR}/configs/${DATASET}_s${SEED}"
  SAVE_DIR="${ROOT_DIR}/saves/${DATASET}_s${SEED}"
  MERGED_DIR="${ROOT_DIR}/models/merged_${DATASET}_s${SEED}"
  mkdir -p "${CFG_DIR}" "${SAVE_DIR}" "${MERGED_DIR}" "${LOG_DIR}"

  # 1. 重新按当前 SEED 构造均衡 DPO 数据集（包含随机种子差异）
  cd "${ROOT_DIR}"
  python scripts/build_balanced_dpo.py --dataset "${DATASET}" --seed "${SEED}" --register_lf

  # 2. E2 (CA-THOR LoRA-SFT)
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

  cd "${LF_DIR}"
  llamafactory-cli train "${CFG_DIR}/sft.yaml"
  llamafactory-cli export "${CFG_DIR}/merge_sft.yaml"

  cd "${ROOT_DIR}"
  python scripts/eval_ca_thor_gated.py \
    --dataset "${DATASET}" \
    --model_path "${MERGED_DIR}/e2_sft_merged" \
    --tag "e2_sft_s${SEED}" \
    --seed "${SEED}"

  # 3. E3 (Random-DPO)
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

  cd "${LF_DIR}"
  llamafactory-cli train "${CFG_DIR}/dpo_rand.yaml"
  llamafactory-cli export "${CFG_DIR}/merge_dpo_rand.yaml"

  cd "${ROOT_DIR}"
  python scripts/eval_ca_thor_gated.py \
    --dataset "${DATASET}" \
    --model_path "${MERGED_DIR}/e3_dpo_rand_merged" \
    --tag "e3_dpo_rand_s${SEED}" \
    --seed "${SEED}"

  rm -rf "${MERGED_DIR}/e3_dpo_rand_merged"

  # 4. E4* (PB-DPO + NLL Reg)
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

  cd "${LF_DIR}"
  llamafactory-cli train "${CFG_DIR}/dpo_pbdpo.yaml"
  llamafactory-cli export "${CFG_DIR}/merge_pbdpo.yaml"

  cd "${ROOT_DIR}"
  python scripts/eval_ca_thor_gated.py \
    --dataset "${DATASET}" \
    --model_path "${MERGED_DIR}/e4_pbdpo_merged" \
    --tag "e4_pbdpo_s${SEED}" \
    --seed "${SEED}" \
    --compare_log "${LOG_DIR}/e3_dpo_rand_s${SEED}_${DATASET}.jsonl"

  rm -rf "${MERGED_DIR}/e2_sft_merged" "${MERGED_DIR}/e4_pbdpo_merged"
done

# ---------- 汇总 3 种子 Mean ± Std ----------
echo ">>> Summarizing 3-Seed Mean ± Std for ${DATASET}..."
cd "${ROOT_DIR}"
python3 - "${DATASET}" "${LOG_DIR}" << 'PY'
import json, sys
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import ttest_rel

ds, log_dir = sys.argv[1], Path(sys.argv[2])
seeds = [42, 1024, 2026]

def eval_log(path):
    rows = [json.loads(l) for l in open(path)]
    yt = [r["gold_polarity"].lower() for r in rows]
    yp = [r["pred_polarity"].lower() for r in rows]
    imp = [bool(r["is_implicit"]) for r in rows]
    def _m(mask):
        t = [y for y, m in zip(yt, mask) if m]
        p = [y for y, m in zip(yp, mask) if m]
        return accuracy_score(t, p) * 100.0, f1_score(t, p, average="macro") * 100.0
    all_acc, all_f1 = _m([True]*len(rows))
    _, exp_f1 = _m([not m for m in imp])
    _, imp_f1 = _m(imp)
    ok = [int(a == b) for a, b in zip(yt, yp)]
    return all_acc, all_f1, exp_f1, imp_f1, ok

print(f"\n================ 3-Seed Summary ({ds}) ================")
pooled_ok = {}
for tag in ["e2_sft", "e3_dpo_rand", "e4_pbdpo"]:
    res = []
    ok_all = []
    for s in seeds:
        p = log_dir / f"{tag}_s{s}_{ds}.jsonl"
        if p.exists():
            a, f1, ef1, if1, ok = eval_log(p)
            res.append((a, f1, ef1, if1))
            ok_all.extend(ok)
    if res:
        arr = np.array(res)
        means, stds = arr.mean(axis=0), arr.std(axis=0)
        print(f"{tag:12s} | Acc: {means[0]:.2f}±{stds[0]:.2f} | F1_SA: {means[1]:.2f}±{stds[1]:.2f} | F1_ESA: {means[2]:.2f}±{stds[2]:.2f} | F1_ISA: {means[3]:.2f}±{stds[3]:.2f}")
        pooled_ok[tag] = ok_all

if "e4_pbdpo" in pooled_ok and "e2_sft" in pooled_ok:
    t, p = ttest_rel(pooled_ok["e4_pbdpo"], pooled_ok["e2_sft"])
    print(f"Pooled Paired t-test (E4* vs E2): t={t:.4f}, p={p:.4e}")
if "e4_pbdpo" in pooled_ok and "e3_dpo_rand" in pooled_ok:
    t, p = ttest_rel(pooled_ok["e4_pbdpo"], pooled_ok["e3_dpo_rand"])
    print(f"Pooled Paired t-test (E4* vs E3): t={t:.4f}, p={p:.4e}")
print("========================================================\n")
PY