#!/usr/bin/env bash
# ==============================================================================
# 审稿大修必做实验一键脚本（第一批：2×2 因子分解消融 + 同量级 7B 3-Hop 基线 + 显式错误诊断）
#
# 彻底回应审稿人 Major Concerns #1, #2, #3：
#   1) A1: Naive Hard-DPO + NLL (pref_ftx=1.0, 不平衡先验) -> 剥离 NLL 正则化的独立贡献
#   2) A2: PB-DPO w/o NLL (pref_ftx=0.0, 平衡先验)        -> 剥离先验平衡策略的独立贡献
#   3) B1: Qwen2.5-7B 3-Hop LoRA-SFT (去掉 Step 2 认知评估) -> 同量级 7B 公平对比
#   4) 自动打印 Restaurants Explicit 子集错例类别分布，精准定位 F1_ESA 下降根因
#
# 用法:
#   nohup bash scripts/run_revision_ablations.sh restaurants 42 > logs/rev_abl_rest_s42.log 2>&1 &
#   nohup bash scripts/run_revision_ablations.sh laptops 42 > logs/rev_abl_lap_s42.log 2>&1 &
# ==============================================================================

set -euo pipefail

DATASET="${1:-restaurants}"
SEED="${2:-42}"

ROOT_DIR="${HOME}/absa_project"
LF_DIR="${ROOT_DIR}/LlamaFactory"
BASE_MODEL="${ROOT_DIR}/models/Qwen2.5-7B-Instruct"
CFG_DIR="${ROOT_DIR}/configs/${DATASET}_rev_s${SEED}"
SAVE_DIR="${ROOT_DIR}/saves/${DATASET}_rev_s${SEED}"
MERGED_DIR="${ROOT_DIR}/models/merged_${DATASET}_s${SEED}"
LOG_DIR="${ROOT_DIR}/logs"

mkdir -p "${CFG_DIR}" "${SAVE_DIR}" "${MERGED_DIR}" "${LOG_DIR}"

echo "================================================================"
echo " Revision Batch 1 | Dataset: ${DATASET} | Seed: ${SEED}"
echo "================================================================"

# ---------- 0. 确保 E2 SFT 合并权重存在 ----------
if [ ! -d "${MERGED_DIR}/e2_sft_merged" ]; then
  echo ">>> Re-merging E2 SFT adapter..."
  cd "${LF_DIR}"
  llamafactory-cli export "${ROOT_DIR}/configs/${DATASET}_s${SEED}/merge_sft.yaml"
fi

# ---------- 1. A1: Naive Hard-DPO + NLL (pref_ftx=1.0, 不平衡先验) ----------
echo ">>> [1/3] Running A1: Naive Hard-DPO + NLL (Unbalanced Prior, lambda=1.0)..."
cat > "${CFG_DIR}/a1_naive_nll.yaml" <<EOF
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
dataset: ${DATASET}_ca_thor_dpo_hard
template: qwen
cutoff_len: 1024
overwrite_cache: true
preprocessing_num_workers: 8
output_dir: ${SAVE_DIR}/a1_naive_nll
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

cat > "${CFG_DIR}/merge_a1.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
adapter_name_or_path: ${SAVE_DIR}/a1_naive_nll
template: qwen
export_dir: ${MERGED_DIR}/a1_naive_nll_merged
export_size: 4
export_device: cpu
export_legacy_format: false
EOF

cd "${LF_DIR}"
llamafactory-cli train "${CFG_DIR}/a1_naive_nll.yaml"
llamafactory-cli export "${CFG_DIR}/merge_a1.yaml"

cd "${ROOT_DIR}"
python scripts/eval_ca_thor_gated.py \
  --dataset "${DATASET}" \
  --model_path "${MERGED_DIR}/a1_naive_nll_merged" \
  --tag "a1_naive_nll_s${SEED}" \
  --seed "${SEED}" \
  --compare_log "${LOG_DIR}/e4_pbdpo_s${SEED}_${DATASET}.jsonl"

rm -rf "${MERGED_DIR}/a1_naive_nll_merged"

# ---------- 2. A2: PB-DPO w/o NLL (pref_ftx=0.0, 平衡先验) ----------
echo ">>> [2/3] Running A2: PB-DPO w/o NLL (Prior-Balanced, lambda=0.0)..."
cat > "${CFG_DIR}/a2_pb_no_nll.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
stage: dpo
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: all
pref_beta: 0.2
pref_ftx: 0.0
pref_loss: sigmoid
dataset: ${DATASET}_ca_thor_dpo_balanced
template: qwen
cutoff_len: 1024
overwrite_cache: true
preprocessing_num_workers: 8
output_dir: ${SAVE_DIR}/a2_pb_no_nll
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

cat > "${CFG_DIR}/merge_a2.yaml" <<EOF
model_name_or_path: ${MERGED_DIR}/e2_sft_merged
adapter_name_or_path: ${SAVE_DIR}/a2_pb_no_nll
template: qwen
export_dir: ${MERGED_DIR}/a2_pb_no_nll_merged
export_size: 4
export_device: cpu
export_legacy_format: false
EOF

cd "${LF_DIR}"
llamafactory-cli train "${CFG_DIR}/a2_pb_no_nll.yaml"
llamafactory-cli export "${CFG_DIR}/merge_a2.yaml"

cd "${ROOT_DIR}"
python scripts/eval_ca_thor_gated.py \
  --dataset "${DATASET}" \
  --model_path "${MERGED_DIR}/a2_pb_no_nll_merged" \
  --tag "a2_pb_no_nll_s${SEED}" \
  --seed "${SEED}" \
  --compare_log "${LOG_DIR}/e4_pbdpo_s${SEED}_${DATASET}.jsonl"

rm -rf "${MERGED_DIR}/a2_pb_no_nll_merged"
rm -rf "${MERGED_DIR}/e2_sft_merged"

# ---------- 3. B1: 同量级 7B 3-Hop LoRA-SFT 基线 (去掉 Step 2 认知评估) ----------
echo ">>> [3/3] Running B1: Same-Scale Qwen2.5-7B 3-Hop LoRA-SFT (w/o Cognitive Appraisal)..."
cd "${ROOT_DIR}"
python3 - "${DATASET}" "${LF_DIR}" << 'PY'
import json, re, sys
from pathlib import Path

ds, lf_dir = sys.argv[1], Path(sys.argv[2])
sft_in = lf_dir / "data" / f"{ds}_ca_thor_sft.json"
data = json.loads(sft_in.read_text(encoding="utf-8"))

PROMPT_3HOP = """You are an expert in aspect-based sentiment analysis. Given a review sentence and a target entity, perform three-hop reasoning step by step to determine the sentiment polarity toward the target.

Sentence: {sentence}
Target: {target}

Respond strictly in the following format:
Step 1 [Aspect]: <specific aspect of the target mentioned or implied>
Step 2 [Opinion]: <inferred opinion expression toward the aspect>
Step 3 [Polarity]: <positive | negative | neutral>"""

out_rows = []
for row in data:
    sm = re.search(r"Sentence:\s*(.+?)\nTarget:\s*(.+?)\n", row["instruction"], re.S)
    if not sm:
        continue
    sent, tgt = sm.group(1).strip(), sm.group(2).strip()
    lines = [l.strip() for l in row["output"].splitlines() if l.strip()]
    # 剥离 Step 2 [Appraisal]，将 Step 3->Step 2, Step 4->Step 3
    kept = []
    for l in lines:
        if re.match(r"Step\s*2\s*\[Appraisal\]", l, re.I):
            continue
        l = re.sub(r"^Step\s*3\s*\[Opinion\]", "Step 2 [Opinion]", l, flags=re.I)
        l = re.sub(r"^Step\s*4\s*\[Polarity\]", "Step 3 [Polarity]", l, flags=re.I)
        kept.append(l)
    if len(kept) >= 3:
        out_rows.append({
            "instruction": PROMPT_3HOP.format(sentence=sent, target=tgt),
            "input": "",
            "output": "\n".join(kept),
        })

out_name = f"{ds}_3hop_sft"
out_file = lf_dir / "data" / f"{out_name}.json"
out_file.write_text(json.dumps(out_rows, ensure_ascii=False, indent=2), encoding="utf-8")

info_path = lf_dir / "data" / "dataset_info.json"
info = json.loads(info_path.read_text(encoding="utf-8"))
info[out_name] = {
    "file_name": f"{out_name}.json",
    "columns": {"prompt": "instruction", "query": "input", "response": "output"},
}
info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Built {out_name}: {len(out_rows)} examples.")
PY

cat > "${CFG_DIR}/b1_3hop_sft.yaml" <<EOF
model_name_or_path: ${BASE_MODEL}
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target: all
dataset: ${DATASET}_3hop_sft
template: qwen
cutoff_len: 1024
overwrite_cache: true
preprocessing_num_workers: 8
output_dir: ${SAVE_DIR}/b1_3hop_sft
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

cat > "${CFG_DIR}/merge_b1.yaml" <<EOF
model_name_or_path: ${BASE_MODEL}
adapter_name_or_path: ${SAVE_DIR}/b1_3hop_sft
template: qwen
export_dir: ${MERGED_DIR}/b1_3hop_sft_merged
export_size: 4
export_device: cpu
export_legacy_format: false
EOF

cd "${LF_DIR}"
llamafactory-cli train "${CFG_DIR}/b1_3hop_sft.yaml"
llamafactory-cli export "${CFG_DIR}/merge_b1.yaml"

# 使用 sample_ca_thor_vllm.py 的 eval_e1 模式评测 3-Hop SFT 模型（完全同模板！）
cd "${ROOT_DIR}"
python scripts/sample_ca_thor_vllm.py \
  --mode eval_e1 \
  --dataset "${DATASET}" \
  --model_path "${MERGED_DIR}/b1_3hop_sft_merged" \
  --log_dir "${LOG_DIR}/b1_3hop_sft_s${SEED}"

rm -rf "${MERGED_DIR}/b1_3hop_sft_merged"

# ---------- 4. 顺手输出 E4* vs E3 配对 t 检验与 Explicit 子集错因诊断 ----------
echo ">>> [4/4] Running E4* vs E3 Paired t-test & Explicit Subset Error Diagnosis..."
python3 - "${DATASET}" "${SEED}" "${LOG_DIR}" << 'PY'
import json, sys
from collections import Counter
from pathlib import Path
from scipy.stats import ttest_rel

ds, seed, log_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
e3_path = log_dir / f"e3_dpo_rand_s{seed}_{ds}.jsonl"
e4_path = log_dir / f"e4_pbdpo_s{seed}_{ds}.jsonl"

if e3_path.exists() and e4_path.exists():
    r3 = [json.loads(l) for l in open(e3_path)]
    r4 = [json.loads(l) for l in open(e4_path)]
    ok3 = [int(x["pred_polarity"].lower() == x["gold_polarity"].lower()) for x in r3]
    ok4 = [int(x["pred_polarity"].lower() == x["gold_polarity"].lower()) for x in r4]
    stat, p = ttest_rel(ok4, ok3)
    print(f"[{ds}] Paired t-test (E4* PB-DPO vs E3 Rand-DPO): t={stat:.4f}, p={p:.4e}")

    # Explicit 子集按真实类别拆分准确率与误判去向（回应审稿人 Major Concern #3）
    exp_rows = [x for x in r4 if not x["is_implicit"]]
    gold_dist = Counter(x["gold_polarity"].lower() for x in exp_rows)
    err_pairs = Counter((x["gold_polarity"].lower(), x["pred_polarity"].lower())
                        for x in exp_rows if x["pred_polarity"].lower() != x["gold_polarity"].lower())
    print(f"[{ds}] Explicit Subset (N={len(exp_rows)}) Gold Dist: {dict(gold_dist)}")
    print(f"[{ds}] Explicit Subset Error Transitions (Gold->Pred): {dict(err_pairs)}")
PY

echo "================================================================"
echo " Revision Batch 1 Complete for ${DATASET}!"
echo "================================================================"