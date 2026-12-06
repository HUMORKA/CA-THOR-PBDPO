#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${HOME}/absa_project"
LF_DIR="${ROOT_DIR}/LlamaFactory"
BASE_MODEL="${ROOT_DIR}/models/Qwen2.5-7B-Instruct"
LOG_DIR="${ROOT_DIR}/logs"

for DATASET in restaurants laptops; do
  for SEED in 1024 2026; do
    echo "================================================================"
    echo " B1 (7B 3-Hop LoRA-SFT) | Dataset: ${DATASET} | Seed: ${SEED}"
    echo "================================================================"

    CFG_DIR="${ROOT_DIR}/configs/${DATASET}_rev_s${SEED}"
    SAVE_DIR="${ROOT_DIR}/saves/${DATASET}_rev_s${SEED}"
    MERGED_DIR="${ROOT_DIR}/models/merged_${DATASET}_s${SEED}"
    mkdir -p "${CFG_DIR}" "${SAVE_DIR}" "${MERGED_DIR}" "${LOG_DIR}"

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

    cd "${ROOT_DIR}"
    python scripts/sample_ca_thor_vllm.py \
      --mode eval_e1 \
      --dataset "${DATASET}" \
      --model_path "${MERGED_DIR}/b1_3hop_sft_merged" \
      --log_dir "${LOG_DIR}/b1_3hop_sft_s${SEED}"

    rm -rf "${MERGED_DIR}/b1_3hop_sft_merged"
  done
done

echo ">>> Summarizing 3-Seed Mean ± Std for B1 & Pooled Paired t-test (E4* vs B1)..."
python - << 'PY_EOF'
import glob, json, numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import ttest_rel

log_dir = Path.home() / "absa_project" / "logs"
labels = ["positive", "negative", "neutral"]

def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]

def eval_metrics(rows):
    g = [r["gold_polarity"].lower() for r in rows]
    p = [r["pred_polarity"].lower() for r in rows]
    exp_idx = [i for i, r in enumerate(rows) if not r.get("is_implicit", False)]
    imp_idx = [i for i, r in enumerate(rows) if r.get("is_implicit", False)]
    acc = accuracy_score(g, p) * 100
    f1_sa = f1_score(g, p, labels=labels, average="macro", zero_division=0) * 100
    f1_esa = f1_score([g[i] for i in exp_idx], [p[i] for i in exp_idx], labels=labels, average="macro", zero_division=0) * 100
    f1_isa = f1_score([g[i] for i in imp_idx], [p[i] for i in imp_idx], labels=labels, average="macro", zero_division=0) * 100
    correct = [1 if gg == pp else 0 for gg, pp in zip(g, p)]
    return acc, f1_sa, f1_esa, f1_isa, correct

for ds in ["restaurants", "laptops"]:
    print(f"\n================ B1 3-Seed Summary ({ds}) ================")
    b1_stats, b1_all, e4_all = [], [], []
    for seed in [42, 1024, 2026]:
        cands = sorted(glob.glob(str(log_dir / f"b1_3hop_sft_s{seed}" / f"*{ds}*.jsonl")))
        if not cands:
            print(f"  [WARN] Missing B1 jsonl for {ds} s{seed}")
            continue
        acc, f1_sa, f1_esa, f1_isa, corr_b1 = eval_metrics(load_rows(cands[0]))
        b1_stats.append((acc, f1_sa, f1_esa, f1_isa))
        print(f"  s{seed} | Acc: {acc:5.2f} | F1_SA: {f1_sa:5.2f} | F1_ESA: {f1_esa:5.2f} | F1_ISA: {f1_isa:5.2f}")

        e4_path = log_dir / f"e4_pbdpo_s{seed}_{ds}.jsonl"
        if e4_path.exists():
            _, _, _, _, corr_e4 = eval_metrics(load_rows(e4_path))
            b1_all.extend(corr_b1)
            e4_all.extend(corr_e4)

    if b1_stats:
        arr = np.array(b1_stats)
        m, s = arr.mean(axis=0), arr.std(axis=0, ddof=0)
        print(f"  MEAN±STD | Acc: {m[0]:.2f}±{s[0]:.2f} | F1_SA: {m[1]:.2f}±{s[1]:.2f} | F1_ESA: {m[2]:.2f}±{s[2]:.2f} | F1_ISA: {m[3]:.2f}±{s[3]:.2f}")
    if b1_all and len(b1_all) == len(e4_all):
        t_stat, p_val = ttest_rel(e4_all, b1_all)
        print(f"  Pooled Paired t-test (E4* vs B1, N={len(b1_all)}): t={t_stat:.4f}, p={p_val:.4e}")
    print("==========================================================")
PY_EOF
