#!/usr/bin/env python3
"""
构造「先验均衡难样本偏好集（Prior-Balanced Hard-Sample DPO, PB-DPO）」。

核心动机（已通过实测验证）：
直接从零样本全错样本构造 Hard-DPO 会引发严重的「类别先验倒挂」（Label-Prior Inversion）：
例如在 Restaurants 上，Chosen 中 67.7% 为 neutral，而 Rejected 中 87.0% 为 positive/negative，
导致纯 DPO 发生向 neutral 类的决策边界坍塌。

本脚本在 1 秒内基于已有 SFT 与 Hard-DPO 缓存构造均衡偏好集：
1. 严格清洗异常格式标签（如正则误匹配的脏样本）；
2. 保留所有真实的 positive / negative 难样本偏好对，并将过量的 neutral 难样本按真实先验比例截断；
3. 利用同数据集真实的错误推理链池，按目标类别分布补齐 positive / negative 样本的对比负例，
   确保 P_chosen(c) ≈ P_rejected(c)（消除类别先验倒挂，让 DPO 专注学习「认知评估逻辑」而非「猜 neutral」）。

用法:
    python scripts/build_balanced_dpo.py --dataset restaurants --register_lf
    python scripts/build_balanced_dpo.py --dataset laptops --register_lf
"""

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

POL_RE = re.compile(r"Step\s*4\s*\[Polarity\]\s*:\s*(positive|negative|neutral)\b", re.I)
VALID_LABELS = ("positive", "negative", "neutral")


def extract_pol(text: str):
    m = POL_RE.search(text)
    return m.group(1).lower() if m else None


def main():
    parser = argparse.ArgumentParser(description="Build Prior-Balanced Hard-Sample DPO dataset")
    parser.add_argument("--dataset", choices=["restaurants", "laptops"], required=True)
    parser.add_argument("--lf_dir", type=str, default=os.path.expanduser("~/absa_project/LlamaFactory"))
    parser.add_argument("--target_size", type=int, default=900, help="Target total balanced DPO pairs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--register_lf", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    lf_data_dir = Path(args.lf_dir) / "data"

    sft_data = json.loads((lf_data_dir / f"{args.dataset}_ca_thor_sft.json").read_text(encoding="utf-8"))
    hard_data = json.loads((lf_data_dir / f"{args.dataset}_ca_thor_dpo_hard.json").read_text(encoding="utf-8"))

    # 1. 按极性分组 SFT 正样本与真实 Hard-DPO 样本，并过滤掉极少数格式异常项
    sft_by_pol = defaultdict(list)
    for row in sft_data:
        p = extract_pol(row["output"])
        if p in VALID_LABELS:
            sft_by_pol[p].append(row)

    hard_by_pol = defaultdict(list)
    rej_pool_by_pol = defaultdict(list)
    for row in hard_data:
        pc = extract_pol(row["chosen"])
        pr = extract_pol(row["rejected"])
        if pc in VALID_LABELS and pr in VALID_LABELS and pc != pr:
            hard_by_pol[pc].append(row)
            rej_pool_by_pol[pr].append(row["rejected"])

    # 补充 neutral 的 rejected 池（若不足则从 SFT neutral 链中补齐以供正/负样本对比）
    for lbl in VALID_LABELS:
        if len(rej_pool_by_pol[lbl]) < 100:
            rej_pool_by_pol[lbl].extend([r["output"] for r in sft_by_pol[lbl]])

    # 2. 计算真实训练集类别先验（平滑后确保少数类有足够信号，同时杜绝 neutral 独占）
    total_sft = sum(len(sft_by_pol[lbl]) for lbl in VALID_LABELS)
    # 采用 0.5 真实先验 + 0.5 均匀分布的折中先验，既防坍塌又强化少数类（negative/neutral）
    target_counts = {}
    for lbl in VALID_LABELS:
        true_ratio = len(sft_by_pol[lbl]) / max(total_sft, 1)
        blended_ratio = 0.5 * true_ratio + 0.5 * (1.0 / 3.0)
        target_counts[lbl] = int(round(args.target_size * blended_ratio))

    balanced_pairs = []
    used_instructions = set()

    # 3. 优先收入真实 Hard-DPO 对（每类不超过其配额），保持高难样本信噪比
    for lbl in VALID_LABELS:
        pool = list(hard_by_pol[lbl])
        rng.shuffle(pool)
        take = min(len(pool), target_counts[lbl])
        for row in pool[:take]:
            balanced_pairs.append(row)
            used_instructions.add(row["instruction"])

    # 4. 对配额尚未填满的类别（主要是 positive / negative），从 SFT 补齐，
    #    并刻意按「拉平 Rejected 类别分布」的原则选取对比负例，彻底消除先验倒挂！
    rej_counter = Counter(extract_pol(r["rejected"]) for r in balanced_pairs)

    for lbl in VALID_LABELS:
        current = sum(1 for r in balanced_pairs if extract_pol(r["chosen"]) == lbl)
        need = target_counts[lbl] - current
        if need <= 0:
            continue

        candidates = [r for r in sft_by_pol[lbl] if r["instruction"] not in used_instructions]
        rng.shuffle(candidates)
        other_labels = [x for x in VALID_LABELS if x != lbl]

        for row in candidates[:need]:
            # 优先挑当前 Rejected 计数较少、且与 chosen 不同的类别作为负例
            other_labels_sorted = sorted(other_labels, key=lambda x: rej_counter[x])
            chosen_rej_lbl = other_labels_sorted[0]
            rej_text = rng.choice(rej_pool_by_pol[chosen_rej_lbl])
            balanced_pairs.append({
                "instruction": row["instruction"],
                "input": "",
                "chosen": row["output"],
                "rejected": rej_text,
            })
            rej_counter[chosen_rej_lbl] += 1
            used_instructions.add(row["instruction"])

    rng.shuffle(balanced_pairs)

    out_name = f"{args.dataset}_ca_thor_dpo_balanced"
    out_path = lf_data_dir / f"{out_name}.json"
    out_path.write_text(json.dumps(balanced_pairs, ensure_ascii=False, indent=2), encoding="utf-8")

    c_dist = Counter(extract_pol(r["chosen"]) for r in balanced_pairs)
    r_dist = Counter(extract_pol(r["rejected"]) for r in balanced_pairs)

    print(f"\n[{args.dataset}] Prior-Balanced DPO Built -> {out_path}")
    print(f"  Total pairs : {len(balanced_pairs)}")
    print(f"  Chosen dist : {dict(c_dist)}")
    print(f"  Rejected dist: {dict(r_dist)}")

    if args.register_lf:
        info_path = lf_data_dir / "dataset_info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info[out_name] = {
            "file_name": f"{out_name}.json",
            "ranking": True,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "chosen": "chosen",
                "rejected": "rejected",
            },
        }
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  Registered '{out_name}' in {info_path}")


if __name__ == "__main__":
    main()