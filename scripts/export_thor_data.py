#!/usr/bin/env python3
"""
导出 THOR-ISA 预处理后的 SemEval-14 (Restaurants / Laptops) 数据集为标准 JSONL。
严格对齐 E0 基线（src/loader.py）的 train / valid / test 划分与 is_implicit 标记，
确保后续 E1–E5 实验与 E0 完全公平对比。

用法:
    python export_thor_data.py \
        --thor_dir ~/absa_project/thor-isa \
        --out_dir ~/absa_project/data_jsonl
"""

import argparse
import glob
import json
import os
import pickle as pkl
from pathlib import Path

LABEL_LIST = ["positive", "negative", "neutral"]


def load_from_preprocessed_pkl(thor_dir: Path, data_name: str):
    """优先读取 thor-isa 实际训练时生成的 preprocessed/*.pkl，保证划分 100% 一致。"""
    pattern = str(thor_dir / "data" / "preprocessed" / f"{data_name}_*.pkl")
    matches = sorted(glob.glob(pattern))
    if matches:
        pkl_path = matches[0]
        print(f"[{data_name}] Loading exact E0 split from: {pkl_path}")
        with open(pkl_path, "rb") as f:
            splits = pkl.load(f)
        # splits = [train_list, valid_list, test_list], 每条为 [text, target, label, implicit]
        return splits[0], splits[1], splits[2]

    # 回退：按 src/loader.py 的 Preprocessor.read_file() 逻辑读取原始 pkl
    cap = data_name.capitalize()
    train_pkl = thor_dir / "data" / data_name / f"{cap}_Train_v2_Implicit_Labeled_preprocess_finetune.pkl"
    test_pkl = thor_dir / "data" / data_name / f"{cap}_Test_Gold_Implicit_Labeled_preprocess_finetune.pkl"
    print(f"[{data_name}] Preprocessed cache not found, falling back to raw files:\n  {train_pkl}\n  {test_pkl}")

    with open(train_pkl, "rb") as f:
        raw_train = pkl.load(f)
    with open(test_pkl, "rb") as f:
        raw_test = pkl.load(f)

    valid_len = 150
    valid_dict = {k: v[-valid_len:] for k, v in raw_train.items()}
    train_dict = {k: v[:-valid_len] for k, v in raw_train.items()}

    def _convert(d):
        rows = []
        for i in range(len(d["raw_texts"])):
            imp = int(d["implicits"][i]) if "implicits" in d else 0
            rows.append([d["raw_texts"][i], d["raw_aspect_terms"][i], int(d["labels"][i]), imp])
        return rows

    return _convert(train_dict), _convert(valid_dict), _convert(raw_test)


def dump_jsonl(rows, dataset: str, split: str, out_path: Path):
    exp_cnt, imp_cnt = 0, 0
    label_counts = {lbl: 0 for lbl in LABEL_LIST}

    with open(out_path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            text, target, label_id, implicit = row[0], row[1], int(row[2]), int(row[3])
            polarity = LABEL_LIST[label_id]
            is_imp = bool(implicit == 1)
            if is_imp:
                imp_cnt += 1
            else:
                exp_cnt += 1
            label_counts[polarity] += 1

            record = {
                "id": idx,
                "dataset": dataset,
                "split": split,
                "sentence": str(text).strip(),
                "target": str(target).strip(),
                "label_id": label_id,
                "gold_polarity": polarity,
                "is_implicit": is_imp,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"  -> {out_path.name:28s} | Total: {len(rows):4d} "
        f"| Explicit: {exp_cnt:4d} | Implicit: {imp_cnt:4d} ({imp_cnt / max(len(rows), 1) * 100:5.1f}%) "
        f"| Pos/Neg/Neu: {label_counts['positive']}/{label_counts['negative']}/{label_counts['neutral']}"
    )


def main():
    parser = argparse.ArgumentParser(description="Export THOR-ISA splits to standard JSONL.")
    parser.add_argument("--thor_dir", type=str, default=os.path.expanduser("~/absa_project/thor-isa"))
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/absa_project/data_jsonl"))
    parser.add_argument("--datasets", nargs="+", default=["restaurants", "laptops"])
    args = parser.parse_args()

    thor_dir = Path(args.thor_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Exporting THOR-ISA Dataset Splits (Aligned with E0) ===")
    for ds in args.datasets:
        train_rows, valid_rows, test_rows = load_from_preprocessed_pkl(thor_dir, ds)
        dump_jsonl(train_rows, ds, "train", out_dir / f"{ds}_train.jsonl")
        dump_jsonl(valid_rows, ds, "valid", out_dir / f"{ds}_valid.jsonl")
        dump_jsonl(test_rows, ds, "test", out_dir / f"{ds}_test.jsonl")
    print(f"Done. All JSONL files saved under: {out_dir}")


if __name__ == "__main__":
    main()