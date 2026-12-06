#!/usr/bin/env python3
"""
一键补齐论文 Section 4.4（跨域零样本迁移表）与 Section 5（定性案例对比 + 错误归因矩阵）。

功能：
1. 跨域零样本迁移（Cross-Domain Transfer，约 1 分钟）：
   - 用 Restaurants 训好的 PB-DPO 模型零样本测试 Laptops (Rest -> Lap)
   - 用 Laptops 训好的 PB-DPO 模型零样本测试 Restaurants (Lap -> Rest)
2. 定性案例与错误归因自动提取（1 秒）：
   - 自动抽取「E1 错 + E2 错 -> E4* PB-DPO 对」的典型隐式反转胜例（直接用于论文 Figure 1 与 Case Study 表）
   - 输出 E4* 的 3×3 混淆矩阵与显/隐式错误占比统计（直接用于 Section 5 Error Analysis）

用法:
    python scripts/run_cross_domain_and_cases.py
"""

import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

CA_THOR_4HOP_PROMPT = """You are an expert in implicit aspect-based sentiment analysis. Given a review sentence and a target entity, perform four-hop cognitive-appraisal reasoning step by step to determine the sentiment polarity toward the target.

Sentence: {sentence}
Target: {target}

Respond strictly in the following format:
Step 1 [Aspect]: <specific aspect of the target mentioned or implied>
Step 2 [Appraisal]: <Expectation Satisfied | Expectation Violated | Neutral-Factual> — <one concise sentence explaining whether the described fact meets or violates normal user expectations>
Step 3 [Opinion]: <inferred implicit opinion toward the target>
Step 4 [Polarity]: <positive | negative | neutral>"""

POL_RE = re.compile(r"Step\s*4\s*\[Polarity\]\s*:\s*(positive|negative|neutral)", re.I)
FALLBACK_RE = re.compile(r"\b(positive|negative|neutral)\b", re.I)
LABELS = ["positive", "negative", "neutral"]


def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_pol(text: str) -> str:
    m = POL_RE.search(text)
    if m:
        return m.group(1).lower()
    all_m = FALLBACK_RE.findall(text)
    return all_m[-1].lower() if all_m else "neutral"


def eval_cross_domain(model_path: Path, target_dataset: str, data_dir: Path, log_dir: Path, tag: str):
    if not model_path.exists():
        print(f"[Skip] Model not found: {model_path}")
        return
    records = load_jsonl(data_dir / f"{target_dataset}_test.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    chat_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": CA_THOR_4HOP_PROMPT.format(sentence=r["sentence"], target=r["target"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in records
    ]

    llm = LLM(
        model=str(model_path),
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=0.88,
        trust_remote_code=True,
    )
    t0 = time.perf_counter()
    outs = llm.generate(chat_prompts, SamplingParams(temperature=0.0, max_tokens=320))
    elapsed = time.perf_counter() - t0

    preds = [parse_pol(o.outputs[0].text.strip()) for o in outs]
    y_true = [r["gold_polarity"].lower() for r in records]
    is_imp = [bool(r["is_implicit"]) for r in records]

    def _m(mask):
        yt = [y for y, m in zip(y_true, mask) if m]
        yp = [y for y, m in zip(preds, mask) if m]
        return accuracy_score(yt, yp) * 100.0, f1_score(yt, yp, average="macro") * 100.0

    all_acc, all_f1 = _m([True] * len(y_true))
    exp_acc, exp_f1 = _m([not m for m in is_imp])
    imp_acc, imp_f1 = _m(is_imp)

    print(f"\n================ Cross-Domain: {tag} ================")
    print(f"Overall  | Acc_SA: {all_acc:6.2f}% | F1_SA : {all_f1:6.2f}%")
    print(f"Explicit | Acc   : {exp_acc:6.2f}% | F1_ESA: {exp_f1:6.2f}%")
    print(f"Implicit | Acc   : {imp_acc:6.2f}% | F1_ISA: {imp_f1:6.2f}%")
    print(f"Latency  | Avg   : {elapsed * 1000 / len(records):6.1f} ms/sample")
    print("=========================================================")

    out_file = log_dir / f"cross_{tag}.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for r, pr, o in zip(records, preds, outs):
            row = dict(r)
            row["pred_polarity"] = pr
            row["raw_output"] = o.outputs[0].text.strip()
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 释放显存给下一个模型
    del llm
    import gc, torch
    gc.collect()
    torch.cuda.empty_cache()


def analyze_cases_and_errors(dataset: str, log_dir: Path, out_report: Path):
    e1_path = log_dir / f"e1_zeroshot_{dataset}.jsonl"
    e2_path = log_dir / f"e2_sft_s42_{dataset}.jsonl"
    e4_path = log_dir / f"e4_pbdpo_s42_{dataset}.jsonl"
    if not (e2_path.exists() and e4_path.exists()):
        print(f"[Skip] Missing logs for {dataset}")
        return

    e1_rows = load_jsonl(e1_path) if e1_path.exists() else None
    e2_rows = load_jsonl(e2_path)
    e4_rows = load_jsonl(e4_path)

    y_true = [r["gold_polarity"].lower() for r in e4_rows]
    y_pred = [r["pred_polarity"].lower() for r in e4_rows]
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    err_imp = sum(1 for r in e4_rows if r["pred_polarity"] != r["gold_polarity"] and r["is_implicit"])
    err_exp = sum(1 for r in e4_rows if r["pred_polarity"] != r["gold_polarity"] and not r["is_implicit"])
    total_err = err_imp + err_exp

    print(f"\n================ Error Analysis ({dataset}) ================")
    print(f"Total E4* Errors: {total_err} / {len(e4_rows)} (Explicit: {err_exp}, Implicit: {err_imp})")
    print("Confusion Matrix (rows=Gold [pos, neg, neu], cols=Pred [pos, neg, neu]):")
    for lbl, row in zip(LABELS, cm):
        print(f"  {lbl:8s}: {row.tolist()}")

    # 抽取经典隐式胜例：E2 错 -> E4* 对，优先同时 E1 也错的隐式样本
    wins = []
    for idx, (r2, r4) in enumerate(zip(e2_rows, e4_rows)):
        gold = r4["gold_polarity"].lower()
        if r4["is_implicit"] and r2["pred_polarity"].lower() != gold and r4["pred_polarity"].lower() == gold:
            e1_wrong = (e1_rows[idx]["pred_polarity"].lower() != gold) if e1_rows else True
            wins.append((int(e1_wrong), len(r4["sentence"]), idx, r2, r4))

    wins.sort(key=lambda x: (-x[0], x[1]))
    print(f"\nTop 3 Implicit Win Cases ({dataset}: E2 wrong -> E4* PB-DPO correct):")
    report_lines = [f"# Case Study & Error Analysis ({dataset})\n"]
    for rank, (e1w, _, idx, r2, r4) in enumerate(wins[:5], 1):
        block = (
            f"### Case {rank} (ID={r4['id']} | Gold={r4['gold_polarity']} | "
            f"E2 Pred={r2['pred_polarity']} -> E4* Pred={r4['pred_polarity']})\n"
            f"- **Sentence**: {r4['sentence']}\n"
            f"- **Target**: `{r4['target']}`\n"
            f"- **E2 (SFT) Output**:\n```\n{r2['raw_output']}\n```\n"
            f"- **E4* (PB-DPO) Output**:\n```\n{r4['raw_output']}\n```\n"
        )
        report_lines.append(block)
        if rank <= 3:
            print(f"  [{rank}] Sentence: {r4['sentence']} | Target: {r4['target']} | Gold: {r4['gold_polarity']} (E2: {r2['pred_polarity']} -> E4*: {r4['pred_polarity']})")

    out_report.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved detailed top-5 case study report to: {out_report}")


def main():
    root = Path(os.path.expanduser("~/absa_project"))
    data_dir = root / "data_jsonl"
    log_dir = root / "logs"

    # 1. 跨域零样本迁移评测 (Rest -> Lap & Lap -> Rest)
    eval_cross_domain(
        model_path=root / "models/merged_restaurants_s42/e4_pbdpo_merged",
        target_dataset="laptops",
        data_dir=data_dir,
        log_dir=log_dir,
        tag="rest_to_lap",
    )
    eval_cross_domain(
        model_path=root / "models/merged_laptops_s42/e4_pbdpo_merged",
        target_dataset="restaurants",
        data_dir=data_dir,
        log_dir=log_dir,
        tag="lap_to_rest",
    )

    # 2. 定性案例与混淆矩阵分析
    for ds in ("restaurants", "laptops"):
        analyze_cases_and_errors(ds, log_dir, log_dir / f"case_study_{ds}.md")


if __name__ == "__main__":
    main()