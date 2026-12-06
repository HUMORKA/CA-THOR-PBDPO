#!/usr/bin/env python3
"""
路线 A 统一评测与模块三「置信度门控自适应推理（Confidence-Gated Adaptive Inference）」脚本。

支持：
1) 评测 E2 (CA-THOR SFT)、E3 (Random-DPO)、E4 (Hard-DPO) 的标准贪婪 4-Hop 指标；
2) 运行 E5（置信度门控自适应推理）：
   - 第一遍以 temperature=0.0 + logprobs=10 跑全量测试集，精确提取 Step 4 极性 token 处的
     三分类概率分布并计算归一化香农熵 H(p) ∈ [0, 1]；
   - 仅对高不确定性样本（H(p) >= tau）触发 M=5 自一致性多数投票；
   - 自动扫描 tau ∈ {0.0 (全量投票), 0.10, 0.20, 0.30, 0.40, 1.0 (纯贪婪)}，
     输出论文所需的 F1–Latency 帕累托权衡曲线与配对 t 检验 p 值。

用法示例:
    python scripts/eval_ca_thor_gated.py \
        --dataset restaurants \
        --model_path ~/absa_project/models/restaurants_dpo_hard_merged_s42 \
        --tag e4_dpo_hard_s42 \
        --run_gated \
        --compare_log ~/absa_project/logs/e2_sft_s42_restaurants.jsonl
"""

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, f1_score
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

POLARITY_4HOP_RE = re.compile(r"Step\s*4\s*\[Polarity\]\s*:\s*(positive|negative|neutral)", re.I)
FALLBACK_POL_RE = re.compile(r"\b(positive|negative|neutral)\b", re.I)
LABELS = ("positive", "negative", "neutral")


def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_polarity(text: str) -> str:
    m = POLARITY_4HOP_RE.search(text)
    if m:
        return m.group(1).lower()
    all_m = FALLBACK_POL_RE.findall(text)
    return all_m[-1].lower() if all_m else "neutral"


def extract_polarity_entropy(completion_output) -> float:
    """
    从 vLLM 的 logprobs 序列中，逆序定位最后一个极性词（positive/negative/neutral）
    对应的解码位置，计算三分类归一化香农熵 H(p) ∈ [0, 1]。
    """
    logprobs_seq = getattr(completion_output, "logprobs", None)
    if not logprobs_seq:
        return 0.5

    target_lp_dict = None
    for step_dict in reversed(logprobs_seq):
        if not step_dict:
            continue
        # 检查该步 top-1 解码词是否匹配极性前缀
        top_tok = max(step_dict.values(), key=lambda x: x.logprob)
        tok_str = (getattr(top_tok, "decoded_token", "") or "").strip().lower()
        if any(lbl.startswith(tok_str) and len(tok_str) >= 3 for lbl in LABELS):
            target_lp_dict = step_dict
            break

    if target_lp_dict is None:
        return 0.5

    probs = {lbl: 1e-9 for lbl in LABELS}
    for lp_obj in target_lp_dict.values():
        tok = (getattr(lp_obj, "decoded_token", "") or "").strip().lower()
        if len(tok) < 3:
            continue
        for lbl in LABELS:
            if lbl.startswith(tok):
                probs[lbl] = max(probs[lbl], math.exp(lp_obj.logprob))

    total = sum(probs.values())
    if total <= 0:
        return 0.5
    p_norm = [probs[lbl] / total for lbl in LABELS]
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in p_norm)
    return float(entropy / math.log(3.0))


def compute_metrics(records, preds):
    y_true = [r["gold_polarity"].lower() for r in records]
    is_imp = [bool(r["is_implicit"]) for r in records]

    def _eval(mask):
        yt = [y for y, m in zip(y_true, mask) if m]
        yp = [y for y, m in zip(preds, mask) if m]
        return accuracy_score(yt, yp) * 100.0, f1_score(yt, yp, average="macro") * 100.0

    all_acc, all_f1 = _eval([True] * len(y_true))
    exp_acc, exp_f1 = _eval([not m for m in is_imp])
    imp_acc, imp_f1 = _eval(is_imp)
    return {
        "all_acc": all_acc, "all_f1": all_f1,
        "exp_acc": exp_acc, "exp_f1": exp_f1,
        "imp_acc": imp_acc, "imp_f1": imp_f1,
    }


def print_block(title: str, m: dict, avg_ms: float, n: int):
    print(f"\n================ {title} ================")
    print(f"Overall  | Acc_SA: {m['all_acc']:6.2f}% | F1_SA : {m['all_f1']:6.2f}%")
    print(f"Explicit | Acc   : {m['exp_acc']:6.2f}% | F1_ESA: {m['exp_f1']:6.2f}%")
    print(f"Implicit | Acc   : {m['imp_acc']:6.2f}% | F1_ISA: {m['imp_f1']:6.2f}%")
    print(f"Latency  | Avg   : {avg_ms:6.1f} ms/sample (N={n})")
    print("=====================================================")


def run_paired_ttest(records, preds, compare_log_path: str):
    p = Path(compare_log_path)
    if not p.exists():
        return
    base_rows = load_jsonl(p)
    if len(base_rows) != len(records):
        return
    ours_ok = [int(pr == r["gold_polarity"].lower()) for pr, r in zip(preds, records)]
    base_ok = [int(br["pred_polarity"].lower() == br["gold_polarity"].lower()) for br in base_rows]
    stat, p_val = ttest_rel(ours_ok, base_ok)
    sig = "Significant (p < 0.05)" if p_val < 0.05 else "Not significant"
    print(f"Paired t-test vs {p.name}: t={stat:.4f}, p={p_val:.4e} -> {sig}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate CA-THOR-DPO & Confidence-Gated Inference")
    parser.add_argument("--dataset", choices=["restaurants", "laptops"], required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True, help="e.g. e2_sft_s42, e3_dpo_rand_s42, e4_dpo_hard_s42")
    parser.add_argument("--data_dir", type=str, default=os.path.expanduser("~/absa_project/data_jsonl"))
    parser.add_argument("--log_dir", type=str, default=os.path.expanduser("~/absa_project/logs"))
    parser.add_argument("--gpu_mem_util", type=float, default=0.88)
    parser.add_argument("--run_gated", action="store_true", help="Also evaluate E5 confidence-gated inference sweep")
    parser.add_argument("--sc_votes", type=int, default=5, help="M votes for triggered uncertain samples")
    parser.add_argument("--compare_log", type=str, default="", help="Optional baseline jsonl for paired t-test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    test_path = Path(args.data_dir) / f"{args.dataset}_test.jsonl"
    records = load_jsonl(test_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    raw_prompts = [CA_THOR_4HOP_PROMPT.format(sentence=r["sentence"], target=r["target"]) for r in records]
    chat_prompts = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in raw_prompts
    ]

    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=True,
    )

    # Pass 1: 贪婪解码 + Top-10 Logprobs（用于精确计算极性熵）
    greedy_params = SamplingParams(temperature=0.0, max_tokens=320, logprobs=10)
    t0 = time.perf_counter()
    greedy_outs = llm.generate(chat_prompts, greedy_params)
    greedy_sec = time.perf_counter() - t0
    greedy_ms = greedy_sec * 1000.0 / max(len(records), 1)

    greedy_preds, entropies, raw_texts = [], [], []
    for out in greedy_outs:
        comp = out.outputs[0]
        txt = comp.text.strip()
        raw_texts.append(txt)
        greedy_preds.append(parse_polarity(txt))
        entropies.append(extract_polarity_entropy(comp))

    m_greedy = compute_metrics(records, greedy_preds)
    print_block(f"{args.tag} Greedy ({args.dataset})", m_greedy, greedy_ms, len(records))
    if args.compare_log:
        run_paired_ttest(records, greedy_preds, args.compare_log)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    out_log = log_dir / f"{args.tag}_{args.dataset}.jsonl"
    with open(out_log, "w", encoding="utf-8") as f:
        for r, pred, ent, txt in zip(records, greedy_preds, entropies, raw_texts):
            row = dict(r)
            row["pred_polarity"] = pred
            row["entropy"] = round(ent, 4)
            row["raw_output"] = txt
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved greedy predictions to: {out_log}")

    # Pass 2 (可选): E5 置信度门控自适应推理扫描
    if args.run_gated:
        print(f"\nRunning Pass 2 (M={args.sc_votes} Self-Consistency pool for gate sweep)...")
        sc_params = SamplingParams(
            n=args.sc_votes, temperature=0.7, top_p=0.95, max_tokens=320, seed=args.seed
        )
        t1 = time.perf_counter()
        sc_outs = llm.generate(chat_prompts, sc_params)
        sc_total_sec = time.perf_counter() - t1
        sc_per_sample_ms = sc_total_sec * 1000.0 / max(len(records), 1)

        sc_voted_preds = []
        for out in sc_outs:
            votes = [parse_polarity(o.text.strip()) for o in out.outputs]
            sc_voted_preds.append(Counter(votes).most_common(1)[0][0])

        print("\n--- E5 Confidence-Gated Pareto Sweep (tau) ---")
        print(f"{'tau':>6s} | {'Trigger%':>8s} | {'F1_SA':>7s} | {'F1_ESA':>7s} | {'F1_ISA':>7s} | {'Est. ms':>8s}")
        print("-" * 60)
        for tau in [0.0, 0.10, 0.20, 0.30, 0.40, 1.0]:
            final_preds = []
            triggered = 0
            for gp, sp, ent in zip(greedy_preds, sc_voted_preds, entropies):
                if ent >= tau and tau < 1.0:
                    final_preds.append(sp)
                    triggered += 1
                else:
                    final_preds.append(gp)
            trig_rate = triggered / max(len(records), 1)
            m_g = compute_metrics(records, final_preds)
            est_ms = greedy_ms + trig_rate * sc_per_sample_ms
            print(
                f"{tau:6.2f} | {trig_rate*100:7.1f}% | {m_g['all_f1']:6.2f}% | "
                f"{m_g['exp_f1']:6.2f}% | {m_g['imp_f1']:6.2f}% | {est_ms:7.1f}"
            )
            if abs(tau - 0.20) < 1e-6:
                gated_log = log_dir / f"e5_gated_tau020_{args.tag}_{args.dataset}.jsonl"
                with open(gated_log, "w", encoding="utf-8") as f:
                    for r, pr, ent in zip(records, final_preds, entropies):
                        row = dict(r)
                        row["pred_polarity"] = pr
                        row["entropy"] = round(ent, 4)
                        row["triggered_sc"] = bool(ent >= tau)
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"  [Saved tau=0.20 E5 log -> {gated_log}]")


if __name__ == "__main__":
    main()