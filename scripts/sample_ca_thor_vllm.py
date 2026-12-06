#!/usr/bin/env python3
"""
基于 vLLM 的单卡极速推理与 DPO 偏好对构造脚本（路线 A：CA-THOR-DPO）。

支持两种运行模式：
1) --mode eval_e1
   在测试集上运行 Qwen2.5-7B-Instruct 零样本三跳（THOR）基线，直接产出论文表 1 的 E1 分数。
2) --mode sample_dpo
   在训练集上使用「认知评估四跳（CA-THOR）」模板执行 K=6 批量采样，自动筛选逻辑自洽正样本与
   难负样本（含长度比防偏置过滤），一键导出 LLaMA-Factory 可直接训练的：
   - SFT 数据集 (用于 E2 / E4)
   - Hard-Sample DPO 偏好数据集 (用于 E4 完整方法)
   - Random-Negative DPO 偏好数据集 (用于 E3 对照消融)
   并可自动注册到 LLaMA-Factory/data/dataset_info.json。

用法示例:
    # 1. 跑 E1 零样本基线 (restaurants)
    python sample_ca_thor_vllm.py --mode eval_e1 --dataset restaurants \
        --model_path ~/absa_project/models/Qwen2.5-7B-Instruct

    # 2. 对训练集做 K=6 四跳采样并构造 SFT + 难样本 DPO 数据集
    python sample_ca_thor_vllm.py --mode sample_dpo --dataset restaurants \
        --model_path ~/absa_project/models/Qwen2.5-7B-Instruct --register_lf
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# ==================== Prompt 模板 ====================

THOR_3HOP_PROMPT = """You are an expert in aspect-based sentiment analysis. Given a review sentence and a target entity, perform three-hop reasoning step by step to determine the sentiment polarity toward the target.

Sentence: {sentence}
Target: {target}

Respond strictly in the following format:
Step 1 [Aspect]: <specific aspect of the target mentioned or implied>
Step 2 [Opinion]: <inferred opinion expression toward the aspect>
Step 3 [Polarity]: <positive | negative | neutral>"""

CA_THOR_4HOP_PROMPT = """You are an expert in implicit aspect-based sentiment analysis. Given a review sentence and a target entity, perform four-hop cognitive-appraisal reasoning step by step to determine the sentiment polarity toward the target.

Sentence: {sentence}
Target: {target}

Respond strictly in the following format:
Step 1 [Aspect]: <specific aspect of the target mentioned or implied>
Step 2 [Appraisal]: <Expectation Satisfied | Expectation Violated | Neutral-Factual> — <one concise sentence explaining whether the described fact meets or violates normal user expectations>
Step 3 [Opinion]: <inferred implicit opinion toward the target>
Step 4 [Polarity]: <positive | negative | neutral>"""

POLARITY_3HOP_RE = re.compile(r"Step\s*3\s*\[Polarity\]\s*:\s*(positive|negative|neutral)", re.I)
POLARITY_4HOP_RE = re.compile(r"Step\s*4\s*\[Polarity\]\s*:\s*(positive|negative|neutral)", re.I)
FALLBACK_POL_RE = re.compile(r"\b(positive|negative|neutral)\b", re.I)
APPRAISAL_RE = re.compile(
    r"Step\s*2\s*\[Appraisal\]\s*:\s*(Expectation Satisfied|Expectation Violated|Neutral-Factual)",
    re.I,
)

CONSISTENT_APPRAISAL = {
    "positive": "expectation satisfied",
    "negative": "expectation violated",
    "neutral": "neutral-factual",
}


def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_chat_prompts(tokenizer, raw_prompts: list[str]) -> list[str]:
    formatted = []
    for p in raw_prompts:
        messages = [{"role": "user", "content": p}]
        formatted.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
    return formatted


def parse_3hop_polarity(text: str) -> str:
    m = POLARITY_3HOP_RE.search(text)
    if m:
        return m.group(1).lower()
    all_m = FALLBACK_POL_RE.findall(text)
    return all_m[-1].lower() if all_m else "neutral"


def parse_4hop_chain(text: str):
    pol_m = POLARITY_4HOP_RE.search(text)
    app_m = APPRAISAL_RE.search(text)
    if not pol_m or not app_m:
        return None, None
    return pol_m.group(1).lower(), app_m.group(1).lower()


def compute_and_print_metrics(records, preds, total_sec: float, title: str):
    y_true = [r["gold_polarity"].lower() for r in records]
    is_imp = [bool(r["is_implicit"]) for r in records]

    def _eval(mask):
        yt = [y for y, m in zip(y_true, mask) if m]
        yp = [y for y, m in zip(preds, mask) if m]
        return accuracy_score(yt, yp) * 100.0, f1_score(yt, yp, average="macro") * 100.0

    all_acc, all_f1 = _eval([True] * len(y_true))
    exp_acc, exp_f1 = _eval([not m for m in is_imp])
    imp_acc, imp_f1 = _eval(is_imp)
    avg_ms = (total_sec * 1000.0) / max(len(records), 1)

    print(f"\n================ {title} ================")
    print(f"Overall  | Acc_SA: {all_acc:6.2f}% | F1_SA : {all_f1:6.2f}%")
    print(f"Explicit | Acc   : {exp_acc:6.2f}% | F1_ESA: {exp_f1:6.2f}%")
    print(f"Implicit | Acc   : {imp_acc:6.2f}% | F1_ISA: {imp_f1:6.2f}%")
    print(f"Latency  | Avg   : {avg_ms:6.1f} ms/sample (Total {total_sec:.1f}s for {len(records)} samples)")
    print("=====================================================\n")


def run_eval_e1(args, llm, tokenizer):
    test_path = Path(args.data_dir) / f"{args.dataset}_test.jsonl"
    records = load_jsonl(test_path)
    raw_prompts = [THOR_3HOP_PROMPT.format(sentence=r["sentence"], target=r["target"]) for r in records]
    chat_prompts = format_chat_prompts(tokenizer, raw_prompts)

    params = SamplingParams(temperature=0.0, max_tokens=256)
    t0 = time.perf_counter()
    outputs = llm.generate(chat_prompts, params)
    elapsed = time.perf_counter() - t0

    preds = []
    out_log = Path(args.log_dir) / f"e1_zeroshot_{args.dataset}.jsonl"
    out_log.parent.mkdir(parents=True, exist_ok=True)

    with open(out_log, "w", encoding="utf-8") as f:
        for r, out in zip(records, outputs):
            gen_text = out.outputs[0].text.strip()
            pred_pol = parse_3hop_polarity(gen_text)
            preds.append(pred_pol)
            row = dict(r)
            row["pred_polarity"] = pred_pol
            row["raw_output"] = gen_text
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    compute_and_print_metrics(records, preds, elapsed, f"E1 Zero-Shot 3-Hop ({args.dataset})")
    print(f"Predictions saved to: {out_log}")


def register_in_llamafactory(lf_data_dir: Path, dataset_entries: dict):
    info_path = lf_data_dir / "dataset_info.json"
    if not info_path.exists():
        print(f"[Warn] {info_path} not found, skipping auto-registration.")
        return
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info.update(dataset_entries)
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Registered {list(dataset_entries.keys())} in {info_path}")


def run_sample_dpo(args, llm, tokenizer):
    rng = random.Random(args.seed)
    train_path = Path(args.data_dir) / f"{args.dataset}_train.jsonl"
    records = load_jsonl(train_path)
    raw_prompts = [CA_THOR_4HOP_PROMPT.format(sentence=r["sentence"], target=r["target"]) for r in records]
    chat_prompts = format_chat_prompts(tokenizer, raw_prompts)

    params = SamplingParams(
        n=args.num_samples,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=320,
        seed=args.seed,
    )
    print(f"[{args.dataset}] Sampling K={args.num_samples} 4-hop chains for {len(records)} train examples...")
    t0 = time.perf_counter()
    outputs = llm.generate(chat_prompts, params)
    print(f"Sampling finished in {time.perf_counter() - t0:.1f}s.")

    raw_cache = Path(args.data_dir) / f"{args.dataset}_sampled_k{args.num_samples}.jsonl"
    sft_rows, hard_dpo_rows, rand_dpo_rows = [], [], []
    all_wrong_pool = []

    # 第一遍：缓存原始采样并收集正/难负样本
    parsed_items = []
    with open(raw_cache, "w", encoding="utf-8") as f:
        for r, prompt, out in zip(records, raw_prompts, outputs):
            chains = [o.text.strip() for o in out.outputs]
            gold = r["gold_polarity"].lower()

            chosen_pool, hard_rej_pool = [], []
            for c in chains:
                pred, app = parse_4hop_chain(c)
                if pred is None:
                    continue
                is_consistent = (app == CONSISTENT_APPRAISAL[pred])
                if pred == gold and is_consistent:
                    chosen_pool.append(c)
                elif pred != gold or not is_consistent:
                    hard_rej_pool.append(c)

            if hard_rej_pool:
                all_wrong_pool.extend(hard_rej_pool)

            parsed_items.append((r, prompt, chosen_pool, hard_rej_pool))
            f.write(json.dumps({
                "id": r["id"],
                "gold_polarity": gold,
                "is_implicit": r["is_implicit"],
                "prompt": prompt,
                "sampled_chains": chains,
            }, ensure_ascii=False) + "\n")

    # 第二遍：构造 SFT、Hard-Sample DPO（带长度防偏置过滤）、Random-Neg DPO（E3 消融对照）
    for r, prompt, chosen_pool, hard_rej_pool in parsed_items:
        if not chosen_pool:
            continue
        best_chosen = min(chosen_pool, key=len)
        sft_rows.append({
            "instruction": prompt,
            "input": "",
            "output": best_chosen,
        })

        # 过滤长度比例在 [0.5, 2.0] 内的难负样本，避免 DPO 学到长度偏置
        c_len = max(len(best_chosen), 1)
        balanced_hard = [rej for rej in hard_rej_pool if 0.5 <= (len(rej) / c_len) <= 2.0]
        if balanced_hard:
            hard_dpo_rows.append({
                "instruction": prompt,
                "input": "",
                "chosen": best_chosen,
                "rejected": balanced_hard[0],
            })
            # 同步构造 E3 对照组（随机采一条不同样本的错误链作为随机负样本）
            if all_wrong_pool:
                rand_rej = rng.choice(all_wrong_pool)
                rand_dpo_rows.append({
                    "instruction": prompt,
                    "input": "",
                    "chosen": best_chosen,
                    "rejected": rand_rej,
                })

    lf_data_dir = Path(args.lf_dir) / "data"
    lf_data_dir.mkdir(parents=True, exist_ok=True)

    sft_name = f"{args.dataset}_ca_thor_sft"
    hard_name = f"{args.dataset}_ca_thor_dpo_hard"
    rand_name = f"{args.dataset}_ca_thor_dpo_rand"

    (lf_data_dir / f"{sft_name}.json").write_text(json.dumps(sft_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (lf_data_dir / f"{hard_name}.json").write_text(json.dumps(hard_dpo_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (lf_data_dir / f"{rand_name}.json").write_text(json.dumps(rand_dpo_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[{args.dataset}] Dataset Build Summary:")
    print(f"  - Raw K={args.num_samples} cache : {raw_cache}")
    print(f"  - SFT samples      : {len(sft_rows)} -> {lf_data_dir / (sft_name + '.json')}")
    print(f"  - Hard-DPO pairs   : {len(hard_dpo_rows)} -> {lf_data_dir / (hard_name + '.json')}")
    print(f"  - Random-DPO pairs : {len(rand_dpo_rows)} -> {lf_data_dir / (rand_name + '.json')}")

    entries = {
        sft_name: {
            "file_name": f"{sft_name}.json",
            "columns": {"prompt": "instruction", "query": "input", "response": "output"},
        },
        hard_name: {
            "file_name": f"{hard_name}.json",
            "ranking": True,
            "columns": {"prompt": "instruction", "query": "input", "chosen": "chosen", "rejected": "rejected"},
        },
        rand_name: {
            "file_name": f"{rand_name}.json",
            "ranking": True,
            "columns": {"prompt": "instruction", "query": "input", "chosen": "chosen", "rejected": "rejected"},
        },
    }
    if args.register_lf:
        register_in_llamafactory(lf_data_dir, entries)
    else:
        print("\nAdd these entries to LlamaFactory/data/dataset_info.json (or pass --register_lf):")
        print(json.dumps(entries, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="vLLM E1 Evaluation & CA-THOR Hard-Sample DPO Builder")
    parser.add_argument("--mode", choices=["eval_e1", "sample_dpo"], required=True)
    parser.add_argument("--dataset", choices=["restaurants", "laptops"], required=True)
    parser.add_argument("--model_path", type=str, default=os.path.expanduser("~/absa_project/models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--data_dir", type=str, default=os.path.expanduser("~/absa_project/data_jsonl"))
    parser.add_argument("--lf_dir", type=str, default=os.path.expanduser("~/absa_project/LlamaFactory"))
    parser.add_argument("--log_dir", type=str, default=os.path.expanduser("~/absa_project/logs"))
    parser.add_argument("--num_samples", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--gpu_mem_util", type=float, default=0.88)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--register_lf", action="store_true", help="Auto-register datasets in LLaMA-Factory")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=True,
    )

    if args.mode == "eval_e1":
        run_eval_e1(args, llm, tokenizer)
    elif args.mode == "sample_dpo":
        run_sample_dpo(args, llm, tokenizer)


if __name__ == "__main__":
    main()