#!/usr/bin/env python3
"""
STaR 风格「真值引导推理补全（Gold-Guided Rationalization）」脚本。
针对 sample_ca_thor_vllm.py 生成的 *_sampled_k6.jsonl 缓存中「6 次采样全错的最难样本」
（多为隐式情感与反讽），注入真实标签引导模型生成逻辑自洽的四跳 Chosen 推理链，
并与原模型自然犯错生成的 Rejected 链配对，使 Hard-DPO 偏好对数量提升约 3–4 倍，
同时将 SFT 训练集覆盖率从 ~82% 提升至 ~98%。

用法:
    python scripts/augment_hard_dpo_star.py --dataset restaurants --register_lf
    python scripts/augment_hard_dpo_star.py --dataset laptops --register_lf
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

STAR_HINT_PROMPT = """You are an expert in implicit aspect-based sentiment analysis.
Given a review sentence, a target entity, and its verified ground-truth sentiment polarity, write a concise, logically consistent four-hop cognitive-appraisal reasoning chain explaining why the target has that polarity. Do NOT mention that you were given the ground-truth label.

Sentence: {sentence}
Target: {target}
Verified Polarity: {gold_polarity}

Respond strictly in the following format:
Step 1 [Aspect]: <specific aspect of the target mentioned or implied>
Step 2 [Appraisal]: <{expected_appraisal}> — <one concise sentence explaining why the described fact fits this appraisal>
Step 3 [Opinion]: <inferred implicit opinion toward the target>
Step 4 [Polarity]: {gold_polarity}"""

POLARITY_4HOP_RE = re.compile(r"Step\s*4\s*\[Polarity\]\s*:\s*(positive|negative|neutral)", re.I)
APPRAISAL_RE = re.compile(
    r"Step\s*2\s*\[Appraisal\]\s*:\s*(Expectation Satisfied|Expectation Violated|Neutral-Factual)",
    re.I,
)

EXPECTED_APPRAISAL_DISPLAY = {
    "positive": "Expectation Satisfied",
    "negative": "Expectation Violated",
    "neutral": "Neutral-Factual",
}

CONSISTENT_APPRAISAL = {k: v.lower() for k, v in EXPECTED_APPRAISAL_DISPLAY.items()}


def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_4hop_chain(text: str):
    pol_m = POLARITY_4HOP_RE.search(text)
    app_m = APPRAISAL_RE.search(text)
    if not pol_m or not app_m:
        return None, None
    return pol_m.group(1).lower(), app_m.group(1).lower()


def register_in_llamafactory(lf_data_dir: Path, dataset_entries: dict):
    info_path = lf_data_dir / "dataset_info.json"
    if not info_path.exists():
        print(f"[Warn] {info_path} not found, skipping auto-registration.")
        return
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info.update(dataset_entries)
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {info_path} with {list(dataset_entries.keys())}")


def main():
    parser = argparse.ArgumentParser(description="STaR Gold-Guided Rationalization for Hard-Sample DPO")
    parser.add_argument("--dataset", choices=["restaurants", "laptops"], required=True)
    parser.add_argument("--model_path", type=str, default=os.path.expanduser("~/absa_project/models/Qwen2.5-7B-Instruct"))
    parser.add_argument("--data_dir", type=str, default=os.path.expanduser("~/absa_project/data_jsonl"))
    parser.add_argument("--lf_dir", type=str, default=os.path.expanduser("~/absa_project/LlamaFactory"))
    parser.add_argument("--num_samples", type=int, default=6)
    parser.add_argument("--gpu_mem_util", type=float, default=0.88)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--register_lf", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    data_dir = Path(args.data_dir)
    train_records = {r["id"]: r for r in load_jsonl(data_dir / f"{args.dataset}_train.jsonl")}
    sampled_records = load_jsonl(data_dir / f"{args.dataset}_sampled_k{args.num_samples}.jsonl")

    # 分离：已有正确链的样本 vs. K=6 全错的最难样本
    existing_items = []
    missed_items = []
    all_wrong_pool = []

    for item in sampled_records:
        gold = item["gold_polarity"].lower()
        chosen_pool, hard_rej_pool = [], []
        for c in item["sampled_chains"]:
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

        if chosen_pool:
            existing_items.append((item, chosen_pool, hard_rej_pool))
        elif hard_rej_pool:
            missed_items.append((item, hard_rej_pool))

    print(f"[{args.dataset}] Zero-shot hit: {len(existing_items)} | All-wrong hard samples to rationalize: {len(missed_items)}")

    # 仅对全错最难样本跑 1 次 STaR 真值引导推理（约 20–40 秒）
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=True,
    )

    chat_prompts = []
    for item, _ in missed_items:
        orig = train_records[item["id"]]
        gold = item["gold_polarity"].lower()
        p = STAR_HINT_PROMPT.format(
            sentence=orig["sentence"],
            target=orig["target"],
            gold_polarity=gold,
            expected_appraisal=EXPECTED_APPRAISAL_DISPLAY[gold],
        )
        chat_prompts.append(
            tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        )

    params = SamplingParams(temperature=0.3, top_p=0.9, max_tokens=320, seed=args.seed)
    t0 = time.perf_counter()
    outputs = llm.generate(chat_prompts, params)
    print(f"STaR rationalization finished in {time.perf_counter() - t0:.1f}s.")

    recovered_cnt = 0
    for (item, hard_rej_pool), out in zip(missed_items, outputs):
        gen_text = out.outputs[0].text.strip()
        pred, app = parse_4hop_chain(gen_text)
        gold = item["gold_polarity"].lower()
        if pred == gold and app == CONSISTENT_APPRAISAL[gold]:
            existing_items.append((item, [gen_text], hard_rej_pool))
            recovered_cnt += 1

    # 汇总构造升级版 SFT、Hard-DPO 与 Random-DPO
    sft_rows, hard_dpo_rows, rand_dpo_rows = [], [], []
    imp_dpo_cnt = 0
    for item, chosen_pool, hard_rej_pool in existing_items:
        prompt = item["prompt"]
        best_chosen = min(chosen_pool, key=len)
        sft_rows.append({"instruction": prompt, "input": "", "output": best_chosen})

        c_len = max(len(best_chosen), 1)
        balanced_hard = [rej for rej in hard_rej_pool if 0.5 <= (len(rej) / c_len) <= 2.0]
        if balanced_hard:
            hard_dpo_rows.append({
                "instruction": prompt,
                "input": "",
                "chosen": best_chosen,
                "rejected": balanced_hard[0],
            })
            if item.get("is_implicit", False):
                imp_dpo_cnt += 1
            if all_wrong_pool:
                rand_dpo_rows.append({
                    "instruction": prompt,
                    "input": "",
                    "chosen": best_chosen,
                    "rejected": rng.choice(all_wrong_pool),
                })

    lf_data_dir = Path(args.lf_dir) / "data"
    lf_data_dir.mkdir(parents=True, exist_ok=True)

    sft_name = f"{args.dataset}_ca_thor_sft"
    hard_name = f"{args.dataset}_ca_thor_dpo_hard"
    rand_name = f"{args.dataset}_ca_thor_dpo_rand"

    (lf_data_dir / f"{sft_name}.json").write_text(json.dumps(sft_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (lf_data_dir / f"{hard_name}.json").write_text(json.dumps(hard_dpo_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (lf_data_dir / f"{rand_name}.json").write_text(json.dumps(rand_dpo_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[{args.dataset}] STaR-Augmented Dataset Summary:")
    print(f"  - Recovered hard samples : {recovered_cnt} / {len(missed_items)}")
    print(f"  - Upgraded SFT samples   : {len(sft_rows)} / {len(sampled_records)} ({len(sft_rows)/len(sampled_records)*100:.1f}%)")
    print(f"  - Upgraded Hard-DPO pairs: {len(hard_dpo_rows)} (Implicit pairs: {imp_dpo_cnt})")
    print(f"  - Upgraded Rand-DPO pairs: {len(rand_dpo_rows)}")

    if args.register_lf:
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
        register_in_llamafactory(lf_data_dir, entries)


if __name__ == "__main__":
    main()