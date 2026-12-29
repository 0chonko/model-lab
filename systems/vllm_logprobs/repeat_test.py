"""Run the same greedy vLLM job five ways and keep every output: does only scheduling change the text?

Usage:  python repeat_test.py
Inputs: Qwen/Qwen3-0.6B and 200 GSM8K test questions; vLLM 0.35.0 and a CUDA GPU
Output: runs/repeat.jsonl with one row per run and question
"""
import random
import re
from pathlib import Path

from datasets import load_dataset
from vllm import LLM, SamplingParams

from transformers_run import MODEL, RUNS, save_rows

N = 200


def answer(text):
    found = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return found[-1].replace(",", "").rstrip(".") if found else None


def main():
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=0).select(range(N))
    llm = LLM(MODEL, dtype="bfloat16", seed=0, gpu_memory_utilization=0.75, max_model_len=2048,
              max_num_seqs=64, enable_prefix_caching=False)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": q + "\nEnd with the final number."}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for q in ds["question"]]
    gold = [x.split("####")[1].strip().replace(",", "") for x in ds["answer"]]
    params = SamplingParams(temperature=0, max_tokens=384, logprobs=1)

    def batch(order):
        outs = llm.generate([prompts[i] for i in order], params, use_tqdm=False)
        return {i: o.outputs[0] for i, o in zip(order, outs)}

    order = list(range(N))
    shuffled = order[:]
    random.Random(1).shuffle(shuffled)
    batch(order[:8])  # warm-up
    runs = {"seq-a": lambda: {i: batch([i])[i] for i in order},
            "seq-b": lambda: {i: batch([i])[i] for i in order},
            "batch-a": lambda: batch(order), "batch-b": lambda: batch(order),
            "batch-shuffled": lambda: batch(shuffled)}
    rows = []
    for name, run in runs.items():
        out = run()
        rows += [dict(run=name, i=i, ids=list(out[i].token_ids), ok=answer(out[i].text) == gold[i]) for i in order]
    save_rows(RUNS / "repeat.jsonl", rows)


if __name__ == "__main__":
    main()
