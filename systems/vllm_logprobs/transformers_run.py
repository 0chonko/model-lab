"""Write the FP32 reference, or score one planted bug or harmless setting in Transformers.

Usage:  python transformers_run.py ref          (first: writes runs/ref.npz)
        python transformers_run.py rope-1       (any name in faults.CONDITIONS)
Inputs: Qwen/Qwen3-0.6B and 1,024 GSM8K test questions, downloaded on first use; a CUDA GPU
Output: runs/ref.npz, or runs/transformers/<condition>.jsonl with one row per prompt
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import detect
import faults

MODEL, NEW_TOKENS, TOPK, PROBE_STEPS = "Qwen/Qwen3-0.6B", 32, 64, 10
RUNS = Path(__file__).parent / "runs"


def load_prompts():
    """Questions 48 to 1071 (the first 48 were used for piloting), and their hash."""
    from datasets import load_dataset
    texts = load_dataset("openai/gsm8k", "main", split="test")["question"][48:1072]
    return texts, hashlib.sha256("\n".join(texts).encode()).hexdigest()


def encode(tok, texts):
    return [tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True,
                                    enable_thinking=False, return_dict=True)["input_ids"] for t in texts]


def save_rows(path, rows):
    """All rows or nothing, so a failed run leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)


def left_pad(seqs, pad):
    width = max(map(len, seqs))
    ids = torch.tensor([[pad] * (width - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs])
    return ids, mask


def decode(model, seqs, pad, forced=None, steps=NEW_TOKENS):
    """Step-by-step cached decode. Returns log-probs [batch, steps, vocab] (cpu, fp32) and fed tokens.

    forced: [batch, steps] reference tokens (teacher forcing); None feeds the engine's own argmax.
    """
    ids, mask = left_pad(seqs, pad)
    ids, mask = ids.to(model.device), mask.to(model.device)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    cache, out, fed = DynamicCache(), [], []
    for t in range(steps):
        res = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        lp = res.logits[:, -1].float().log_softmax(-1)
        out.append(lp.cpu())
        ids = (lp.argmax(-1) if forced is None else forced[:, t].to(model.device))[:, None]
        fed.append(ids[:, 0].cpu())
        mask = torch.cat([mask, mask.new_ones(len(seqs), 1)], 1)
        pos = pos[:, -1:] + 1
    return torch.stack(out, 1), torch.stack(fed, 1)


def probe(model, fault, seqs, pad):
    """Clean vs faulted on one batch with identical forced tokens; returns (proof, max |delta logprob|)."""
    clean, fed = decode(model, seqs, pad, steps=PROBE_STEPS)
    with fault(model):
        fault.reset()
        bad, _ = decode(model, seqs, pad, forced=fed, steps=PROBE_STEPS)
        proof = fault.proof()
    return proof, float((bad - clean).abs().max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("condition", choices=faults.CONDITIONS)
    cond = ap.parse_args().condition
    dtype = torch.float32 if cond == "ref" or cond.startswith("fp32") else torch.bfloat16
    bs = 1 if cond in ("ref", "bf16-b1") else 8
    texts, sha = load_prompts()
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype, attn_implementation="sdpa").to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(MODEL)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = encode(tok, texts)
    ref = None
    if cond != "ref":
        ref = dict(np.load(RUNS / "ref.npz"))
        if str(ref["prompts_sha256"]) != sha:
            raise ValueError("reference was made from different prompts")
    fault = faults.build(cond)
    if type(fault) is not faults.Fault:
        proof, delta = probe(model, fault, seqs[:bs], pad)
        faults.check_proof(fault, proof, delta)

    rows, saved = [], {k: [] for k in ("tokens", "top_ids", "top_lps", "lp")}
    with fault(model):
        for start in range(0, len(seqs), bs):
            fault.reset()
            batch = seqs[start:start + bs]
            forced = None if ref is None else torch.from_numpy(ref["tokens"][start:start + len(batch)])
            lps, fed = decode(model, batch, pad, forced=forced)
            top = lps.topk(TOPK, -1)
            tok_lp = lps.gather(-1, fed[..., None])[..., 0]
            for i in range(len(batch)):
                idx = start + i
                if ref is None:
                    for key, value in zip(saved, (fed[i], top.indices[i], top.values[i], tok_lp[i])):
                        saved[key].append(value.numpy())
                    continue
                am = top.indices[i, :, 0].tolist()
                margins = [detect.margin(ref["top_ids"][idx, t], ref["top_lps"][idx, t], am[t])
                           for t in range(NEW_TOKENS)]
                s = detect.scores(ref["tokens"][idx], am, margins, ref["lp"][idx], tok_lp[i].numpy())
                rows.append(dict(prompt=48 + idx, lp=tok_lp[i].tolist(), **s))
    if ref is None:
        RUNS.mkdir(exist_ok=True)
        np.savez_compressed(RUNS / "ref.npz", prompts_sha256=sha, **{k: np.stack(v) for k, v in saved.items()})
    else:
        save_rows(RUNS / "transformers" / f"{cond}.jsonl", rows)


if __name__ == "__main__":
    main()
