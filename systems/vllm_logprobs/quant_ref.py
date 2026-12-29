"""FP32 reference for a quantized checkpoint, on the same forced tokens as the main reference.

Usage:  python quant_ref.py fp8          (or gptq8; after transformers_run.py ref)
Inputs: runs/ref.npz and the quantized checkpoint from Hugging Face; a CUDA GPU
Output: runs/ref-<quant>.npz

Weights are dequantized to FP32, so weight quantization error is not in the score.
"""
import argparse

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from transformers_run import MODEL, RUNS, decode, encode, load_prompts

TOPK, BATCH = 64, 8
QUANT = {"fp8": "Qwen/Qwen3-0.6B-FP8", "gptq8": "Qwen/Qwen3-0.6B-GPTQ-Int8"}


def unpack8(x):  # int32 -> four uint8, lowest byte first, along dim 0
    b = torch.stack([(x >> s) & 0xFF for s in (0, 8, 16, 24)], 1)
    return b.reshape(-1, x.shape[1]).float()


def dequantize(sd, kind):
    """{module name: FP32 weight}"""
    out = {}
    if kind == "fp8":
        for k in [k for k in sd if k.endswith(".weight_scale_inv")]:
            m = k[: -len(".weight_scale_inv")]
            w, s = sd[f"{m}.weight"].float(), sd[k].float()
            if s.dim() == 2:  # one scale per 128x128 block
                s = s.repeat_interleave(128, 0)[: w.shape[0]].repeat_interleave(128, 1)[:, : w.shape[1]]
            out[m] = w * s
    else:
        for k in [k for k in sd if k.endswith(".qweight")]:
            m = k[: -len(".qweight")]
            q, g = unpack8(sd[k]), sd[f"{m}.g_idx"].long()
            out[m] = ((q - 128.0) * sd[f"{m}.scales"].float()[g]).T  # symmetric 8 bit: zero point 128
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("quant", choices=QUANT)
    a = ap.parse_args()
    texts, sha = load_prompts()
    base = dict(np.load(RUNS / "ref.npz"))
    with torch.inference_mode():
        tok = AutoTokenizer.from_pretrained(MODEL)
        seqs = encode(tok, texts)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="sdpa")
        sd = load_file(snapshot_download(QUANT[a.quant]) + "/model.safetensors")
        dq, mods, errs = dequantize(sd, a.quant), dict(model.named_modules()), {}
        for m, w in dq.items():
            old = mods[m].weight.data
            errs[m] = float((w - old).norm() / old.norm())
            mods[m].weight.data = w.contiguous()
        if len(dq) != 28 * 7:
            raise RuntimeError(f"dequantized {len(dq)} tensors, expected {28 * 7}")
        own, other = dict(model.state_dict()), {}
        for k, v in sd.items():
            if k in own and k.rsplit(".", 1)[0] not in dq:
                other[k] = float((v.float() - own[k]).norm() / own[k].norm())
                own[k].copy_(v.float())
        if max(errs.values()) > 0.05 or max(other.values()) > 1e-6:
            raise RuntimeError(f"reference weights are wrong: {max(errs.values())}, {max(other.values())}")
        model = model.to("cuda").eval()
        pad = model.config.eos_token_id if isinstance(model.config.eos_token_id, int) else model.config.eos_token_id[0]
        ids, lps, lp = [], [], []
        for s in range(0, len(seqs), BATCH):
            forced = torch.from_numpy(base["tokens"][s:s + BATCH])
            out, fed = decode(model, seqs[s:s + BATCH], pad, forced=forced)
            top = out.topk(TOPK, -1)
            ids.append(top.indices.numpy()); lps.append(top.values.numpy())
            lp.append(out.gather(-1, fed[..., None])[..., 0].numpy())
        lp = np.concatenate(lp)
        np.savez_compressed(RUNS / f"ref-{a.quant}.npz", prompts_sha256=sha, tokens=base["tokens"],
                            top_ids=np.concatenate(ids), top_lps=np.concatenate(lps), lp=lp)


if __name__ == "__main__":
    main()
