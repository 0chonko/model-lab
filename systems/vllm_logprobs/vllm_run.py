"""Score one vLLM condition on the reference's tokens: a harmless setting, an execution path or a planted bug.

Usage:  python vllm_run.py eager2       (any name in CONDITIONS)
        ACT_BUILD=<dir> python vllm_run.py kernel-new    (kernels built by kernel/build.sh)
Inputs: runs/ref.npz (transformers_run.py ref); FP8 and GPTQ need quant_ref.py first; vLLM 0.35.0 and a CUDA GPU
Output: runs/settings/<condition>.jsonl or runs/paths/<condition>.jsonl with one row per prompt

Scheduling settings are compared with "base"; eager-mode, rounding, drafting and quantized paths with "base2".
"""
import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")  # apply_model ships a local function to the worker
import numpy as np

import detect
from transformers_run import MODEL, NEW_TOKENS, RUNS, encode, load_prompts, save_rows

GROUP = 48
BASE = dict(max_num_seqs=8, max_num_batched_tokens=8192, enable_prefix_caching=False)


BENIGN = {"base": {}, "base-rerun": {}, "seqs1": dict(max_num_seqs=1), "seqs64": dict(max_num_seqs=64), "shuffle": {}, "groups48": {},
          "cache-warm": dict(enable_prefix_caching=True), "chunk64": dict(max_num_batched_tokens=64),
          "eager": dict(enforce_eager=True), "sync": dict(async_scheduling=False)}


FAULTS = {f"eps-{e:g}": dict(hf_overrides={"rms_norm_eps": e}) for e in (1e-5, 1e-4, 1e-3)}


NOGRAPH = {"cudagraph_mode": "NONE"}
def cc(**kw):
    return dict(compilation_config={**NOGRAPH, **kw})
NGRAM = dict(method="ngram", num_speculative_tokens=4, prompt_lookup_max=3, prompt_lookup_min=1)
SELF = dict(method="draft_model", model=MODEL, num_speculative_tokens=4)
EPS = dict(hf_overrides={"rms_norm_eps": 1e-4})
QUANT = {"fp8": "Qwen/Qwen3-0.6B-FP8", "gptq8": "Qwen/Qwen3-0.6B-GPTQ-Int8"}
SPLIT = {
    "base2": {}, "eager2": dict(enforce_eager=True),
    "nograph": cc(),                                   # compile on, native ops
    "nograph-custom": cc(custom_ops=["all"]),          # compile on, custom ops
    "nocompile": cc(mode=0, custom_ops=["none"]),      # compile off, native ops
    "nocompile-custom": cc(mode=0),                    # compile off, custom ops: eager plus JIT warm-up
}
PATHS = {
    "ngram": dict(speculative_config=NGRAM), "selfdraft": dict(speculative_config=SELF, gpu_memory_utilization=0.8),
    "ngram-eps": dict(speculative_config=NGRAM, **EPS),
    "selfdraft-eps": dict(speculative_config=SELF, gpu_memory_utilization=0.8, **EPS),  # added after the main run
    "fp8": dict(model=QUANT["fp8"]), "gptq8": dict(model=QUANT["gptq8"]),
    "fp8-eps": dict(model=QUANT["fp8"], **EPS), "gptq8-eps": dict(model=QUANT["gptq8"], **EPS),
}
ROUND = {f"nocompile-{k}": cc(mode=0, custom_ops=["none"]) for k in ("silu32", "norm32", "both32")}
KERNEL = {f"kernel-{k}": cc(mode=0) for k in ("old", "new")}
SETTINGS = {**BENIGN, **FAULTS}
CONDITIONS = {**SETTINGS, **SPLIT, **ROUND, **KERNEL, **PATHS}


def single_rounding(which):
    """Function for apply_model: compute SiLU-gating and/or RMSNorm in FP32 and round to BF16 once, at the end."""
    def swap(model):
        import torch
        import torch.nn.functional as F
        n = {"silu": 0, "norm": 0}

        def silu(x):
            a, b = x.float().chunk(2, -1)
            return (F.silu(a) * b).to(x.dtype)

        def norm_for(m):
            def norm(x, residual=None):
                h = x.float() if residual is None else x.float() + residual.float()
                y = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + m.variance_epsilon)
                y = (y * m.weight.float()).to(x.dtype)
                return y if residual is None else (y, h.to(x.dtype))
            return norm
        for m in model.modules():
            if type(m).__name__ == "SiluAndMul" and which in ("silu32", "both32"):
                m._forward_method = silu; n["silu"] += 1
            if type(m).__name__ == "RMSNorm" and which in ("norm32", "both32"):
                m._forward_method = norm_for(m); n["norm"] += 1
        return n
    return swap


def bind_kernel(ns, lib):
    """Function for apply_model: load LIB in the worker and make every SiluAndMul call its silu_and_mul."""
    def bind(model):
        import torch
        torch.ops.load_library(lib)
        op, n = getattr(torch.ops, ns).silu_and_mul, 0
        for m in model.modules():
            if type(m).__name__ == "SiluAndMul":
                if m._forward_method.__name__ != "forward_cuda":
                    raise RuntimeError("SiluAndMul does not use its CUDA kernel")
                m.op = op; n += 1
        return {"bound": n, "op": str(op)}
    return bind


def read_eps(model):
    return sorted({m.variance_epsilon for m in model.modules() if hasattr(m, "variance_epsilon")})


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ap = argparse.ArgumentParser()
    ap.add_argument("condition", choices=CONDITIONS)
    a = ap.parse_args()
    texts, sha = load_prompts()
    quant = a.condition.split("-")[0]
    ref = dict(np.load(RUNS / (f"ref-{quant}.npz" if quant in QUANT else "ref.npz")))
    if str(ref["prompts_sha256"]) != sha:
        raise ValueError("reference was made from different prompts")
    engine = {**dict(model=MODEL, dtype="bfloat16", seed=0, gpu_memory_utilization=0.7, max_model_len=1024,
                     enable_trace_replay=True, disable_log_stats=False), **BASE, **CONDITIONS[a.condition]}
    seqs = encode(AutoTokenizer.from_pretrained(MODEL), texts)
    llm = LLM(**engine)

    eps = llm.apply_model(read_eps)[0]
    want = CONDITIONS[a.condition].get("hf_overrides", {}).get("rms_norm_eps", 1e-6)
    if eps != [want]:
        raise RuntimeError(f"norm eps is {eps}, expected {want}")
    if a.condition in ROUND:
        n = llm.apply_model(single_rounding(a.condition.split("-")[1]))[0]
        if not sum(n.values()):
            raise RuntimeError("no module was swapped")
    if a.condition in KERNEL:
        ns = f"act_{a.condition.split('-')[1]}"
        lib = Path(os.environ["ACT_BUILD"]) / f"lib{ns}.so"
        k = llm.apply_model(bind_kernel(ns, str(lib)))[0]
        if k["bound"] != 28:
            raise RuntimeError(f"bound {k['bound']} layers, expected 28")

    order = list(range(len(seqs)))
    if a.condition == "shuffle":
        random.Random(1).shuffle(order)
    prompts = [{"prompt_token_ids": seqs[i]} for i in order]
    params = [SamplingParams(temperature=0, max_tokens=NEW_TOKENS, logprobs=1, ignore_eos=True,
                             trace_decode_token_ids=ref["tokens"][i].tolist()) for i in order]
    # The KV cache holds far fewer than 1024 prompts, so warm and score in groups; groups48 is the control for that.
    step = GROUP if a.condition in ("groups48", "cache-warm") else len(prompts)
    got = []
    for s in range(0, len(prompts), step):
        if a.condition == "cache-warm":
            llm.generate(prompts[s:s + step], SamplingParams(temperature=0, max_tokens=1), use_tqdm=False)
        got += llm.generate(prompts[s:s + step], params[s:s + step], use_tqdm=False)
    outs = dict(zip(order, got, strict=True))
    if a.condition == "cache-warm":
        cached = sum((o.num_cached_tokens or 0) > 0 for o in got)
        if cached < sum(len(s) > 64 for s in seqs):
            raise RuntimeError(f"only {cached} prompts hit the cache")
    if "speculative_config" in engine:
        spec = {m.name: m.value for m in llm.get_metrics() if m.name.startswith("vllm:spec_decode_")
                and hasattr(m, "value")}
        if not spec.get("vllm:spec_decode_num_accepted_tokens"):
            raise RuntimeError(f"no draft token was accepted: {spec}")

    rows = []
    for i in range(len(seqs)):
        o, ids = outs[i].outputs[0], ref["tokens"][i].tolist()
        if list(o.token_ids) != ids:
            raise RuntimeError(f"trace replay returned other tokens for prompt {48 + i}")
        lp = [d[t].logprob for d, t in zip(o.logprobs, ids, strict=True)]
        am = [next(t for t, v in d.items() if v.rank == 1) for d in o.logprobs]
        margins = [detect.margin(ref["top_ids"][i, t], ref["top_lps"][i, t], am[t]) for t in range(NEW_TOKENS)]
        s = detect.scores(ids, am, margins, ref["lp"][i], lp)
        rows.append(dict(prompt=48 + i, lp=lp, **s))
    save_rows(RUNS / ("settings" if a.condition in SETTINGS else "paths") / f"{a.condition}.jsonl", rows)


if __name__ == "__main__":
    main()
