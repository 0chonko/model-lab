"""Train one PEFT method on Qwen3-0.6B-Base and record loss on unseen questions.

Usage:  python knockout.py --entry lora --lr 1e-4 --seed 0 --steps 100 --out runs/lora.json
Inputs: entries.json (adapter settings); the model and commonsense_170k from the Hugging Face Hub.
Output: JSON with the curve (step, loss, accuracy), training losses and trained parameter count.
Needs a GPU for useful speed (8 GB is enough) and the PEFT commit named in README.md.

--eval-set tune is used for selection rounds, final for the last check on other questions.
"""
import argparse, hashlib, json, random
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
MODEL = ("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
DATA = ("zwhe99/commonsense_170k", "0bb8db2aeb804406a1bec77e52f8fec5a4da4c3b")
TARGETS = ["q_proj", "v_proj"]
TEMPLATE = ("Below is an instruction that describes a task. Write a response that appropriately completes the request."
            "\n\n### Instruction:\n{instruction}\n\n### Response:\n")
ANSWER_PREFIX = "the correct answer is"
BATCH, MICRO_BATCH, MAX_LENGTH, WARMUP = 16, 4, 512, 16
HELD_OUT, POOL, QUESTIONS = 2000, 100_000, 1000
# Held-out questions that also occur in a public test set, by SHA-256 of the whitespace-normalised text.
EXCLUDED = {"1b5cae5e1f7e2f1b7120dbb7184cc86d47e2adc8a8ac53e97d9bf2984e8111a0",
            "99a3b31516177325838d48cf54d5fdd96e4688c2b794f24ac3b12611a520451b",
            "f9f65ab6402722e272abcd881d4db25918d9c259e23cca739acd3b21feab6510"}
CHECKPOINTS = {0, 8, 16, 32, 50, 75, 100, 200, 300, 400, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000, 3500, 4000,
               4500, 5000}


def load_splits():
    from datasets import load_dataset

    rows, seen = [], set()
    for r in load_dataset(DATA[0], revision=DATA[1], split="train"):
        h = hashlib.sha256(" ".join(r["instruction"].split()).encode()).hexdigest()
        if h not in seen and h not in EXCLUDED:
            seen.add(h)
            rows.append(r)
    random.Random(0).shuffle(rows)
    return rows[HELD_OUT : HELD_OUT + POOL], rows[:HELD_OUT]


def encode(tok, row):
    prompt = tok(TEMPLATE.format(instruction=row["instruction"]), add_special_tokens=False)["input_ids"]
    answer = tok(row["output"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return prompt, answer


def make_batches(tok, pool, seed, steps):
    """Batch i depends only on the seed, so every method sees the same questions in the same order."""
    pool, items = list(pool), []
    random.Random(seed).shuffle(pool)
    for r in pool:
        x = encode(tok, r)
        if len(x[0]) + len(x[1]) <= MAX_LENGTH:
            items.append(x)
        if len(items) == steps * BATCH:
            break
    return [items[i : i + BATCH] for i in range(0, len(items), BATCH)]


def answer_loss(model, items, pad, device):
    """Summed cross-entropy over the answer tokens. Left padding keeps them at the end of every row."""
    n = max(len(p) + len(a) for p, a in items)
    k = max(len(a) for _, a in items)
    ids = torch.full((len(items), n), pad)
    mask = torch.zeros_like(ids)
    labels = torch.full((len(items), k), -100)
    for i, (p, a) in enumerate(items):
        ids[i, n - len(p + a):] = torch.tensor(p + a)
        mask[i, n - len(p + a):] = 1
        labels[i, k - len(a):] = torch.tensor(a)
    logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), logits_to_keep=k + 1).logits[:, :-1].float()
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten().to(device), reduction="sum")


def encode_questions(tok, rows):
    """(prompt, option token ids, right option). Options differ only in their last token."""
    out = []
    for r in rows:
        names = r["instruction"].rsplit("Answer format:", 1)[1].strip().split("/")
        options = [tok(" " + n, add_special_tokens=False)["input_ids"] for n in names]
        assert len({tuple(o[:-1]) for o in options}) == 1 and len({o[-1] for o in options}) == len(options), names
        prompt = tok(TEMPLATE.format(instruction=r["instruction"]) + ANSWER_PREFIX, add_special_tokens=False)["input_ids"]
        out.append((prompt + options[0][:-1], [o[-1] for o in options], names.index(r["answer"])))
    return out


@torch.no_grad()
def score(causal_lm, questions, pad, device, batch=32):
    """Mean -log p(right option among those offered) and accuracy, with float32 logits (bf16 ties options)."""
    causal_lm.eval()
    weight = causal_lm.get_output_embeddings().weight
    order = sorted(range(len(questions)), key=lambda i: len(questions[i][0]))
    loss, right = 0.0, 0
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        n = max(len(questions[i][0]) for i in idx)
        ids = torch.full((len(idx), n), pad)
        mask = torch.zeros_like(ids)
        for k, i in enumerate(idx):
            p = questions[i][0]
            ids[k, n - len(p):] = torch.tensor(p)
            mask[k, n - len(p):] = 1
        hidden = causal_lm.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False)
        for k, i in enumerate(idx):
            _, options, gold = questions[i]
            logp = F.log_softmax(weight[options].float() @ hidden.last_hidden_state[k, -1].float(), -1)
            loss -= logp[gold].item()
            right += int(logp.argmax().item() == gold)
    causal_lm.train()
    return loss / len(questions), right / len(questions)


class MasterLinear(torch.nn.Module):
    """Trains a float32 copy of a bf16 weight, so updates below one bf16 step still add up."""

    def __init__(self, layer):
        super().__init__()
        assert layer.bias is None
        self.weight = torch.nn.Parameter(layer.weight.detach().float())

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype))


def make_model(entry, seed, base, ga_items, pad, device):
    torch.manual_seed(seed)
    if entry.get("direct"):  # reference: train the query and value weights themselves
        base.requires_grad_(False)
        for layer in base.model.layers:
            for name in TARGETS:
                setattr(layer.self_attn, name, MasterLinear(getattr(layer.self_attn, name)))
        return base
    import peft

    kwargs = {"target_modules": TARGETS, **entry["kwargs"]}
    for key in entry.get("seed_kwargs", []):
        kwargs[key] += seed
    if "lora_ga_config" in kwargs:
        kwargs["lora_ga_config"] = peft.tuners.lora.LoraGAConfig(**kwargs["lora_ga_config"])
    config = getattr(peft, entry["class"])(task_type="CAUSAL_LM", **kwargs)
    if kwargs.get("init_lora_weights") == "lora_ga":
        def gradient_pass():
            for s in range(0, len(ga_items), MICRO_BATCH):
                items = ga_items[s : s + MICRO_BATCH]
                (answer_loss(base, items, pad, device) / sum(len(a) for _, a in items)).backward()
        peft.tuners.lora.preprocess_loraga(base, config, gradient_pass)
    torch.manual_seed(seed)
    model = peft.get_peft_model(base, config)
    for module in base.modules():
        if hasattr(module, "_peft_loraga_grad"):
            del module._peft_loraga_grad
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def param_groups(model, lr, multipliers):
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            m = next((m for key, m in multipliers.items() if key in name), 1)
            groups.setdefault(m, []).append(p)
    return [{"params": ps, "lr": lr * m, "peak_lr": lr * m} for m, ps in groups.items()]


def main():
    entries = json.loads((HERE / "entries.json").read_text())
    entries["delora_lambda0.5"] = {**entries["delora"], "kwargs": {**entries["delora"]["kwargs"], "delora_lambda": 0.5}}
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--entry", choices=entries, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--eval-set", choices=["tune", "final"], default="tune")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL[0], revision=MODEL[1])
    pool, held = load_splits()
    half = HELD_OUT // 2
    questions = encode_questions(tok, (held[:half] if a.eval_set == "tune" else held[half:])[:QUESTIONS])
    batches = make_batches(tok, pool, a.seed, a.steps)
    ga_items = [x for x in (encode(tok, r) for r in pool[:128]) if len(x[0]) + len(x[1]) <= MAX_LENGTH]
    base = AutoModelForCausalLM.from_pretrained(MODEL[0], revision=MODEL[1], dtype=torch.bfloat16,
                                                device_map={"": a.device}, use_kernels=False)
    pad = tok.pad_token_id
    model = make_model(entries[a.entry], a.seed, base, ga_items, pad, a.device)
    causal_lm = model if entries[a.entry].get("direct") else model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(param_groups(model, a.lr, entries[a.entry].get("lr_multipliers", {})), weight_decay=0.01)

    curve, losses = [], []
    for step in range(a.steps + 1):
        if step:
            for g in opt.param_groups:
                g["lr"] = g["peak_lr"] * min(1.0, step / WARMUP)
            items = batches[step - 1]
            tokens, total = sum(len(x) for _, x in items), 0.0
            for s in range(0, len(items), MICRO_BATCH):
                loss = answer_loss(model, items[s : s + MICRO_BATCH], pad, a.device) / tokens
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(total)
        if step in CHECKPOINTS or step == a.steps:
            loss, acc = score(causal_lm, questions, pad, a.device)
            curve.append({"step": step, "loss": loss, "accuracy": acc})
            print(f"step {step} loss {loss:.4f} accuracy {acc:.3f}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({**vars(a), "out": str(a.out), "curve": curve, "train_losses": losses,
                                 "trainable_params": sum(p.numel() for p in params)}, indent=1))


if __name__ == "__main__":
    main()
