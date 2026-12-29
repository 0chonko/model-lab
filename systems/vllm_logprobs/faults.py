"""The planted bugs: rotary position offset, stale KV cache write, wrong RMSNorm epsilon, and a no-op sham.

Usage:  imported by transformers_run.py
Inputs: a Transformers Qwen3 causal LM
Output: context managers that install one bug, and a check that it took effect
"""

ROPE_LEVELS = (1, 4, 16)
STALE_LEVELS = {"1L": [14], "7L": list(range(2, 28, 4)), "28L": list(range(28))}
EPS_LEVELS = (1e-5, 1e-4, 1e-3)
STALE_STEP = 8


class Fault:
    """Install with `with fault(model):`. Call reset() before each batch."""
    name = "none"
    needs_output_delta = False

    def __init__(self):
        self.handles, self.fired = [], 0

    def __call__(self, model):
        self.model = model
        return self

    def __enter__(self):
        self.install(self.model)
        return self

    def __exit__(self, *exc):
        self.remove()
        return False

    def install(self, model):
        pass

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def reset(self):
        pass

    def proof(self):
        return dict(fired=self.fired)


class RopeOffset(Fault):
    """Add k to position_ids entering the rotary module; decode steps only unless all_steps."""
    needs_output_delta = True

    def __init__(self, k, all_steps=False):
        super().__init__()
        self.k, self.all_steps, self.observed = k, all_steps, set()

    def install(self, model):
        def pre(module, args, kwargs):
            args, kwargs = list(args), dict(kwargs)
            hidden = args[0] if args else kwargs.get("x", kwargs.get("hidden_states"))
            if not (self.all_steps or hidden.shape[1] == 1):
                return None
            pos = args[1] if len(args) > 1 else kwargs["position_ids"]
            new = pos + self.k
            self.fired += 1
            self.observed.add(int((new - pos).flatten()[0]))
            if len(args) > 1:
                args[1] = new
            else:
                kwargs["position_ids"] = new
            return tuple(args), kwargs
        self.handles.append(model.model.rotary_emb.register_forward_pre_hook(pre, with_kwargs=True))

    def proof(self):
        return dict(fired=self.fired, observed_offsets=sorted(self.observed), k=self.k)


class StaleKV(Fault):
    """At decode step `step`, k_proj/v_proj of `layers` return the previous step's output.

    The KV cache appends that tensor, so the new slot holds stale data from then on. Call 0 is prefill.
    """
    needs_output_delta = True

    def __init__(self, layers, step=STALE_STEP, active=True):
        super().__init__()
        self.layers, self.step, self.active = layers, step, active
        self.calls, self.prev, self.substituted, self.differed = {}, {}, 0, 0

    def reset(self):
        self.calls, self.prev = {}, {}

    def install(self, model):
        for i in self.layers:
            for proj in ("k_proj", "v_proj"):
                mod = getattr(model.model.layers[i].self_attn, proj)
                self.handles.append(mod.register_forward_hook(self._hook((i, proj))))

    def _hook(self, key):
        def hook(module, args, out):
            n = self.calls.get(key, 0)
            self.calls[key] = n + 1
            self.fired += 1
            stale = self.prev.get(key)
            self.prev[key] = out[:, -1:].detach().clone()
            if self.active and n == self.step:
                self.substituted += 1
                self.differed += int(bool((stale != out).any()))
                return stale
            return out
        return hook

    def proof(self):
        return dict(fired=self.fired, substituted=self.substituted, differed=self.differed,
                    targets=2 * len(self.layers))


class NormEps(Fault):
    """Set variance_epsilon on every RMSNorm module; restored on exit."""

    def __init__(self, eps):
        super().__init__()
        self.eps, self.saved = eps, []

    def install(self, model):
        self.saved = [(m, m.variance_epsilon) for m in model.modules() if hasattr(m, "variance_epsilon")]
        for m, _ in self.saved:
            m.variance_epsilon = self.eps
        self.fired = len(self.saved)

    def remove(self):
        for m, old in self.saved:
            m.variance_epsilon = old

    def proof(self):
        return dict(fired=self.fired, eps=self.eps,
                    read_back=sorted({m.variance_epsilon for m, _ in self.saved}))


class Sham(Fault):
    """All three hook paths installed with identity effect."""

    def __init__(self):
        super().__init__()
        self.parts = [RopeOffset(0), StaleKV(STALE_LEVELS["28L"], active=False), NormEps(1e-6)]

    def install(self, model):
        for p in self.parts:
            p.install(model)

    def remove(self):
        for p in self.parts:
            p.remove()

    def reset(self):
        for p in self.parts:
            p.reset()

    def proof(self):
        return dict(fired=min(p.fired for p in self.parts), parts=[p.proof() for p in self.parts])


def build(name):
    """Condition name -> Fault (a plain Fault for benign conditions)."""
    if name == "sham":
        return Sham()
    if name == "rope-all":
        return RopeOffset(4, all_steps=True)
    if name.startswith("rope-"):
        return RopeOffset(int(name[5:]))
    if name.startswith("stale-"):
        return StaleKV(STALE_LEVELS[name[6:]])
    if name.startswith("eps-"):
        return NormEps(float(name[4:]))
    return Fault()


FAULTS = ([f"rope-{k}" for k in ROPE_LEVELS] + [f"stale-{k}" for k in STALE_LEVELS]
          + [f"eps-{e:g}" for e in EPS_LEVELS])
BENIGN = ["bf16-b1", "bf16-b8", "fp32-b8"]
CONDITIONS = ["ref"] + BENIGN + ["bf16-b8-rerun", "sham", "rope-all"] + FAULTS


def check_proof(fault, proof, delta):
    """Raise if the probe cannot show the injection took effect (or a sham changed anything)."""
    def fail(why):
        raise RuntimeError(f"injection check failed: {why}: {proof} delta={delta}")
    if isinstance(fault, Sham):
        if delta != 0:
            fail("sham changed logits")
        if proof["fired"] <= 0:
            fail("sham hooks did not fire")
        return
    if type(fault) is Fault:
        return
    if proof["fired"] <= 0:
        fail("never fired")
    if isinstance(fault, RopeOffset) and proof["observed_offsets"] != [fault.k]:
        fail("offset not observed")
    if isinstance(fault, StaleKV) and not (proof["substituted"] == proof["targets"] == proof["differed"]):
        fail("stale substitution incomplete or identical to fresh")
    if isinstance(fault, NormEps) and proof["read_back"] != [fault.eps]:
        fail("eps not set")
    # rope-all is invariant by construction, so a small or zero delta is expected there
    if fault.needs_output_delta and not getattr(fault, "all_steps", False) and not delta > 0:
        fail("no output change")
