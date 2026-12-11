#!/usr/bin/env python3
"""CPU-only dev harness for the Phase-5 runner (no weights, no GPU).

Builds a tiny looped model with the same call structure the real Nanbeige
model exposes (per-loop: N physical layers -> final norm -> lm_head, with the
normed output re-entering the next loop) and checks the runner's hook maths:

  * per-forward call counts for 1..4 loops
  * LayerAnchor beta=1 reproduces the stock loop logits
  * LayerAnchor beta=0 reproduces the source loop's logits exactly
  * LogitBlend rho=1 reproduces the source loop's distribution
  * null anchors preserve per-token norms and change the direction
  * greedy_adaptive at tau=+inf equals stock loop 1, at tau=-inf equals
    stock loop 2 (same tokens, same stop rule)

Run: python3 scripts/dev_check_phase5.py   (needs CPU torch only)
"""
import json
import os
import sys
import types

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

# The runner imports transformers at module import; the harness does not need it.
if "transformers" not in sys.modules:
    stub = types.ModuleType("transformers")
    stub.AutoModelForCausalLM = object
    stub.AutoTokenizer = object
    sys.modules["transformers"] = stub

import run_phase5_colab as R  # noqa: E402

HID = 32
VOCAB = 64
N_LAYERS = 3


class FakeConfig:
    num_loops = 2


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(HID, HID)
        self.act = nn.Tanh()

    def forward(self, h):
        return h + self.act(self.lin(h))


class FakeBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([FakeBlock() for _ in range(N_LAYERS)])
        self.norm = nn.LayerNorm(HID)

    def forward(self, h):
        for layer in self.layers:
            h = layer(h)
        return h


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HID)
        self.model = FakeBase()
        self.lm_head = nn.Linear(HID, VOCAB, bias=False)
        self.config = FakeConfig()

    def forward(self, input_ids, use_cache=False):
        h = self.embed(input_ids)
        for _ in range(int(self.config.num_loops)):
            h = self.model(h)
            hn = self.model.norm(h)
            logits = self.lm_head(hn)
            h = hn
        return types.SimpleNamespace(logits=logits)


class FakeTok:
    eos_token_id = 1

    def __call__(self, text, add_special_tokens=False):
        ids = [(ord(c) % (VOCAB - 2)) + 2 for c in text][:16]
        return {"input_ids": ids or [2]}

    def decode(self, ids, skip_special_tokens=False):
        # No newline pieces: every generation runs to max_new in the harness.
        return "".join(chr(97 + (i % 26)) for i in ids)


def logits_for(model, ids, loops, steerer=None):
    if steerer is not None:
        steerer.attach()
    old = model.config.num_loops
    model.config.num_loops = loops
    try:
        with torch.no_grad():
            z = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
    finally:
        model.config.num_loops = old
        if steerer is not None:
            steerer.detach()
    return z


def main():
    torch.manual_seed(0)
    model = FakeModel().eval()
    layers = list(model.model.layers)
    norm = model.model.norm
    head = model.lm_head
    ids = [3, 11, 7, 19]
    fails = []

    def check(name, cond, extra=""):
        print(("PASS " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""))
        if not cond:
            fails.append(name)

    # ---- call counts
    for loops in (1, 2, 3, 4):
        cnt = {"layer": 0, "norm": 0, "head": 0}
        hs = [layers[0].register_forward_hook(
                  lambda m, i, o: cnt.__setitem__("layer", cnt["layer"] + 1)),
              norm.register_forward_hook(
                  lambda m, i, o: cnt.__setitem__("norm", cnt["norm"] + 1)),
              head.register_forward_hook(
                  lambda m, i, o: cnt.__setitem__("head", cnt["head"] + 1))]
        logits_for(model, ids, loops)
        for h in hs:
            h.remove()
        check(f"calls loops={loops}",
              cnt == {"layer": loops, "norm": loops, "head": loops}, str(cnt))

    z1 = logits_for(model, ids, 1)
    z2 = logits_for(model, ids, 2)
    z3 = logits_for(model, ids, 3)
    z4 = logits_for(model, ids, 4)

    # ---- LayerAnchor
    a1 = logits_for(model, ids, 3, R.LayerAnchor(layers, 1.0, 1, (2,)))
    check("layer anchor beta=1 == stock loop 3",
          torch.allclose(a1, z3, atol=1e-6),
          f"maxdiff={(a1 - z3).abs().max().item():.2e}")
    a0 = logits_for(model, ids, 3, R.LayerAnchor(layers, 0.0, 1, (2,)))
    check("layer anchor beta=0 == stock loop 2",
          torch.allclose(a0, z2, atol=1e-6),
          f"maxdiff={(a0 - z2).abs().max().item():.2e}")
    a0_4 = logits_for(model, ids, 4, R.LayerAnchor(layers, 0.0, 1, (2, 3)))
    check("layer anchor beta=0 loop4 == stock loop 2",
          torch.allclose(a0_4, z2, atol=1e-6),
          f"maxdiff={(a0_4 - z2).abs().max().item():.2e}")

    # ---- nulls: norm preserving, direction destroying
    anc = R.LayerAnchor(layers, 0.0, 1, (2,), null="rand_perm")
    a_p = logits_for(model, ids, 3, anc)
    check("rand_perm anchor changes the result", int(a_p.argmax()) != int(a0.argmax()))
    anc_d = R.LayerAnchor(layers, 0.0, 1, (2,), null="rand_dir")
    a_d = logits_for(model, ids, 3, anc_d)
    check("rand_dir anchor changes the result", int(a_d.argmax()) != int(a0.argmax()))

    with torch.no_grad():
        h = model.embed(torch.tensor([ids]))
        h = model.model(h)
        ref = model.model.layers[0](h)
    li = 0
    perm_null = R.LayerAnchor(layers, 0.0, 1, (2,), null="rand_perm")
    perm_null._perm = torch.as_tensor(
        __import__("numpy").random.default_rng(1).permutation(HID))
    permuted = perm_null._null_anchor(ref, li)
    check("rand_perm preserves per-token norm",
          torch.allclose(permuted.norm(dim=-1), ref.norm(dim=-1), atol=1e-5))
    dir_null = R.LayerAnchor(layers, 0.0, 1, (2,), null="rand_dir")
    dvec = dir_null._null_anchor(ref, li)
    check("rand_dir matches per-token norm",
          torch.allclose(dvec.norm(dim=-1), ref.norm(dim=-1), atol=1e-4),
          f"{(dvec.norm(dim=-1) - ref.norm(dim=-1)).abs().max().item():.2e}")
    cos = torch.nn.functional.cosine_similarity(permuted, ref, dim=-1).abs().max()
    check("rand_perm is not cosine-identical", float(cos) < 0.99, f"max|cos|={float(cos):.3f}")

    # ---- LogitBlend
    b1 = logits_for(model, ids, 3, R.LogitBlend(norm, head, 1.0, True, 1, (2,)))
    p_b = torch.softmax(b1, -1)
    p_2 = torch.softmax(z2, -1)
    check("logit blend rho=1 == stock loop 2 distribution",
          torch.allclose(p_b, p_2, atol=1e-6),
          f"maxdiff={(p_b - p_2).abs().max().item():.2e}")
    b_h = logits_for(model, ids, 3, R.LogitBlend(norm, head, 0.5, True, 1, (2,)))
    check("logit blend rho=0.5 differs from both ends",
          not torch.allclose(torch.softmax(b_h, -1), p_2, atol=1e-4)
          and int(b_h.argmax()) in
          (int(z2.argmax()), int(z3.argmax())))

    # ---- EntryDamp
    dr1 = logits_for(model, ids, 3, R.EntryDamp(layers[0], 1.0, 1, (2,)))
    check("entry damp gamma=1 changes loop 3", not torch.allclose(dr1, z3, atol=1e-6))

    # ---- DiscoRelEntry (Phase-4 baseline port)
    dc = logits_for(model, ids, 3, R.DiscoRelEntry(norm, head.weight, 1.0))
    check("disco entry changes loop 3", not torch.allclose(dc, z3, atol=1e-6))

    # ---- adaptive halting endpoints
    tok = FakeTok()
    st = R.greedy(tok, model, ids, loops=1, max_new=4)[0]
    g_lo = R.greedy_adaptive(tok, model, ids, tau_h=1e9, hard_loops=2,
                             hard_steerers=(), max_new=4)[0]
    check("tau=+inf halting == stock loop 1", g_lo == st, f"{g_lo} vs {st}")
    s2 = R.greedy(tok, model, ids, loops=2, max_new=4)[0]
    g_hi = R.greedy_adaptive(tok, model, ids, tau_h=-1.0, hard_loops=2,
                             hard_steerers=(), max_new=4)[0]
    check("tau=-inf halting == stock loop 2", g_hi == s2, f"{g_hi} vs {s2}")
    hard = R.LayerAnchor(layers, 0.0, 1, (2,))
    hard.attach()
    try:
        g_h3 = R.greedy_adaptive(tok, model, ids, tau_h=-1.0, hard_loops=3,
                                 hard_steerers=(hard,), max_new=4)
    finally:
        hard.detach()
    s3a = R.greedy(tok, model, ids, loops=3, max_new=4,
                   steerers=(R.LayerAnchor(layers, 0.0, 1, (2,)),))[0]
    check("hard path with beta=0 anchor == loop-2 decode", g_h3[0] == s2,
          f"{g_h3[0]} vs {s2}")
    check("adaptive step records carry exit_loop/t1/t2",
          all({"exit_loop", "t1", "t2", "entropy", "top_prob"} <= set(s)
              for s in g_h3[1]))

    # ---- record shape that the assembler expects
    rec = {"index": 0, "contains": True, "exact": False, "wall_s": 0.1,
           "exit_loops": [1, 3], "seconds": 0.2}
    json.dumps(rec)
    check("record json-serialisable", True)

    print("\nFAILURES:", fails if fails else "none")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
