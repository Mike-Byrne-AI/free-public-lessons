# check.py for the lesson "Temperature: how AI picks each next token".
# Part A is the snippet printed in the lesson, line for line (it needs: pip install torch transformers; the first run
# downloads GPT-2 from Hugging Face, about 550 MB).
# Part B checks every other number the lesson states.
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.

# ---- Part A: printed in the lesson ----
# GPT-2's top three next tokens after a prompt, and their chances at three temperatures.
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("openai-community/gpt2", revision="607a30d")
model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", revision="607a30d")
scores = model(**tok("The cat sat on the", return_tensors="pt")).logits[0, -1]
for t in [0.5, 1, 2]:
    chances = torch.softmax(scores / t, dim=0)
    top = chances.topk(3)
    print(t, *[f"{tok.decode(i)} {p:.1%}" for p, i in zip(top.values.tolist(), top.indices.tolist())])

# ---- Part B: everything else the lesson states as a number or a check ----
import sys, transformers
print()
print("---- Part B ----")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| Python", sys.version.split()[0])
s = scores.detach().double()   # the same scores in double precision, to see how far each count is from a rounding edge

# One score for every token on GPT-2's list. Scores can be any number (these are all below zero).
print("scores:", f"{s.numel():,}", "| the top one:", round(float(s.max()), 2), "| all below zero:", bool((s < 0).all()))

# Temperature divides every score before they become chances (Holtzman et al., section 3.3, equation 4).
def chances(t):
    e = torch.exp((s - s.max()) / t)   # subtracting the top score first changes nothing, and keeps exp() in range
    return e / e.sum()
print("softmax(scores / t) is equation 4:", bool(torch.allclose(torch.softmax(s / 0.5, dim=0), chances(0.5))))
for t in [0.1, 0.5, 1, 2]:
    c = chances(t)
    top = c.topk(3)
    print("temperature", t, "| chances add up to", f"{float(c.sum()):.0%}", "|",
          ", ".join(f"{tok.decode(int(i))!r} {float(p):.3%}" for p, i in zip(top.values, top.indices)),
          "| the other", f"{s.numel() - 3:,}", "tokens share", f"{1 - float(top.values.sum()):.1%}")

# The likeliest token gets likelier as the temperature drops, at every step from 2 down to 0.1.
steps = [2, 1.5, 1, 0.7, 0.5, 0.25, 0.1]
tops = [float(chances(t).max()) for t in steps]
print("' floor' from temperature 2 down to 0.1:", [f"{p:.1%}" for p in tops], "| always rising:", all(a < b for a, b in zip(tops, tops[1:])))

# How many of the likeliest tokens it takes to cover half the chances, and 90% of them; and how close each count is to
# the next one (the cover just before and just after it).
for t in [1, 2]:
    cum = chances(t).sort(descending=True).values.cumsum(0)
    for share in [0.5, 0.9]:
        n = int((cum < share).sum()) + 1
        print("temperature", t, "| tokens to cover", f"{share:.0%}:", f"{n:,}", "| cover at", n - 1, "and", n, ":",
              f"{float(cum[n - 2]):.4%}", f"{float(cum[n - 1]):.4%}")

# Picking by chance: 10,000 picks at temperature 1, with a fixed seed so the count is the same every run.
picks = torch.multinomial(chances(1), 10_000, replacement=True, generator=torch.Generator().manual_seed(0))
floor = tok.encode(" floor")[0]
print("10,000 picks at temperature 1: ' floor' came up", int((picks == floor).sum()), "times =",
      f"{float((picks == floor).float().mean()):.1%}", "| different tokens picked:", len(set(picks.tolist())))

# The same 10,000 picks (the same seed) at temperature 0.1, where the chance piles onto the top tokens.
picks = torch.multinomial(chances(0.1), 10_000, replacement=True, generator=torch.Generator().manual_seed(0))
print("10,000 picks at temperature 0.1: ' floor' came up", int((picks == floor).sum()), "times | different tokens picked:",
      len(set(picks.tolist())), "|", ", ".join(f"{tok.decode(i)!r} {int((picks == i).sum())}" for i in sorted(set(picks.tolist()), key=lambda i: -int((picks == i).sum()))))

# Temperature 0: a score can't be divided by 0, so tools take temperature 0 to mean "always take the likeliest token" (greedy
# decoding). On the way down to 0, the likeliest token's chance goes to 100%.
for t in [0.05, 0.01]:
    print("temperature", t, "| the likeliest token:", repr(tok.decode(int(chances(t).argmax()))), f"{float(chances(t).max()):.5%}")
print("the likeliest token, the one temperature 0 takes every time:", repr(tok.decode(int(s.argmax()))))
