# check.py for the lesson "The KV cache: why AI doesn't redo old work for every new word".
# Part A is the snippet printed in the lesson, line for line (the standard library only; it reads Llama 3.1 8B's
# config.json from a public copy on Hugging Face, so it needs the internet).
# Part B checks every other number the lesson states (it needs: pip install numpy tiktoken).
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.

# ---- Part A: printed in the lesson ----
# How much memory Llama 3.1 8B's KV cache takes, worked out from the model's own config.json.
import json, urllib.request
URL = "https://huggingface.co/unsloth/Meta-Llama-3.1-8B/resolve/e9a141a/config.json"
c = json.load(urllib.request.urlopen(URL))
head = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
per_token = 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * head * 2   # a key and a value, 2 bytes a number
print(f"{per_token:,} bytes per token")
for tokens in [1_000, 10_000, c["max_position_embeddings"]]:
    print(f"{tokens:,} tokens: {tokens * per_token / 1e9:.2f} GB")

# ---- Part B: everything else the lesson states as a number or a check ----
import sys
import numpy as np
import tiktoken
print()
print("---- Part B ----")
print("numpy", np.__version__, "| tiktoken", tiktoken.__version__, "| Python", sys.version.split()[0])

# The config's own numbers, as the lesson states them.
print("layers:", c["num_hidden_layers"], "| key-value heads:", c["num_key_value_heads"], "x", head, "numbers =",
      f"{c['num_key_value_heads'] * head:,}", "numbers in each key and each value | stored as:", c["torch_dtype"], "(2 bytes a number)",
      "| longest conversation:", f"{c['max_position_embeddings']:,}", "tokens")
print("bytes per token = 2 (a key and a value) x", c["num_hidden_layers"], "layers x", f"{c['num_key_value_heads'] * head:,}",
      "numbers x 2 bytes =", f"{2 * c['num_hidden_layers'] * c['num_key_value_heads'] * head * 2:,}")

# The model's own numbers (its parameters), counted from config.json, against its longest cache.
d, ff, vocab, layers = c["hidden_size"], c["intermediate_size"], c["vocab_size"], c["num_hidden_layers"]
kv_width = c["num_key_value_heads"] * head
per_layer = d * d * 2 + d * kv_width * 2 + 3 * d * ff + 2 * d      # query and output, key and value, feed-forward, 2 norms
params = layers * per_layer + vocab * d * (1 if c["tie_word_embeddings"] else 2) + d   # + the two tables, the last norm
longest = c["max_position_embeddings"] * per_token
print("parameters:", f"{params:,}", "| in", c["torch_dtype"] + ":", f"{params * 2 / 1e9:.2f} GB",
      "| the cache at", f"{c['max_position_embeddings']:,}", "tokens:", f"{longest / 1e9:.2f} GB",
      "=", f"{longest / (params * 2):.2f}", "times the model")

# The picture's tokens: GPT-2's tokenizer splits "The cat sat on the" into these five, the last four with a space in front.
gpt2 = tiktoken.get_encoding("gpt2")
print("the picture's tokens (GPT-2):", [gpt2.decode([t]) for t in gpt2.encode("The cat sat on the")])

# The toy test: ten tiny two-layer models. With a cache, the newest token's answer must match running every token through
# every layer again, at every step; if tokens could also see later tokens, it must not.
# Two layers at least: in layer 1 the newest token sees every earlier token either way, so letting tokens see later ones
# only makes a difference once layer 2 reads what layer 1 gave the earlier tokens. No feed-forward part, norms or
# positions: they work on one token at a time, so they don't change what the cache relies on.
SEEDS, N_LAYERS, WIDTH, N_TOKENS, TOL = 10, 2, 8, 6, 1e-12

def attend(q, K, V):
    s = K @ q / np.sqrt(WIDTH)
    w = np.exp(s - s.max())
    return (w / w.sum()) @ V

def recompute_all(W, xs, look_ahead=False):
    """No cache: every token through every layer again. Returns the newest token's result."""
    h = xs.copy()
    for Wq, Wk, Wv in W:
        Q, K, V = h @ Wq, h @ Wk, h @ Wv
        end = (lambda i: len(h)) if look_ahead else (lambda i: i + 1)   # normally token i sees tokens 0 to i
        h = h + np.array([attend(Q[i], K[:end(i)], V[:end(i)]) for i in range(len(h))])
    return h[-1]

def one_step(W, x_new, cache):
    """With a cache: only the newest token's query, key and value at each layer; the stored keys and values reused."""
    h = x_new
    for (Wq, Wk, Wv), layer in zip(W, cache):
        layer["K"].append(h @ Wk)
        layer["V"].append(h @ Wv)
        h = h + attend(h @ Wq, np.array(layer["K"]), np.array(layer["V"]))
    return h

worst, lookahead_same = 0.0, []
for seed in range(SEEDS):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(N_LAYERS, 3, WIDTH, WIDTH)) / np.sqrt(WIDTH)
    x = rng.normal(size=(N_TOKENS, WIDTH))
    cache = [{"K": [], "V": []} for _ in W]
    gaps, gaps_ahead = [], []
    for t in range(N_TOKENS):
        cached = one_step(W, x[t], cache)
        gaps.append(np.abs(cached - recompute_all(W, x[: t + 1])).max())
        gaps_ahead.append(np.abs(cached - recompute_all(W, x[: t + 1], look_ahead=True)).max())
    worst = max(worst, max(gaps))
    lookahead_same.append(all(g < TOL for g in gaps_ahead))
print(f"toy test: {SEEDS} models, {N_LAYERS} layers, {N_TOKENS} tokens | largest gap, cache vs working it all out again: {worst:.1e}",
      f"| same answer at every step (within {TOL:g}):", worst < TOL,
      "| if tokens could see later tokens, same answer:", any(lookahead_same), f"({sum(lookahead_same)} of {SEEDS} models)")

# The work: tokens pushed through the model, counting repeats, for a 1,000-token prompt and a 500-token reply.
prompt, reply = 1_000, 500
no_cache = sum(prompt + i for i in range(reply))   # step i runs the prompt and the i tokens written so far
with_cache = prompt + (reply - 1)                  # the prompt once, then each new token once (the last one is never run)
print(f"prompt {prompt:,}, reply {reply}: without the cache {no_cache:,} tokens, with it {with_cache:,}",
      f"| {no_cache / with_cache:.0f} times as many")

# Warm and cold: what a conversation's kept cache costs on Claude Sonnet 5.5, in dollars a million tokens, from Anthropic's
# pricing page as read on 2026-12-10 (platform.claude.com/docs/en/about-claude/pricing): base input 2, a 5-minute cache
# write 2.50, a cache hit (reading it) 0.10. Typed here: the page isn't something a script can read reliably.
BASE, WRITE_5M, HIT = 2.00, 2.50, 0.10
history = 100_000
warm, cold, plain = history / 1e6 * HIT, history / 1e6 * WRITE_5M, history / 1e6 * BASE
print(f"Claude Sonnet 5.5, a {history:,}-token conversation so far: warm cache ${warm:.2f}, cold cache (worked out and stored again)",
      f"${cold:.2f}, no cache ${plain:.2f} | cold is {cold / warm:.0f} times as much as warm")
