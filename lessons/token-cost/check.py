# check.py for the lesson "Token cost: why rare words take AI more work".
# Part A is the snippet printed in the lesson, line for line (it needs: pip install tiktoken, and the internet the first time).
# Part B checks every other number the lesson states (it needs the internet: it reads GPT-2's and Llama 3.1 8B's files on Hugging Face).
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.

# ---- Part A: printed in the lesson ----
# How many tokens each word is in GPT-2's tokenizer. Every token costs the model the same work.
import tiktoken
enc = tiktoken.get_encoding("gpt2")
for word in [" Hello", " Cheerio", " Helo", "HELLO", " Hello!"]:
    print(repr(word), "->", [enc.decode([t]) for t in enc.encode(word)])

# ---- Part B: everything else the lesson states as a number or a check ----
import json, math, re, struct, sys, urllib.request
print()
print("---- Part B ----")
print("tiktoken", tiktoken.__version__, "on Python", sys.version.split()[0])
def get(url):
    with urllib.request.urlopen(url) as r:
        return json.load(r)

# The token counts the lesson states.
for word in [" Hello", " Cheerio", " Helo", "HELLO", " Hello!"]:
    print(repr(word), "is", len(enc.encode(word)), "token(s) in GPT-2's tokenizer")
print("the pieces 'er' and 'io' have 2 letters each:", len("er"), len("io"))

# GPT-2: its list of tokens, its layers, the length of every token's list, and how many tokens it can look at at once.
cfg = get("https://huggingface.co/openai-community/gpt2/raw/main/config.json")
print("GPT-2 config.json: vocab_size", f"{cfg['vocab_size']:,}", "| n_layer", cfg["n_layer"], "| n_embd", cfg["n_embd"],
      "| n_positions", f"{cfg['n_positions']:,}", "| tokenizer's list", f"{enc.n_vocab:,}", "| same:", enc.n_vocab == cfg["vocab_size"])

# The multiplications a token costs in GPT-2's layers, counted from the shapes in its model file (the safetensors
# header, read by HTTP Range as in lesson 2). Each layer multiplies the token's list by four grids of learned numbers
# (the 2-D tensors h.N.*.weight); multiplying a list by a grid of r x c numbers takes r x c multiplications, the same
# for every token. Biases and norms (1-D) are adds and scalings, not counted.
URL = "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"
def read(start, length):
    ask = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + length - 1}"})
    return urllib.request.urlopen(ask).read()
size = struct.unpack("<Q", read(0, 8))[0]
header = json.loads(read(8, size))
grids = {k: t["shape"] for k, t in header.items() if re.fullmatch(r"h\.\d+\..*weight", k) and len(t["shape"]) == 2}
per_layer = {}
for k, shape in grids.items():
    n = int(k.split(".")[1])
    per_layer[n] = per_layer.get(n, 0) + math.prod(shape)
mults = sum(per_layer.values())
print("GPT-2 grids a layer:", sorted({k.split(".", 2)[2]: v for k, v in grids.items() if k.startswith("h.0.")}.items()))
print("GPT-2 layers in the file:", len(per_layer), "| multiplications a layer:", f"{per_layer[0]:,}",
      "| all layers the same:", len(set(per_layer.values())) == 1)
print("GPT-2 multiplications a token in its layers:", f"{mults:,}", "= about", round(mults / 1e6), "million")
print("a word of 3 tokens:", f"{3 * mults:,}", "=", 3 * mults // mults, "times the work of a word of 1 token")

# Llama 3.1 8B, from its config.json (a public copy: Meta's own needs a login). Each of its layers multiplies the
# token's list by 7 grids: the attention's q, k, v and o, and the feed-forward part's gate, up and down.
c = get("https://huggingface.co/unsloth/Meta-Llama-3.1-8B/raw/main/config.json")
h, ff, layers = c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"]
kv = c["num_key_value_heads"] * (c.get("head_dim") or h // c["num_attention_heads"])
layer = h * h + h * kv + h * kv + h * h + 3 * h * ff
print("Llama 3.1 8B | layers", layers, "| numbers a list", f"{h:,}", "| multiplications a layer", f"{layer:,}",
      "| a token in its layers", f"{layers * layer:,}", "= about", round(layers * layer / 1e9), "billion")

# Morse code: the signals ITU-R M.1677-1 gives these letters (Annex 1, section 1.1.1), copied here, and how many marks
# each has. Which letters are commonest is Norvig's count (norvig.com/mayzner.html), not computed here.
morse = {"E": ".", "T": "-", "Z": "--.."}
for letter, signal in morse.items():
    print("Morse", letter, "=", signal, "|", len(signal), "mark(s)")
