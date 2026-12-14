# check.py for the lesson "Embeddings: a token becomes a list of numbers".
# Part A is the snippet printed in the lesson, line for line (it needs: pip install tiktoken, and the internet).
# Part B checks every other number the lesson states.
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.

# ---- Part A: printed in the lesson ----
# GPT-2's learned numbers for one token, read from its public file on Hugging Face.
import json, struct, urllib.request
import tiktoken
URL = "https://huggingface.co/openai-community/gpt2/resolve/607a30d/model.safetensors"
def read(start, length):
    ask = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{start + length - 1}"})
    return urllib.request.urlopen(ask).read()

size = struct.unpack("<Q", read(0, 8))[0]
table = json.loads(read(8, size))["wte.weight"]
rows, width = table["shape"]
enc = tiktoken.get_encoding("gpt2")
token = enc.encode(" strawberry")[0]
row = struct.unpack(f"<{width}f", read(8 + size + table["data_offsets"][0] + token * width * 4, width * 4))
print(repr(enc.decode([token])), "is token", token, "of", rows)
print("its row has", len(row), "numbers")
print("first five:", *[round(x, 3) for x in row[:5]])

# ---- Part B: everything else the lesson states as a number or a check ----
import math, re, sys
print()
print("---- Part B ----")
print("tiktoken", tiktoken.__version__, "on Python", sys.version.split()[0])
def get(url):
    with urllib.request.urlopen(url) as r:
        return json.load(r)

# GPT-2: the file Try it reads, how much of it Try it reads, and its table's shape.
header = json.loads(read(8, size))
print("GPT-2 table dtype:", table["dtype"], "| 4 bytes a number:", table["dtype"] == "F32")
print("GPT-2 the strawberry tokens:", tiktoken.get_encoding("gpt2").encode(" strawberry"), "(one token)")
file_bytes = 8 + size + max(t["data_offsets"][1] for k, t in header.items() if k != "__metadata__")
read_bytes = 8 + size + width * 4
print("GPT-2 file:", f"{file_bytes:,}", "bytes =", round(file_bytes / 1e6), "MB | Try it reads", f"{read_bytes:,}", "bytes =", round(read_bytes / 1e3), "KB")
cfg2 = get("https://huggingface.co/openai-community/gpt2/raw/main/config.json")
print("GPT-2 config.json: vocab_size", cfg2["vocab_size"], "| n_embd", cfg2["n_embd"])
# Hugging Face's total for this file counts the 12 stored attention masks (h.N.attn.bias), which are not learned.
masks = [k for k in header if re.fullmatch(r"h\.\d+\.attn\.bias", k)]
learned = sum(math.prod(t["shape"]) for k, t in header.items() if k != "__metadata__" and k not in masks)
print("GPT-2 parameters, counted from the file's shapes without the", len(masks), "masks:", f"{learned:,}")

# How far apart three of GPT-2's points are, two ways: the straight-line distance, and the angle (cosine).
def point(word):
    ids = tiktoken.get_encoding("gpt2").encode(word)
    assert len(ids) == 1, (word, ids)
    start = 8 + size + table["data_offsets"][0] + ids[0] * width * 4
    return struct.unpack(f"<{width}f", read(start, width * 4))
cat, dog, the = point(" cat"), point(" dog"), point(" the")
dist = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
print("distance cat-dog", round(dist(cat, dog), 2), "| cat-the", round(dist(cat, the), 2), "| cat closer to dog:", dist(cat, dog) < dist(cat, the))
print("cosine cat-dog", round(cos(cat, dog), 2), "| cat-the", round(cos(cat, the), 2), "| cat closer to dog:", cos(cat, dog) > cos(cat, the))

# Llama 3.1 8B and 70B, from their config.json; the parameter totals are Hugging Face's count of the numbers in the
# files. Meta's own copies need a login, so this reads public copies.
for model in ["unsloth/Meta-Llama-3.1-8B", "unsloth/Meta-Llama-3.1-70B"]:
    c = get("https://huggingface.co/" + model + "/raw/main/config.json")
    total = get("https://huggingface.co/api/models/" + model)["safetensors"]["total"]
    h, v = c["hidden_size"], c["vocab_size"]
    tab = v * h
    head = c.get("head_dim") or h // c["num_attention_heads"]
    kv = c["num_key_value_heads"] * head
    layer = (h * h + 2 * h * kv + h * h) + 3 * h * c["intermediate_size"] + 2 * h
    tables = 1 if c["tie_word_embeddings"] else 2
    added = tables * tab + c["num_hidden_layers"] * layer + h
    print(model, "| rows", f"{v:,}", "| numbers a row", f"{h:,}", "| table", f"{tab:,}", "| total", f"{total:,}",
          "| table share", f"{tab / total:.1%}", "| the rest", f"{1 - tab / total:.1%}")
    print(model, "| layers", c["num_hidden_layers"], "| tie_word_embeddings", c["tie_word_embeddings"],
          "(a second table at the end)" if tables == 2 else "", "| added up from config.json", f"{added:,}", "| same as the total:", added == total)
