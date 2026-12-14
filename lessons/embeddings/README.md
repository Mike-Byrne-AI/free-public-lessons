[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-09 · Checked 2026-12-09

# Embeddings: a token becomes a list of numbers

A token's number is only a name tag. The first thing the model does with it is swap it for a list of numbers it learned in training.

## The short answer

A tokenizer turns your text into token numbers. But a token's number is only a name tag: it says nothing about what the token means. So the model swaps each token's number for a list of numbers it learned in training, a different list for every token. That list is the token's embedding. In GPT-2, each embedding is 768 numbers long.

## The picture

![In GPT-2, the token strawberry, with a space in front, has a number. That number is only a name tag. The model finds the token's row in a table of 50,257 rows it learned in training, and takes that row: a list of 768 numbers, the token's embedding.](picture.svg)

## How it works

A tokenizer hands out its numbers as it builds its list, so a token's number says nothing about what the token means. A list of numbers can say much more, and training sets every number in it. The model's makers choose how long the list is: GPT-2 uses 768 numbers, Llama 3.1 8B uses 4,096, and Llama 3.1 70B uses 8,192 (each model's config.json).

Two numbers mark a point on a map, and three mark a point in a room. A list of 768 numbers marks a point in a space with 768 directions. Nobody can picture that, but the math works the same way, and you can measure how far apart two points are. In GPT-2's table, " cat" is closer to " dog" than to " the".

A parameter is one of those numbers, not the whole list. When people say Llama 3.1 8B has 8 billion parameters, they mean about 8 billion learned numbers. Its table has 128,256 rows, one for each token on its list, and each row has 4,096 numbers. That is 525,336,576 parameters, about 6.5% of the model. The rest are in the 32 layers the list passes through next, and in a second table at the end.

Inside those layers, the token's 4,096 numbers change at every step. Those changing numbers are worked out fresh for every question, so they aren't parameters. Only the numbers the model keeps after training are.

## Try it

Paste this into Python 3, after `pip install tiktoken`. It needs the internet: it reads one token's row straight from GPT-2's public file on Hugging Face, about 17 KB of the file's 548 MB.

```python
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
```

What you should see:

```
' strawberry' is token 41236 of 50257
its row has 768 numbers
first five: -0.109 0.146 0.055 -0.002 0.057
```

Those 768 numbers are where " strawberry" sits in GPT-2's space. Change " strawberry" to another word to see its row.

## Sources and checks

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The model turns each token into a list of learned numbers, the same length for every token: section 3.4.
- OpenAI, GPT-2: its [config.json and model.safetensors](https://huggingface.co/openai-community/gpt2), the table Try it reads (wte.weight).
- Meta, Llama 3.1 8B and 70B: their config.json (vocab_size, hidden_size, num_hidden_layers, tie_word_embeddings), read from public copies ([8B](https://huggingface.co/unsloth/Meta-Llama-3.1-8B), [70B](https://huggingface.co/unsloth/Meta-Llama-3.1-70B)), since Meta's own copies need a login.
- Hugging Face, [safetensors](https://github.com/huggingface/safetensors): how the file is laid out (8 bytes giving the header's length, the header, then the numbers), which Try it relies on.

Computed by check.py: the token number 41236, the 50,257 rows and 768 numbers of GPT-2's table and the first five, the 17 KB and 548 MB, the three list lengths, Llama 3.1 8B's 128,256 rows, its 525,336,576 table parameters and their 6.5% of the model (also added up from config.json, layer by layer, to the same total), its 32 layers and its second table, and the distances between " cat", " dog" and " the".

**How this was checked** (2026-11-13): check.py ran tiktoken 0.14.0 on Python 3.11.9, reading the files on Hugging Face that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
