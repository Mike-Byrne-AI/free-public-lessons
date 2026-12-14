[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-10 · Checked 2026-12-10

# The KV cache: why AI doesn't redo old work for every new word

Each new word AI writes is compared with every earlier word. The KV cache saves it from starting over each time.

## The short answer

AI writes one token at a time. To pick each next token, the model looks back at every token before it. For that, each token leaves two lists of numbers in every layer of the model, a key and a value.

They never change, so the model keeps them instead of working them out again for every new token. That store is called the KV cache. The cost is memory: in Llama 3.1 8B, every token in the conversation adds 131,072 bytes to it.

## The picture

![Five tokens, The cat sat on the, written one at a time. The last one, the, is the newest, and it looks back at every token before it. Each token leaves a key, K, and a value, V. They are kept, not worked out again: that store is the KV cache.](picture.svg)

## How it works

A model is a stack of layers, and each token's list of numbers passes through every one of them. In each layer, the token takes in what it needs from the tokens before it. For that, it makes three new lists from its own: a query, for what it is looking for; a key, for what it offers; and a value, for what it passes on. The newest token's query is compared with every token's key, and the better the match, the more of that token's value it takes in (Vaswani et al., section 3.2).

A token may only look at itself and the tokens before it (Vaswani et al., section 3.2.3). So nothing written later can change an earlier token's key and value, in any layer. That is what makes them safe to keep. check.py tests this on ten tiny two-layer models: with the cache, the answer matches working everything out again, at every step. It stops matching if tokens may also look at later tokens.

A query is only needed once, at its own step, so it isn't kept. Without the cache, every new token would push the whole conversation through the model again. For a 1,000-token prompt and a 500-token reply, that is 624,750 tokens through the model, counting repeats, instead of 1,499.

The cost is memory, and the cache grows with every token. In Llama 3.1 8B, each token adds 131,072 bytes: a key and a value in each of its 32 layers, 1,024 numbers each, at 2 bytes a number. The longest conversation it takes is 131,072 tokens. In Llama 3.1 8B, one conversation's cache can reach about 17 GB, more than the model itself. The model's 8 billion learned numbers take about 16 GB.

Between your messages, an AI provider can keep the KV cache of the conversation so far, so your next message doesn't work it out again. Anthropic calls this prompt caching, and its docs say the cache holds KV cache representations. On Anthropic's API, the kept cache lasts 5 minutes by default, and each use starts the 5 minutes again. Left unused longer, it can go cold: the next message works out the whole conversation again and stores it again, at a higher price. On Claude Sonnet 5.5, a cold cache costs 25 times as much as a warm one. For a 100,000-token conversation, that is $0.25 instead of $0.01. Reading a warm cache costs $0.10 a million tokens; working the conversation out again and storing it costs $2.50, more than the $2 of sending it with no cache at all.

## Try it

Paste this into Python 3. It needs nothing else installed, but it needs the internet: it reads Llama 3.1 8B's config.json from a public copy on Hugging Face.

```python
# How much memory Llama 3.1 8B's KV cache takes, worked out from the model's own config.json.
import json, urllib.request
URL = "https://huggingface.co/unsloth/Meta-Llama-3.1-8B/resolve/e9a141a/config.json"
c = json.load(urllib.request.urlopen(URL))
head = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
per_token = 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * head * 2   # a key and a value, 2 bytes a number
print(f"{per_token:,} bytes per token")
for tokens in [1_000, 10_000, c["max_position_embeddings"]]:
    print(f"{tokens:,} tokens: {tokens * per_token / 1e9:.2f} GB")
```

What you should see:

```
131,072 bytes per token
1,000 tokens: 0.13 GB
10,000 tokens: 1.31 GB
131,072 tokens: 17.18 GB
```

The cache grows by the same amount with every token, and the last line is the longest conversation the model takes. To check another model built like Llama, change the address to its config.json.

## Sources and checks

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Queries, keys and values: section 3.2. Tokens see only earlier tokens: section 3.2.3.
- Pope et al. (2022), [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102). The keys and values of each layer, kept in memory while the model writes, called the KV cache: section 1.
- Anthropic, [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) (Claude docs): the 5-minute lifetime, refreshed by each use; "KV cache representations" held in memory for that time. [Pricing](https://platform.claude.com/docs/en/about-claude/pricing): Claude Sonnet 5.5's prices a million tokens, $2 for input, $2.50 for a 5-minute cache write and $0.10 for a cache hit (read on 2026-12-10).
- Meta, Llama 3.1 8B: its config.json (num_hidden_layers, num_key_value_heads, head_dim, torch_dtype, max_position_embeddings), read from a [public copy](https://huggingface.co/unsloth/Meta-Llama-3.1-8B), since Meta's own copy needs a login.

Computed by check.py: the 131,072 bytes per token and its parts (32 layers, 1,024 numbers, 2 bytes), the four lines of Try it, the 17 GB of the longest cache, the model's 8 billion numbers and their 16 GB, the toy test on ten tiny models, the 624,750 and 1,499 tokens, the picture's five tokens (GPT-2's tokenizer splits "The cat sat on the" that way), and the warm and cold cache prices: $0.01, $0.25 and 25 times as much, from Claude Sonnet 5.5's prices.

**How this was checked** (2026-12-10): check.py ran numpy 2.4.6 and tiktoken 0.14.0 on Python 3.11.9, reading Llama 3.1 8B's config.json on Hugging Face that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
