[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-09 · Checked 2026-12-09

# Token cost: why rare words take AI more work

Every token costs AI the same work, even a piece two letters long. So a rare word, cut into pieces, costs more than a common word that is one token.

## The short answer

Every token costs a model the same work, whether it is a whole word or two letters. Each token becomes a list of the same length, and the same layers work on every list. So a word cut into three tokens takes three times the work of a word that is one token. A tokenizer gives common words a token of their own and builds rare words from pieces. In GPT-2, " Hello" is one token, and " Cheerio" is three tokens.

## The picture

![In Morse code, E, the most common letter in English, is one dot, and Z, the rarest, is four marks: dash, dash, dot, dot. In GPT-2, the common word Hello, with a space in front, is one token, and the rare word Cheerio is three: Che, er and io. Every token costs the model the same work, so the rare word takes three times the work.](picture.svg)

## How it works

The embeddings lesson showed that the model swaps each token for a list of numbers, the same length for every token: 768 numbers in GPT-2. GPT-2 then sends each list through its 12 layers. In each layer, the list is multiplied by grids of learned numbers, the layer's parameters, and every token meets the same grids. Every token costs GPT-2 about 85 million multiplications in its layers alone. That is the same for " Hello" as for "er". Bigger models do much more: Llama 3.1 8B does about 7 billion multiplications for every token in its 32 layers. Kaplan et al. count the work the same way: a multiply and an add for each parameter, for every token (section 2.1).

One part of the work does grow with the text: each token also looks back at the tokens before it, so a token late in a long text costs more than one near the start. A later lesson covers that part.

Morse code gives letters the same deal. E and T, the two most common letters in English, get one mark each: a dot and a dash. Z, the rarest, gets four marks: dash, dash, dot, dot. Common letters cost little to send, and rare letters cost more.

A tokenizer works the same way with text. Common words get a token of their own, and rare words are built from smaller pieces (Sennrich et al., section 3.2). The list has a set size, because each token on it needs its own row in the model's table: GPT-2's list has 50,257 tokens. So " Hello" gets a token, and " Cheerio" is built from three: " Che", "er" and "io".

Pieces cost in two more ways. A model can only look at so many tokens at once: GPT-2 can look at 1,024. And AI services that charge for use count tokens, not words: Anthropic's price list, for one, gives its prices per million tokens.

## Try it

Paste this into Python 3, after `pip install tiktoken`. The first run downloads GPT-2's token list, so it needs the internet.

```python
# How many tokens each word is in GPT-2's tokenizer. Every token costs the model the same work.
import tiktoken
enc = tiktoken.get_encoding("gpt2")
for word in [" Hello", " Cheerio", " Helo", "HELLO", " Hello!"]:
    print(repr(word), "->", [enc.decode([t]) for t in enc.encode(word)])
```

What you should see:

```
' Hello' -> [' Hello']
' Cheerio' -> [' Che', 'er', 'io']
' Helo' -> [' Hel', 'o']
'HELLO' -> ['HE', 'LL', 'O']
' Hello!' -> [' Hello', '!']
```

A typo costs more too: " Helo", with one l missing, is two tokens. In capitals, "HELLO" is three. And the ! in " Hello!" is a token of its own. Change the words to try your own.

## Sources and checks

- Kaplan et al. (2020), [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361). The work for each token: a multiply and an add for each parameter, plus a part that grows with the text: section 2.1, equation 2.2.
- Sennrich et al. (2016), [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). Common words get a token of their own, and rare words are built from pieces: section 3.2.
- OpenAI, GPT-2: its [config.json and model.safetensors](https://huggingface.co/openai-community/gpt2): its 50,257 tokens, 12 layers, 768 numbers a list and 1,024 tokens at once, and the shapes of every layer's grids.
- Meta, Llama 3.1 8B: its config.json (hidden_size, intermediate_size, num_hidden_layers, num_key_value_heads), read from a [public copy](https://huggingface.co/unsloth/Meta-Llama-3.1-8B), since Meta's own copy needs a login.
- ITU, [Recommendation ITU-R M.1677-1: International Morse code](https://www.itu.int/rec/R-REC-M.1677-1-200910-I/en) (2009). The signals for E, T and Z: Annex 1, section 1.1.1.
- Peter Norvig, [English Letter Frequency Counts: Mayzner Revisited](http://norvig.com/mayzner.html). E and T the most common letters in English, and Z the rarest, counted in Google Books.
- Anthropic, [Pricing](https://platform.claude.com/docs/en/about-claude/pricing). Prices per million tokens.

Computed by check.py: the five words' tokens and how many each is, the two letters of "er" and "io", GPT-2's 50,257 tokens, 12 layers, 768 numbers a list and 1,024 tokens at once, its 84,934,656 multiplications for every token (about 85 million, counted from the shapes in its model file), three times the work for three tokens, Llama 3.1 8B's 32 layers and about 7 billion multiplications for every token, and how many marks E, T and Z have.

**How this was checked** (2026-12-09): check.py ran tiktoken 0.14.0 on Python 3.11.9, reading GPT-2's and Llama 3.1 8B's files on Hugging Face that day. The Morse signals were read in the ITU's PDF, and Kaplan et al.'s count in section 2.1.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
