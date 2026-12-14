[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-10 · Checked 2026-12-10

# Temperature: how AI picks each next token

AI picks each next token by chance, from a chart of chances. Temperature reshapes that chart before the pick.

## The short answer

For each next token, the model gives every token on its list a score. The scores become chances that add up to 100%, and the model picks one token by chance, like a weighted dice roll. That is why asking again can give a different answer. Temperature reshapes the chances before the pick: a low temperature makes the likeliest token even likelier, and a high one evens the chances out. In GPT-2, after "The cat sat on the", " floor" has a 7.6% chance at temperature 1, and 24.9% at temperature 0.5.

## The picture

![After "The cat sat on the", GPT-2 gives floor a 7.6% chance, bed 6.5% and couch 5.4% at temperature 1, and one token is picked by chance. At temperature 0.5 the same three get 24.9%, 18.2% and 12.5%: the order stays, and the chance piles onto the top tokens.](picture.svg)

## How it works

The model's last step gives every token on its list a score: 50,257 scores in GPT-2, one for each token. A score can be any number, so the model turns the scores into chances that add up to 100%. Then it picks one token by chance, the way a weighted dice roll picks a side. In 10,000 picks at temperature 1, GPT-2 chose " floor" 723 times, about as often as its 7.6% chance says, and it chose about 1,500 different tokens. When AI picks by chance, asking again can give a different answer.

Temperature changes the scores before they become chances: the model divides each score by the temperature (Holtzman et al., section 3.3). At 1, nothing changes. Below 1, the gaps between the scores grow, so the likeliest token gets likelier: " floor" goes from 7.6% to 24.9% at 0.5, and to 78.6% at 0.1. Above 1, the gaps shrink, so the chances even out: at 2, " floor" has 0.6%. In 10,000 picks at temperature 0.1, GPT-2 chose " floor" 7,878 times, and only 6 different tokens. A score can't be divided by 0, so temperature 0 removes the chance: the model takes the likeliest token every time, here " floor" (greedy decoding). At temperature 0, the model picks the likeliest token every time.

That matters because GPT-2's chances have a long tail. At temperature 1, its top 17 tokens hold half the chances, and the other 50,254 tokens after the top three still share 80.4%. At temperature 2, it takes about 2,000 tokens to cover half the chances. Odd words come up far more often. Holtzman et al. found both ends go wrong: always taking the likeliest words gives dull, repetitive text, and picking from the whole tail gives text that wanders off (the abstract and section 1).

## Try it

Paste this into Python 3, after `pip install torch transformers`. The first run downloads GPT-2 from Hugging Face, about 550 MB.

```python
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
```

What you should see:

```
0.5  floor 24.9%  bed 18.2%  couch 12.5%
1  floor 7.6%  bed 6.5%  couch 5.4%
2  floor 0.6%  bed 0.5%  couch 0.5%
```

Each line is one temperature. The order never changes, only the chances: low temperatures pile the chance onto the top tokens, and high ones spread it thin. Change the prompt to see another chart.

## Sources and checks

- Holtzman et al. (2020), [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751), ICLR 2020. Temperature divides each score before the chances are worked out: section 3.3, equation 4. Always taking the likeliest words gives dull, repetitive text, and picking from the whole tail wanders off: the abstract and section 1.
- OpenAI, [GPT-2](https://huggingface.co/openai-community/gpt2): the model Try it runs, through Hugging Face's transformers library.

Computed by check.py: GPT-2's chances for " floor", " bed" and " couch" at temperatures 0.1, 0.5, 1 and 2, its 50,257 scores and that they add up to 100% as chances, that the likeliest token gets likelier at every step down, the 17 tokens and about 2,000 tokens that cover half the chances, the 80.4% the other 50,254 tokens share, the 10,000 picks (723 of them " floor", about 1,500 different tokens), the same 10,000 picks at temperature 0.1 (7,878 of them " floor", 6 different tokens), and the likeliest token, the one temperature 0 takes.

**How this was checked** (2026-12-03, and again 2026-12-10 for the temperature 0.1 and 0 lines): check.py ran torch 2.15.0 and transformers 5.25.1 on Python 3.11.9, with GPT-2 downloaded from Hugging Face on 2026-12-03 (the 2026-12-10 rerun used that copy). The two counts near a rounding edge are given as "about": 1,996 tokens cover half the chances at temperature 2, and 1,536 different tokens came up in the 10,000 picks.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
