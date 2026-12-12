[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-11 · Checked 2026-12-11

# How do models learn?

An AI model learns by guessing the next token, again and again. After each guess, its numbers get a small nudge toward the token that really came next.

## The short answer

An AI model learns by guessing the next token. At first, every token gets the same chance. Then it checks the text. The token that came next counts as correct. Often no answer is truly right. Correct just means what the text says, and people chose that text.

Training nudges the model's numbers. The correct token's chance goes up, and every other token's goes down.

Many steps later, its chances come close to how often each token came next in the text. Big models learn what tends to come next from trillions of tokens.

## The picture

![A table of a tiny model's chances for four words after 'the': sun, sea, sky and hot. At the start, 10% each. The text says 'the sun', so 'sun' is the correct answer. One nudge: sun goes up to 23%, and sea, sky and hot go down to 9%. After 100 steps: 49%, 24%, 24% and 0%. In the text, 'the' comes before sun 2 times in 4, sea and sky once each: 50%, 25%, 25% and 0%.](picture.svg)

## How it works

A model is a set of numbers that turns the text so far into a score for every token that could come next. The scores become chances that add up to 100%: the higher the score, the higher the chance, as the temperature lesson shows. Training sets those numbers. It takes a long text, and at each place in it asks the model: what comes next? The model gives its chances, and the token that really came next is right there in the text. That counts as the correct answer.

Correct here doesn't mean true. After 'the', many words could come next, and no law of nature picks one of them. The correct token is only the one this text has, so people decide it: people wrote most of the text, and the model's makers chose which texts to train on. Llama 3's makers, for one, "remove domains that contain large amounts of personally identifiable information (PII), and domains with known adult content." If a text gets something wrong, the nudge pushes toward the mistake just the same. Later training works this way too: people choose the example answers, and set what earns a reward.

Then training nudges the numbers. The correct token's score goes up by 1 minus its chance, and every other token's score goes down by its chance. So the less chance the model gave the correct token, the bigger the nudge. In Try it, the tokens are whole words, and the model is a table of 100 scores: for each of the 10 words in its text, a score for each word that could come next. They start at zero, so after 'the', every word gets a 10% chance. The text says 'the sun', so the score of 'sun' goes up by 0.9 and every other word's goes down by 0.1. The chance of 'sun' goes from 10% to 23%, and every other word's from 10% to 9%.

That nudge isn't picked by hand. Once people choose how to measure the model's surprise, the math gives the nudge. The loss is a number for how surprised the model was by the correct token, and the nudge is the way down it: the direction that lowers the loss fastest. A big model's scores come out of billions of numbers, not a table, and training works out with calculus how to nudge every one of them to lower the loss.

A text has many places, and they don't all agree. In Try it's text, 'the' comes before 'sun' 2 times out of 4, and before 'sea' and 'sky' once each. Each place nudges its own correct word up. So the chances settle where the nudges balance: 'sun' near 50%, 'sea' and 'sky' near 25%, and every other word near 0%. After 100 steps, they are 49%, 24%, 24% and 0%. The model never sees a rule about the sun or the sea, only which word came next.

A real model does the same, at a vastly bigger size. It looks at all the tokens before, not just the last one, and has far more numbers. The tiny model in Try it has 100 numbers. Qwen2.5-0.5B, the small model in earlier lessons, has 0.49 billion. Qwen2.5 was trained on 18 trillion tokens of text. Llama 3's paper describes the same goal: pre-training a large language model to perform next-token prediction. Answering questions and following instructions come after, from more training on examples and rewards.

## Try it

Paste this into Python 3. It needs nothing else.

```python
# Watch a tiny model learn which word comes after 'the'.
import math
text = "the sun is hot . the sea is cold . the sun is up . the sky is blue .".split()
words = sorted(set(text))
score = {w: {v: 0.0 for v in words} for w in words}   # the model: a score for every word after every word
def chances(w):                                       # the scores after w, as chances that add up to 100%
    e = {v: math.exp(s) for v, s in score[w].items()}
    return {v: e[v] / sum(e.values()) for v in e}

def nudge(w, nexts):                                  # the real next word's score up by 1 minus its chance,
    c = chances(w)                                    # every other word's down by its chance
    for nxt in nexts:
        for v in words:
            score[w][v] += ((v == nxt) - c[v]) / len(nexts)

def show(when):
    c = chances("the")
    print(f"{when:10}" + "  ".join(f"{v} {c[v]:3.0%}" for v in ["sun", "sea", "sky", "hot"]))

show("start")
nudge("the", ["sun"])                                 # one guess: the text says 'the sun'
show("one nudge")
after = {w: [b for a, b in zip(text, text[1:]) if a == w] for w in words}
for step in range(100):                               # every place in the text, 100 times
    for w in words:
        nudge(w, after[w])

show("100 steps")
```

What you should see:

```
start     sun 10%  sea 10%  sky 10%  hot 10%
one nudge sun 23%  sea  9%  sky  9%  hot  9%
100 steps sun 49%  sea 24%  sky 24%  hot  0%
```

One nudge lifts 'sun' and lowers the rest, 'sea' and 'sky' too: that place in the text said 'sun'. The 100 steps go over every place, so 'sea' and 'sky' get their turns, and the chances come close to the text's: 2, 1 and 1 out of 4. 'hot' never comes after 'the', so it ends near 0%, like the six other words not shown. Change `range(100)` to `range(1000)` to get closer still: 50%, 25% and 25%.

To try it on your own words, give the script to an AI that can run Python (a chat with code running on, or a coding agent), with this:

```text
Run this script. Then put a paragraph of mine in place of its text, pick a word that comes up often in it, and show me the chances of the words that follow that word: at the start, after one nudge, and after 100 steps. Explain each change in plain words. Here is my paragraph:
```

## Sources and checks

- Grattafiori et al. (2024), [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (Meta). "pre-training a large language model (LLM) on the resulting data to perform next-token prediction"; "We remove domains that contain large amounts of personally identifiable information (PII), and domains with known adult content."
- Qwen Team (2024), [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). "we have scaled the high-quality pre-training datasets from the previous 7 trillion tokens to 18 trillion tokens"; after that, "supervised finetuning with over 1 million samples, as well as multistage reinforcement learning."
- Qwen, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0): "Number of Parameters: 0.49B".

Computed by check.py: what Try it prints, the text's 10 words and 100 numbers, what follows 'the' in the text (sun 2, sea 1, sky 1), the one nudge (the score of 'sun' up 0.9, every other word's down 0.1, 'sun' at 23.2% and every other word at 8.5%), that the nudge is the way down the loss (the loss's slope, measured, is -0.9 for 'sun' and +0.1 for every other word), the chances after 100 steps (sun 49.3%, sea and sky 24.3%) and 1,000 (49.9% and 24.9%), and every quote above found in its source.

**How this was checked** (2026-12-11): check.py ran on Python 3.11.9 and read the papers and the model card above that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
