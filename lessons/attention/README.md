[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-12 · Checked 2026-12-12

# Attention: how each token looks back at the others

Attention lets each token look back at the tokens before it, and take in the ones that matter.

## The short answer

A word's meaning depends on the words around it. Attention is how a model takes that in. An attention head turns each token into a query, a key and a value. It scores each token's query against the key of every token so far, and the scores become shares that add up to 100%.

The token then takes in a mix of the values, weighted by the shares. A layer has many heads, and each layer builds on the last.

No one writes these patterns. Training sets the numbers behind the queries, keys and values.

## The picture

![The sentence "The animal didn't cross the street because it", token by token, with the share of attention one head of a small model gives each token from the last word, "it": The 4%, animal 79%, didn 8%, 't 1%, cross 1%, the 0%, street 3%, because 2%, it 2%. A red arrow runs from "it" back to animal's 79%. In red pen: one of 336 heads.](picture.svg)

## How it works

In "The animal didn't cross the street because it", the word 'it' points back to something earlier in the sentence. A model reads the sentence as tokens, and each token starts as a list of numbers that knows only itself, as the embeddings lesson shows. Attention is the step where a token takes in the others.

In each layer, an attention head turns every token's numbers into three lists of numbers, using numbers the model learned: a query, a key and a value. In Qwen2.5-0.5B, the model in Try it, each is 64 numbers long. Think of the query as what a token is looking for, the key as what a token offers, and the value as what a token passes on.

To score a token, the head multiplies the query of 'it' by that token's key, number by number, adds up the 64 products and divides by 8, the square root of 64. The paper that introduced the Transformer in 2017 calls this "Scaled Dot-Product Attention". The scores become shares that add up to 100%, as in the temperature lesson: the higher the score, the bigger the share. In Try it's head, 'animal' scores 3.89, the highest, and gets 79%. A token only looks back, never ahead: the shares for every later token are 0. Before scoring, the query and key are turned by angles that depend on where each token is in the text, so a score depends on where the tokens are as well as what they are. Without that turn, this head would give 'animal' 85%.

Then the token takes in a mix of the values, each weighted by its share: 79% of the value of 'animal', 8% of the value of 'didn', and so on, added up into 64 numbers. This whole step is what researchers mean by attention. The 2017 paper describes it as "mapping a query and a set of key-value pairs to an output", where "The output is computed as a weighted sum of the values". A layer's heads join their mixes, turn them with one more set of learned numbers, and add the result to each token's numbers. So after this layer, 'it' carries some of 'animal'.

An attention head is one set of these learned numbers, so one way of scoring and mixing. Qwen2.5-0.5B has 336 attention heads: 14 in each of its 24 layers. Each head has its own queries, but to save memory the 14 heads in a layer share 2 sets of keys and values, 7 heads to a set. Each layer passes its results to the next, so later layers build on what earlier ones took in.

No one writes a head's pattern. The numbers that make the queries, keys and values start out random, and training sets them like every other number in the model, as the lesson on how models learn shows: when looking at the right tokens helps the model guess the next one, the nudges make that look stronger. Heads form their patterns along the way. One study followed a kind of head that copies a pattern from earlier in the text, and found that these heads "develop at precisely the same point as a sudden sharp increase in in-context learning ability".

The head in Try it, head 5 in layer 5 (counting from 0), links a pronoun to the sentence's first noun. It was picked because of this sentence, then tried on 8 new ones: it gave the first noun more attention every time. But it doesn't work out what the pronoun means. On 6 more sentences where the grammar points the pronoun at the second noun, as in "The kings praised the queen because she", it gave that noun more attention only 3 times. One head follows one pattern. Other heads do other things. Averaged over all 336 heads, 48% of the attention of 'it' went to the first token, 'The'. Researchers call this an attention sink: a first token that draws strong attention even when it isn't important.

The Transformer, the design behind these models, was introduced in 2017 as a network "based solely on attention mechanisms". For a visual walk through the same steps, see 3Blue1Brown's video and the Transformer Explainer below.

## Try it

Paste this into Python 3, after `pip install torch transformers`. The first run downloads Qwen2.5-0.5B-Instruct from Hugging Face, about 1 GB.

```python
# Show where one attention head in a small AI model looks, from the word "it".
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576", attn_implementation="eager")
ids = tok("The animal didn't cross the street because it", return_tensors="pt").input_ids
shares = model(ids, output_attentions=True).attentions[5][0, 5, -1]   # layer 5, head 5 (counting from 0), from the last token, "it"
cells = [f"{tok.decode([t]):>8} {s.item():4.0%}" for t, s in zip(ids[0], shares)]
for i in range(0, len(cells), 3):                                      # three tokens to a line
    print("  ".join(cells[i:i + 3]))
```

What you should see:

```
     The   4%    animal  79%      didn   8%
      't   1%     cross   1%       the   0%
  street   3%   because   2%        it   2%
```

The shares add up to 100%, and most go to 'animal'. "didn't" is two tokens. Change the sentence to "The car hit the wall because it" to see this head pick 'car'. Change the two 5s to see what other heads do. On another computer or version, the shares may differ a little.

## Sources and checks

- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The Transformer, "based solely on attention mechanisms, dispensing with recurrence and convolutions entirely". "An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key." It calls its kind "Scaled Dot-Product Attention": "We compute the dot products of the query with all keys", divide each by the square root of their length, "and apply a softmax function to obtain the weights on the values."
- Olsson et al. (2022), [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895) (Anthropic). "induction heads develop at precisely the same point as a sudden sharp increase in in-context learning ability, visible as a bump in the training loss."
- Qwen Team (2024), [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). Its models use "Grouped Query Attention (GQA, Ainslie et al., 2023) for efficient KV cache utilization" and "Rotary Positional Embeddings (RoPE, Su et al., 2024) for encoding position information".
- Xiao et al. (2023), [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453). An attention sink comes from "the strong attention scores towards initial tokens as a "sink" even if they are not semantically important".
- 3Blue1Brown, [Attention in transformers, step-by-step](https://www.3blue1brown.com/lessons/attention): a visual explanation of attention.
- Cho et al. (2024), [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) ([paper](https://arxiv.org/abs/2408.04619)): "an interactive visualization tool for non-experts to learn Transformers", "running a live GPT-2 instance directly in the browser".
- Qwen, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0): the model in Try it.

Computed by check.py: what Try it prints, the same shares worked out by hand from the head's queries and keys (each 64 numbers, scored, divided by 8 and turned into shares; 'animal' scores 3.89), the head's mix of the values (64 numbers), the shares without the position turn ('animal' 85%), the 2 sets of keys and values shared by each layer's 14 heads, that the shares add up to 100%, that every share for a later token is 0, the 24 layers of 14 heads, the average over all 336 heads (48% to 'The'), the head's attention on the 8 new sentences and on the 6 where the grammar points at the second noun, the model's license, and every quote above found in its source.

**How this was checked** (2026-12-12): check.py ran torch 2.15.0 and transformers 5.25.1 on Python 3.11.9, on a CPU, with Qwen2.5-0.5B-Instruct as Hugging Face served it that day, and read the papers and pages above that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
