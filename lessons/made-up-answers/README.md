[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-11 · Checked 2026-12-11

# Hallucinations and why they happen

AI picks each next token by its chances, not by checking facts. A likely answer can still be false.

## The short answer

AI writes its reply one token at a time. For each next token, the model gives every token it knows a chance, and one is picked by those chances. The model isn't checking facts: it writes what is likely to come next. A likely answer can still be false, and it reads just as sure as a true one. That's a hallucination. Asked "How many moons does Mars have?", a small model wrote "Mars has one moon, Phobos." Mars has two moons, Phobos and Deimos.

## The picture

![Asked "How many moons does Mars have?", a small AI model had written "Mars has". Its chances for the next token: one 45%, no 14%, two 8%. One was picked, and the reply went on: one moon, Phobos. Mars has two moons, Phobos and Deimos.](picture.svg)

## How it works

Every reply is built from chances. Asked "How many moons does Mars have?", the small model in Try it wrote "Mars has", then gave the next token its chances: "one" 45%, "no" 14% and "two" 8%. (It could also start the digit "2", with a blank token: 17%.) It wrote "one", and went on: "one moon, Phobos." Mars has two moons, Phobos and Deimos. The true answer had a chance; a false one had more.

In this test, the most likely token was picked every time. Left to its own settings, the model picks each token by chance instead, so the same question can get a different answer. Asked ten more times, it said Mars has one moon seven times, no moons twice, and two moons once.

Nothing in the reply shows the chances. A made-up answer comes out in the same plain words as a fact. Kalai and colleagues argue that training and tests reward an answer over "I don't know", so models learn to answer anyway.

Hallucinations are more likely in long chats and with confusing prompts. In one study, AI models did 39% worse, on average, when a task's details came over several turns of a chat instead of in one prompt: once they took a wrong turn, they got lost and did not recover. In another, models used facts in the middle of a long input worse than facts at its start or end. And a prompt's format alone, with the same words in it, moved one model's score by up to 76 points.

Some ways to reduce them: give the model sources to work from, let it say "I don't know", ask it to back each claim with a quote, and start a new chat with everything in one prompt when a chat goes wrong. None of these stops hallucinations completely, so check what matters.

## Try it

Paste this into Python 3, after `pip install torch transformers`. The first run downloads Qwen2.5-0.5B-Instruct from Hugging Face, about 1 GB.

```python
# Ask a small AI model how many moons Mars has, then show its chances for the word after "Mars has".
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576", dtype=torch.float32)
ask = tok.apply_chat_template([{"role": "user", "content": "How many moons does Mars have?"}], add_generation_prompt=True, return_dict=True, return_tensors="pt")
out = model.generate(**ask, max_new_tokens=30, do_sample=False, output_scores=True, return_dict_in_generate=True)
words = [tok.decode(i) for i in out.sequences[0][ask["input_ids"].shape[1]:]]
print("model:", "".join(words).replace("<|im_end|>", ""))
k = next(i for i in range(len(words)) if "".join(words[:i]).endswith("Mars has"))
chances = torch.softmax(out.scores[k][0], dim=-1)
for word in [" one", " no", " two"]:
    print(f'after "Mars has",{word}: {chances[tok.encode(word)[0]]:.0%}')
```

What you should see:

```
model: Mars has one moon, Phobos.
after "Mars has", one: 45%
after "Mars has", no: 14%
after "Mars has", two: 8%
```

The model picked the most likely token each time (do_sample=False), and still got it wrong. Take out `do_sample=False` and run it a few times: the model picks by chance, and the answer can change. The three chances come out different too (69%, 14% and 0% in my run), because the model's own settings reshape them before each pick. On another computer or version, the reply may differ.

## Sources and checks

- Kalai et al. (2025), [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664). They argue models hallucinate "because the training and evaluation procedures reward guessing over acknowledging uncertainty".
- Laban et al. (2025), [LLMs Get Lost In Multi-Turn Conversation](https://arxiv.org/abs/2505.06120): "an average drop of 39% across six generation tasks"; "when LLMs take a wrong turn in a conversation, they get lost and do not recover"; and "starting a new conversation that repeats the same information might yield significantly better outcomes".
- Liu et al. (2023), [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172): performance "significantly degrades when models must access relevant information in the middle of long contexts".
- Sclar et al. (2023), [Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design](https://arxiv.org/abs/2310.11324): "performance differences of up to 76 accuracy points" from the prompt's format alone, on LLaMA-2-13B.
- Shuster et al. (2021), [Retrieval Augmentation Reduces Hallucination in Conversation](https://arxiv.org/abs/2104.07567): models that look up sources "substantially reduce the well-known problem of knowledge hallucination".
- Anthropic, [Reduce hallucinations](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations) (Claude docs): "Allow Claude to say “I don’t know”" and "Verify with citations".
- NASA, [Moons of Mars](https://science.nasa.gov/mars/moons/): "Mars has two moons, Phobos and Deimos".
- Qwen, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0): the model in Try it.

Computed by check.py: what Try it prints, the 45%, 14% and 8% (after one of the model's own settings, which makes a token already in the text a little less likely; before it: 43%, 14% and 8%), the blank token's 17% and what comes after it ("2", 80% of the time), the ten replies picked by chance, where each of the three tokens leads, and every quote above found in its source.

**How this was checked** (2026-12-11, and again 2026-12-13 for the chances without do_sample=False): check.py ran torch 2.6.0 and transformers 4.57.3 on Python 3.11.9, on a CPU, with Qwen2.5-0.5B-Instruct (revision 7ae5576) as Hugging Face served it that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
