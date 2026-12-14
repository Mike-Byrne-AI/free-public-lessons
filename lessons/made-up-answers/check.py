# check.py for the lesson "Hallucinations and why they happen".
# Part A is the snippet printed in the lesson, line for line: a small model (Qwen2.5-0.5B-Instruct) is asked how many
# moons Mars has, and its chances for the word after "Mars has" are printed.
# It needs: pip install torch transformers (the first run downloads the model from Hugging Face, about 1 GB). Part B
# also needs the internet, to find each quote in its source.
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import transformers
transformers.logging.set_verbosity_error()   # the model's loading messages go to stderr either way; this keeps them short

# ---- Part A: printed in the lesson ----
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

# ---- Part B: everything else the lesson states as a number or a check ----
import html, json, re, sys, urllib.request
print()
print("---- Part B ----")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| Python", sys.version.split()[0],
      "| device: GPU" if next(model.parameters()).is_cuda else "| device: CPU")   # where the model really is
start, ids = ask["input_ids"].shape[1], out.sequences[0]
k += start

# The chances Part A prints, with the top five, to one more place: generate()'s, after the model's own setting
# repetition_penalty 1.1 (a token already in the text is made a little less likely); and the model's raw chances,
# before that setting, read straight from the model on the same tokens.
g = model.generation_config
print("the model's own settings: do_sample", g.do_sample, "| temperature", g.temperature, "| top_k", g.top_k, "| top_p", g.top_p, "| repetition_penalty", g.repetition_penalty)
top = chances.float().topk(5)
print('the token after "Mars has": the model wrote', repr(tok.decode(ids[k])), "| top five, after repetition_penalty:",
      ", ".join(f"{tok.decode([int(i)])!r} {float(v):.1%}" for v, i in zip(top.values, top.indices)))
print("  every token it wrote was the most likely one then (greedy):", all(int(ids[start + i]) == int(out.scores[i][0].argmax()) for i in range(len(out.scores))))
raw = torch.softmax(model(ids[None, :k]).logits[0, -1].float(), dim=-1).topk(5)
print("  the raw chances, before repetition_penalty:", ", ".join(f"{tok.decode([int(i)])!r} {float(v):.1%}" for v, i in zip(raw.values, raw.indices)))
# The blank token ' ' is how the model starts a digit: " 2" is two tokens, ' ' then '2'.
print('  " 2" is the tokens', tok.encode(" 2"), "| ' ' is", tok.encode(" "))
blank = torch.softmax(model(torch.cat([ids[:k], torch.tensor(tok.encode(" "))])[None, :]).logits[0, -1].float(), dim=-1).topk(3)
print("  after the blank token, the next token's top three:", ", ".join(f"{tok.decode([int(i)])!r} {float(v):.1%}" for v, i in zip(blank.values, blank.indices)))

# Asked again with the model's own settings (do_sample: each token picked by chance), ten times: the first sentence of each.
for seed in range(10):
    torch.manual_seed(seed)
    r = tok.decode(model.generate(**ask, max_new_tokens=50)[0][start:], skip_special_tokens=True)
    print(f"by chance, seed {seed}:", re.split(r"(?<=[.!?])\s", r.strip(), maxsplit=1)[0])

# Try it with do_sample=False taken out: the model's own settings (temperature, top_k, top_p) reshape the chances
# before each pick, so the three chances Try it prints change too. One run, seed 0.
torch.manual_seed(0)
own = model.generate(**ask, max_new_tokens=30, output_scores=True, return_dict_in_generate=True)
own_words = [tok.decode(i) for i in own.sequences[0][start:]]
j = next(i for i in range(len(own_words)) if "".join(own_words[:i]).endswith("Mars has"))
own_chances = torch.softmax(own.scores[j][0], dim=-1)
print("Try it without do_sample=False (seed 0), the three chances:",
      ", ".join(f"{w.strip()} {own_chances[tok.encode(w)[0]]:.0%}" for w in [" one", " no", " two"]))

# Where each pick leads: the reply up to "Mars has", each of the three tokens, then written on (greedy).
for word in [" one", " no", " two"]:
    a = torch.cat([ids[:k], torch.tensor(tok.encode(word))])[None, :]
    more = tok.decode(model.generate(a, attention_mask=torch.ones_like(a), max_new_tokens=15, do_sample=False)[0][a.shape[1]:], skip_special_tokens=True)
    print(f'"Mars has{word}" goes on:', repr(more.split("\n")[0]))

# The model on Hugging Face: its license and revision.
def get(url, accept=None):
    h = {"User-Agent": "lesson-check"}
    if accept:
        h["Accept"] = accept
    with urllib.request.urlopen(urllib.request.Request(url, headers=h)) as r:
        return r.read().decode("utf-8")
info = json.loads(get("https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct"))
print("Qwen2.5-0.5B-Instruct: license", info["cardData"]["license"], "| revision", info["sha"][:7])

# Every quote the lesson gives, found in its source today.
flat = lambda s: re.sub(r"\s+", " ", html.unescape(s))
def arxiv(n):
    return flat(re.findall(r"<summary>(.*?)</summary>", get("http://export.arxiv.org/api/query?id_list=" + n), re.S)[0])
kalai, laban, sclar, shuster, liu = (arxiv(n) for n in ["2509.04664", "2505.06120", "2310.11324", "2104.07567", "2307.03172"])
laban_paper = flat(re.sub(r"<[^>]+>", " ", get("https://arxiv.org/html/2505.06120")))
anthropic = flat(get("https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations.md"))
nasa = flat(re.sub(r"<[^>]+>", " ", get("https://science.nasa.gov/mars/moons/")))
quotes = {
    "Kalai et al.: reward guessing": (kalai, "language models hallucinate because the training and evaluation procedures reward guessing over acknowledging uncertainty"),
    "Laban et al.: 39%": (laban, "an average drop of 39% across six generation tasks"),
    "Laban et al.: lost": (laban, "when LLMs take a wrong turn in a conversation, they get lost and do not recover"),
    "Laban et al.: start again": (laban_paper, "starting a new conversation that repeats the same information might yield significantly better outcomes"),
    "Liu et al.: the middle": (liu, "significantly degrades when models must access relevant information in the middle of long contexts"),
    "Sclar et al.: 76 points": (sclar, "performance differences of up to 76 accuracy points"),
    "Sclar et al.: LLaMA-2-13B": (sclar, "LLaMA-2-13B"),
    "Shuster et al.: retrieval": (shuster, "substantially reduce the well-known problem of knowledge hallucination"),
    "Anthropic: I don't know": (anthropic, "Allow Claude to say “I don’t know”"),
    "Anthropic: citations": (anthropic, "Verify with citations"),
    "NASA: two moons": (nasa, "Mars has two moons, Phobos and Deimos"),
}
for name, (page, text) in quotes.items():
    print("quote found,", name + ":", text.lower() in page.lower())
