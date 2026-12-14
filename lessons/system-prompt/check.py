# check.py for the lesson "System prompts: what AI reads before your question".
# Part A is the snippet printed in the lesson, line for line: it counts what a small model (Qwen2.5-0.5B-Instruct) reads
# when you ask its name, by part, then asks again with a system prompt of our own.
# It needs: pip install torch transformers (the first run downloads the model from Hugging Face, about 1 GB).
# Part B checks every other number and claim the lesson states (it also needs the internet: it reads the sources).
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import sys, transformers
sys.stdout.reconfigure(encoding="utf-8")   # the bars are block characters, whatever the console's code page
transformers.logging.set_verbosity_error()   # the model's loading messages go to stderr either way; this keeps them short

# ---- Part A: printed in the lesson ----
# Count what a small AI model reads when you ask its name, then change the part you never see.
import textwrap
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576")
def ask(chat):
    a = tok.apply_chat_template(chat, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    n = a["input_ids"].shape[1]
    return n, tok.decode(model.generate(**a, max_new_tokens=40, do_sample=False)[0][n:], skip_special_tokens=True)

count = lambda text: len(tok(text).input_ids)
question = {"role": "user", "content": "What is your name?"}
read, reply = ask([question])
system = count("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")   # the line Qwen adds
yours = count(question["content"])
print(f"The model read {read} tokens:")
for part, n in [("system prompt", system), ("who's speaking", read - system - yours), ("your question", yours)]:
    print(f"{part:<15}{n:>2} " + "█" * n)

print("It said:", textwrap.shorten(reply, 34, placeholder="…"))
pip = {"role": "system", "content": "You are Pip, a helper made by a small bakery."}
print("As Pip:", textwrap.shorten(ask([pip, question])[1], 34, placeholder="…"))

# ---- Part B: everything else the lesson states as a number or a check ----
import html, json, re, sys, urllib.request
import torch
print()
print("---- Part B ----")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| Python", sys.version.split()[0],
      "| device: GPU" if next(model.parameters()).is_cuda else "| device: CPU")   # where the model really is

# The 34 tokens, one by one, and what each one is: the system prompt's words, yours, or a token that marks who speaks.
DEFAULT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
chat_ids = lambda chat: tok.apply_chat_template(chat, add_generation_prompt=True, return_dict=True, return_tensors="pt")["input_ids"][0]
seen, seen2 = chat_ids([question]), chat_ids([pip, question])
print("the stream the model read, whole:")
print(tok.decode(seen), end="")
print("Try it's full replies | Qwen:", reply, "| Pip:", ask([pip, question])[1])
pieces = [tok.decode([t]) for t in seen.tolist()]
print("the tokens the model read:", pieces)
n_system = len(tok(DEFAULT).input_ids)
n_yours = len(tok(question["content"]).input_ids)
print("of", len(seen), "tokens:", n_system, "the system prompt,", n_yours, "yours,", len(seen) - n_system - n_yours,
      "marking who speaks (", pieces.count("<|im_start|>"), "<|im_start|>,", pieces.count("<|im_end|>"), "<|im_end|>,",
      sum(p in ("system", "user", "assistant") for p in pieces), "role names,", pieces.count("\n"), "line breaks )")
print("the system prompt is in what the model read:", DEFAULT in tok.decode(seen))
# Where the default comes from: the model's own chat template adds it when the chat has no system message.
tpl = tok.chat_template
print("the chat template holds the default line:", ("'" + DEFAULT + "'") in tpl,
      "| only when the first message isn't a system message:", "{%- if messages[0]['role'] == 'system' %}" in tpl)
print("with our system prompt, Qwen's default line is gone:", DEFAULT not in tok.decode(seen2), "| tokens read:", len(seen2))

# Warm and cold, as in the KV cache lesson: what a 50,000-token chat costs on Claude Sonnet 5.5, in dollars a million tokens,
# from Anthropic's pricing page as read on 2026-12-10 (platform.claude.com/docs/en/about-claude/pricing): a 5-minute cache
# write 2.50, a cache hit (reading it) 0.10. Typed here, as in that lesson: the page isn't something a script can read reliably.
chat = 50_000
warm, cold = chat * 0.10 / 1e6, chat * 2.50 / 1e6
print(f"Claude Sonnet 5.5, a {chat:,}-token chat: warm cache ${warm:.3f}, cold cache (worked out and stored again) ${cold:.3f}",
      f"| cold is {cold / warm:.0f} times as much as warm")

# Claude Code's start: what it sends before your first word, measured (only when asked: it spends a little of your usage).
# The same one-line question in an empty folder, three ways: as it comes; with no tools; and with no tools and a one-line
# system prompt of our own. The differences split the total into the tool list, the system prompt and the rest.
import os, shutil, subprocess, tempfile
if os.environ.get("MEASURE_CLAUDE_CODE") == "1" and shutil.which("claude"):
    def sent(*extra):
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run(["claude", "-p", "Reply with the single word OK.", "--output-format", "json", "--model", "sonnet", *extra],
                               cwd=d, capture_output=True, text=True, encoding="utf-8", timeout=300)
        u = json.loads(r.stdout)["usage"]
        return u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"]
    version = subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()
    full, no_tools, own = sent(), sent("--tools", ""), sent("--tools", "", "--system-prompt", "You are a helpful assistant.")
    print(f"Claude Code {version}: {full:,} tokens sent for a one-line question | the tool list about {full - no_tools:,}",
          f"| the system prompt about {no_tools - own:,} | the rest (instruction files, the question) {own:,}")
else:
    print("Claude Code measurement: skipped (set MEASURE_CLAUDE_CODE=1, with Claude Code installed, to run it)")

# Anthropic's published system prompts for its Claude apps: the newest one on the Claude Sonnet 5.5 page, in words.
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lesson-check"})) as r:
        return r.read().decode("utf-8")
overview = re.sub(r"\s+", " ", get("https://platform.claude.com/docs/en/release-notes/system-prompts.md"))
sonnet = get("https://platform.claude.com/docs/en/release-notes/system-prompts/claude-sonnet-5-5.md")
date, text = re.findall(r"^## (.*?)\n\n```text wrap\n(.*?)\n```", sonnet, re.S | re.M)[0]
print("Claude Sonnet 5.5's app system prompt, newest on the page:", date, "|", len(text.split()), "words |",
      len(re.findall(r"^## ", sonnet, re.M)), "dated versions on the page")
print("its top sections:", re.findall(r"^<([a-z_]+)>$", text, re.M)[:12])
docs = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", get("https://huggingface.co/docs/transformers/main/en/chat_templating"))))
memory = re.sub(r"\s+", " ", get("https://code.claude.com/docs/en/memory.md"))
info = json.loads(get("https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct"))
flat = lambda page: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))
wallace = flat(get("https://arxiv.org/abs/2404.13208"))
constitution = flat(get("https://www.anthropic.com/constitution"))
print("Qwen2.5-0.5B-Instruct: license", info["cardData"]["license"], "| revision", info["sha"][:7])
quotes = {
    "Anthropic: a system prompt in its apps": (overview, "desktop apps, and mobile apps use a system prompt at the start of every conversation."),
    "Anthropic: the published version": (overview, "these pages publish one version of the core system prompt, used in some chats with web search turned off."),
    "Hugging Face: a token sequence": (docs, "get converted to a token sequence, often with control tokens like <|user|> or <|assistant|> or <|end_of_message|> , which allow the model to see the chat structure."),
    "Claude Code: at the start of every session": (memory, "Claude reads them at the start of every session."),
    "Claude Code: a user message": (memory, "CLAUDE.md content is delivered as a user message after the system prompt, not as part of the system prompt itself."),
    "Claude Code: no guarantee": (memory, "there's no guarantee of strict compliance"),
    "Wallace et al.: the same priority": (wallace, "LLMs often consider system prompts (e.g., text from an application developer) to be the same priority as text from untrusted users"),
    "Wallace et al.: lower-privileged": (wallace, "teaches LLMs to selectively ignore lower-privileged instructions."),
    "Anthropic constitution: operators": (constitution, "Claude should treat messages from operators like messages from a relatively (but not unconditionally) trusted manager or employer, within the limits set by Anthropic"),
    "Anthropic constitution: not strict": (constitution, "This is not a strict hierarchy, however. There are things users are entitled to that operators cannot override"),
}
for name, (page, text) in quotes.items():
    print("quote found,", name + ":", text in page)
