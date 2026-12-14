[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-11 · Checked 2026-12-11

# System prompts: what AI reads before your question

Before your question, the app adds text you don't see. The model reads it all, and it shapes the answer.

## The short answer

When you type a question, the model doesn't read only your words. It also has a system prompt put in front of your message. It's a set of instructions the app's makers 'bake in' to every chat, and in the app, you can't change it or remove it.

The app also marks who said what with special tokens. The model reads all of it as one stream of tokens, and the system prompt shapes the answer. In this lesson's test, a small model asked its name said Qwen. With a different system prompt, it said Pip.

The system prompt isn't like the rest of the chat. Models are trained to rank it above your messages, so when the two disagree, the system prompt usually wins.

## The picture

![The text Qwen2.5-0.5B-Instruct reads when you type "What is your name?", line by line. Only that question is yours. Above it, in teal, a system prompt you never typed: You are Qwen, created by Alibaba Cloud. You are a helpful assistant. Around each message, tokens that mark who speaks: im_start system, im_end, im_start user, im_start assistant. Then the model's reply: I am Qwen.](picture.svg)

## How it works

A chat is a list of messages, each with a role: system, user or assistant. Before the model reads it, a chat template turns the list into one stream of tokens, with special tokens that mark where each message starts and ends. For Qwen2.5, the small model in Try it, a message starts with `<|im_start|>` and its role, and ends with `<|im_end|>`. The stream ends with `<|im_start|>assistant`, so the next tokens the model writes are its reply.

If the chat has no system message, Qwen's template adds one: "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." So when you ask its name, the answer comes from a line you never typed. You typed 5 tokens, and the model read 34. Of those 34 tokens, 16 were the system prompt, 5 were yours, and 13 marked who was speaking.

With an open-weight model, you can change the system prompt. Qwen2.5 is one: anyone can download its weights and run it with their own code, and that code builds the chat. So you can give it any system prompt, or change the template so it adds none. Given a system prompt that called it Pip, Qwen said its name was Pip.

The apps you use work the same way, with much longer system prompts. Anthropic's Claude apps on the web, desktop and phone use a system prompt at the start of every conversation, and Anthropic publishes a version of it. One version Anthropic publishes, for Claude Sonnet 5.5 in its apps, is about 3,900 words long. It covers what the model should know about Anthropic's products, how to format answers, and when to refuse.

A coding agent works the same way. Its app adds the tool list, as the agents lesson shows, and your instruction file, like CLAUDE.md or AGENTS.md. Claude Code reads that file at the start of every session, and sends it as a user message after the system prompt. So CLAUDE.md adds your text on top of the system prompt, in your part of the chat, not inside the system prompt itself. Either way, it is text the model reads, so there is no guarantee the model follows it. That is the gap the hooks lesson closes: a hook is code the app runs, not text the model reads.

The system prompt isn't ordinary context, though. It is privileged: models are trained to give it more weight than the messages after it. OpenAI calls this an instruction hierarchy, and trains its models to "selectively ignore lower-privileged instructions" (Wallace et al., 2024). Anthropic's constitution for Claude gives the operator, who writes the system prompt, more trust than the user, "within the limits set by Anthropic". So when your message and the system prompt disagree, the model usually sides with the system prompt. When it doesn't, that is mostly because its makers chose so in training: as Anthropic puts it, "there are things users are entitled to that operators cannot override." And a model can simply slip: no training makes it follow every rule every time.

In Claude Code, the system prompt and its tool list come to tens of thousands of tokens before you type a word. On 2026-12-11, with Claude Code 2.1.330, a one-line question in an empty folder sent 44,893 tokens: about 40,000 of them the tool list, about 2,000 the system prompt's own words, and the rest my own instruction files. The count changes with each version and with the tools you add. After one question and one answer, a chat is often near 50,000 tokens.

That is where the KV cache lesson comes in. Come back to a chat after its cache has gone cold, and the next message works out the whole chat again and stores it again, even if it has only a few messages. On Claude Sonnet 5.5's API prices, 50,000 tokens cost $0.125 to work out and store again, and $0.005 to read from a warm cache: 25 times as much. A cold return to a "short" chat isn't cheap.

## Try it

Paste this into Python 3, after `pip install torch transformers`. The first run downloads Qwen2.5-0.5B-Instruct from Hugging Face, about 1 GB.

```python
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
```

What you should see:

```
The model read 34 tokens:
system prompt  16 ████████████████
who's speaking 13 █████████████
your question   5 █████
It said: I am Qwen, a large language model…
As Pip: I am Pip, a friendly and helpful…
```

You typed 5 of the 34 tokens. The other 29 are the system prompt and the tokens that mark who is speaking. Write your own system prompt in place of Pip's, such as "Always answer in French.", to see how it changes the reply. To see the whole stream the model read, add `print(tok.apply_chat_template([question], tokenize=False, add_generation_prompt=True))`. On another computer or version, the model's words may differ.

## Sources and checks

- Anthropic, [System prompts](https://platform.claude.com/docs/en/release-notes/system-prompts) (Claude release notes). Claude's web interface, desktop apps, and mobile apps "use a system prompt at the start of every conversation"; "these pages publish one version of the core system prompt, used in some chats with web search turned off." The 3,900 words are the version dated November 9, 2026, on the [Claude Sonnet 5.5 page](https://platform.claude.com/docs/en/release-notes/system-prompts/claude-sonnet-5-5).
- Hugging Face, [Chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) (Transformers docs). The messages "get converted to a token sequence, often with control tokens", "which allow the model to see the chat structure."
- Anthropic, [How Claude remembers your project](https://code.claude.com/docs/en/memory) (Claude Code docs). "Claude reads them at the start of every session"; "CLAUDE.md content is delivered as a user message after the system prompt, not as part of the system prompt itself"; "there's no guarantee of strict compliance".
- Wallace et al. (2024), [The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions](https://arxiv.org/abs/2404.13208) (OpenAI). LLMs "often consider system prompts (e.g., text from an application developer) to be the same priority as text from untrusted users"; the method "teaches LLMs to selectively ignore lower-privileged instructions."
- Anthropic, [Claude's constitution](https://www.anthropic.com/constitution). "Claude should treat messages from operators like messages from a relatively (but not unconditionally) trusted manager or employer, within the limits set by Anthropic"; "This is not a strict hierarchy, however. There are things users are entitled to that operators cannot override".
- Anthropic, [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) (Claude docs), as in the KV cache lesson: Claude Sonnet 5.5 at $2.50 a million tokens for a 5-minute cache write and $0.10 for a cache hit.
- My measurement of Claude Code: `claude -p "Reply with the single word OK." --output-format json`, in an empty folder, adding up the input tokens it reports; run again with `--tools ""` (no tools), and again with `--system-prompt "You are a helpful assistant."` as well, to split the total. check.py runs it when asked (`MEASURE_CLAUDE_CODE=1`).
- Qwen, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0): the model in Try it, and its chat template, which adds the default system prompt.

Computed by check.py: what Try it prints, each of the 34 tokens and what it is (16 the system prompt, 5 yours, 13 marking who speaks), the default line in Qwen's chat template and the rule that adds it, the word count of the published Claude Sonnet 5.5 system prompt, the model's license, the warm and cold cache prices for 50,000 tokens ($0.005, $0.125, 25 times as much), the Claude Code measurement (44,893 tokens, and its split), and every quote above found in its source.

**How this was checked** (2026-12-11): check.py ran torch 2.15.0 and transformers 5.25.1 on Python 3.11.9, on a CPU, with Qwen2.5-0.5B-Instruct as Hugging Face served it that day, and read the docs above that day. It measured Claude Code 2.1.330, with MEASURE_CLAUDE_CODE=1, on my machine.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
