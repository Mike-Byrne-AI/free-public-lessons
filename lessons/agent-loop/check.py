# check.py for the lesson "Agents: an AI model in a loop with tools".
# Part A is the snippet printed in the lesson, line for line: a small model (Qwen2.5-0.5B-Instruct), one tool and a loop.
# It needs: pip install torch transformers (the first run downloads the model from Hugging Face, about 1 GB).
# Part B checks every other number and claim the lesson states (it also needs the internet: it reads the docs and papers).
# With LIVE=1 it also gives Claude Code the quick Try it's prompt once (claude -p, the Haiku model, under a cent), in a
# throwaway folder, and reports the tool calls it made.
# Run it and save what it prints: LIVE=1 python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import transformers
transformers.logging.set_verbosity_error()   # the model's loading messages go to stderr either way; this keeps them short

# ---- Part A: printed in the lesson ----
# A small AI agent: a model, one tool and a loop. The model only writes text; the loop runs the tool it asks for.
import json, re
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576")
def multiply(a: int, b: int) -> int:
    """Multiply two whole numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    return a * b

tools = {"multiply": multiply}   # every tool the app offers, by name
chat = [{"role": "user", "content": "What is 4821 times 7394?"}]
for step in range(5):   # stop after five steps, whatever happens
    ask = tok.apply_chat_template(chat, tools=list(tools.values()), add_generation_prompt=True, return_dict=True, return_tensors="pt")
    reply = tok.decode(model.generate(**ask, max_new_tokens=100, do_sample=False)[0][ask["input_ids"].shape[1]:], skip_special_tokens=True)
    print("model:", reply)
    call = re.search(r"<tool_call>(.*?)</tool_call>", reply, re.S)
    if not call:
        break   # no tool asked for: this reply is the answer
    request = json.loads(call.group(1))
    result = tools[request["name"]](**request["arguments"])   # run the tool the model named
    print("app:", request["name"], "gives", result)
    chat += [{"role": "assistant", "content": reply}, {"role": "tool", "content": str(result)}]

# ---- Part B: everything else the lesson states as a number or a check ----
import html, sys, urllib.request
import torch
print()
print("---- Part B ----")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| Python", sys.version.split()[0],
      "| device: GPU" if next(model.parameters()).is_cuda else "| device: CPU")   # where the model really is
print("steps the loop ran:", step + 1, "| replies that asked for a tool:", sum(1 for m in chat if m["role"] == "tool"))
print("4821 x 7394 =", f"{4821 * 7394:,}", "| the model's last reply has it:", str(4821 * 7394) in reply)

# What the model reads: the tool list and the <tool_call> rule are text, written in before the question by the
# model's own chat template.
seen = tok.apply_chat_template([{"role": "user", "content": "What is 4821 times 7394?"}], tools=[multiply], add_generation_prompt=True, tokenize=False)
tools_part = seen.split("<tools>\n", 1)[1].split("\n</tools>", 1)[0]   # the list itself, not the rule's mention of the tags
print("what the model reads holds the tool list as text:", '"name": "multiply"' in tools_part, "| the list:", tools_part)
rule = next(line for line in seen.splitlines() if "<tool_call></tool_call>" in line)
print("and the rule:", rule)
print("the tool list comes before the question:", seen.index("<tools>") < seen.index("What is 4821 times 7394?"))
# Where the tool's result goes in what the model reads: Part A's whole conversation, written out by the same template.
turns = tok.apply_chat_template(chat, tools=[multiply], tokenize=False)
result_turn = turns[turns.rindex("<|im_start|>", 0, turns.index("<tool_response>")):].split("<|im_end|>", 1)[0]
print("the tool's result is written into a user turn, like a prompt:", result_turn.startswith("<|im_start|>user\n<tool_response>"),
      "| that turn:", repr(result_turn))

# The same model, the same question, no tool: it writes out its working (greedy, as in Part A, up to 1,200 tokens).
plain = tok.apply_chat_template([{"role": "user", "content": "What is 4821 times 7394?"}], add_generation_prompt=True, return_dict=True, return_tensors="pt")
out = model.generate(**plain, max_new_tokens=1200, do_sample=False)[0][plain["input_ids"].shape[1]:]
working = tok.decode(out, skip_special_tokens=True)
first = next(line for line in working.splitlines() if "\\times" in line and "=" in line and "(" in line)
final = re.findall(r"\d{5,}", working)[-1]
print("without the tool:", len(out), "tokens, ending", repr(working.strip().splitlines()[-1]))
print("its answer:", f"{int(final):,}", "| right:", int(final) == 4821 * 7394, "| off by", f"{abs(int(final) - 4821 * 7394):,}")
print("its first line of working:", repr(first.strip()), "| 5000 - 79 =", 5000 - 79, "| 7000 + 9 =", 7000 + 9)

# The model on Hugging Face: its license, its revision and the download's size.
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lesson-check"})) as r:
        return r.read().decode("utf-8")
info = json.loads(get("https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct?blobs=true"))
size = sum(s.get("size") or 0 for s in info["siblings"])
weights = next(s["size"] for s in info["siblings"] if s["rfilename"] == "model.safetensors")
print("Qwen2.5-0.5B-Instruct: license", info["cardData"]["license"], "| revision", info["sha"][:7],
      "| download", f"{size:,}", "bytes", f"({size / 1e9:.2f} GB; the weights {weights / 1e9:.2f} GB)")

# Every quote the lesson gives, found in its source today.
def text_of(page):   # an HTML page as plain text, or a docs page's Markdown as it is
    t = get(page)
    if page.endswith(".md"):
        return re.sub(r"\s+", " ", t)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))
guide = text_of("https://www.anthropic.com/engineering/building-effective-agents")
how = text_of("https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works.md")
overview = text_of("https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview.md")
handle = text_of("https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls.md")
permissions = text_of("https://code.claude.com/docs/en/permissions.md")
arxiv = get("http://export.arxiv.org/api/query?id_list=2302.04761")
abstract = re.sub(r"\s+", " ", html.unescape(re.findall(r"<summary>(.*?)</summary>", arxiv, re.S)[0]))
quotes = {
    "guide: agents are LLMs using tools in a loop": (guide, "They are typically just LLMs using tools based on environmental feedback in a loop."),
    "guide: a maximum number of iterations": (guide, "it’s also common to include stopping conditions (such as a maximum number of iterations) to maintain control"),
    "docs: each tool call is a round trip": (how, "every tool call is a round trip: the model asks, you execute, you report back, the model continues."),
    "docs: a system prompt for tool use": (overview, "When you use `tools`, the API also automatically includes a special system prompt for the model that enables tool use."),
    "Toolformer: struggle with arithmetic": (abstract, "struggle with basic functionality, such as arithmetic or factual lookup, where much simpler and smaller models excel"),
    "Toolformer: a calculator": (abstract, "We incorporate a range of tools, including a calculator"),
    "docs: each result goes back in a user message": (handle, "Add a `user` message with one `tool_result` block for each `tool_use` block in that content, even if the tool failed."),
    "Claude Code docs: allow rules": (permissions, "rules let Claude Code use the specified tool without manual approval."),
    "Claude Code docs: deny rules": (permissions, "rules prevent Claude Code from using the specified tool."),
}
for name, (page, text) in quotes.items():
    print("quote found,", name + ":", text in page)

# The quick Try it, once (LIVE=1): Claude Code on Haiku in a throwaway folder, given Try it's prompt word for word, with
# only its tools to write, read and find files and to run wc and ls. Nothing but that folder's own settings load. What
# counts: the tool calls it made in a row, where each result went (a user message, like a prompt), the files it made
# and their words counted here, and whether its answer names the longest. Paths are printed from the folder, never whole.
import os, pathlib, shutil, subprocess, tempfile
readme = pathlib.Path(__file__).with_name("README.md").read_text(encoding="utf-8")
TRY = re.search(r'The quick way: in any coding agent, in a new folder, ask: "(.*?)"', readme).group(1)
if os.environ.get("LIVE") == "1" and shutil.which("claude"):
    live = pathlib.Path(tempfile.mkdtemp(prefix="agents-live-"))
    subprocess.run(["git", "init", "-q", str(live)])
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE")}   # a clean session, even from inside another
    home = pathlib.Path.home().as_posix()
    keep_out = json.dumps({"claudeMdExcludes": [home + "/.claude/CLAUDE.md", "**/.claude/CLAUDE.md"]})
    run = subprocess.run([shutil.which("claude"), "-p", TRY, "--model", "haiku", "--output-format", "stream-json", "--verbose",
                          "--setting-sources", "project", "--settings", keep_out, "--no-session-persistence",
                          "--tools", "Write,Read,Bash,Glob", "--permission-mode", "acceptEdits",
                          "--allowedTools", "Write", "Read", "Glob", "Bash(wc:*)", "Bash(ls:*)", "--max-turns", "12"],
                         cwd=live, env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)
    events = [json.loads(line) for line in run.stdout.splitlines() if line.strip().startswith("{")]
    short = lambda s: str(s).replace(str(live), ".").replace(live.as_posix(), ".").replace("\\\\", "\\")
    calls, results = [], {}
    for e in events:
        for block in (e.get("message") or {}).get("content") or []:
            if not isinstance(block, dict):
                continue
            if e["type"] == "assistant" and block.get("type") == "tool_use":
                calls.append(block)
            if block.get("type") == "tool_result":
                results[block["tool_use_id"]] = (e["message"]["role"], block)
    end = next(e for e in events if e["type"] == "result")
    print("live: claude", subprocess.run([shutil.which("claude"), "--version"], capture_output=True, text=True).stdout.strip(),
          "| model:", next(e["model"] for e in events if e.get("subtype") == "init"))
    print("live: the prompt:", repr(TRY))
    print("live: tool calls in a row before the answer:", len(calls), "|", ", ".join(c["name"] for c in calls))
    print("live: every result went back in a user message:", all(results.get(c["id"], ("none",))[0] == "user" for c in calls),
          "| calls the permissions stopped:", len(end.get("permission_denials", [])))
    for c in calls:
        role, block = results.get(c["id"], ("none", {}))
        text = block.get("content")
        text = text if isinstance(text, str) else " ".join(p.get("text", "") for p in text or [])
        what = c["input"].get("command") or c["input"].get("file_path") or c["input"].get("pattern")
        print("  ", c["name"], repr(short(what)), "->", repr(short(text.strip())[:120]))
    poems = {p.name: len(p.read_text(encoding="utf-8").split()) for p in sorted(live.glob("*.txt"))}
    longest = max(poems, key=poems.get)
    print("live: files made:", ", ".join(f"{n} {w} words" for n, w in poems.items()), "| longest:", longest,
          "| a tie:", list(poems.values()).count(poems[longest]) > 1)
    print("live: the answer names it:", longest in end.get("result", ""), "| the answer:", repr(short(end.get("result", "")).strip()))
else:
    print("live: skipped (run with LIVE=1, with Claude Code installed)")
