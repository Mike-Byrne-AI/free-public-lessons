[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-11 · Checked 2026-12-11

# Agents: an AI model in a loop with tools

An AI model can only write text. An agent puts it in a loop, so it can use tools.

## The short answer

An AI model can only write text. An AI agent puts the model in a loop with tools, like a file reader, a terminal or a web search. To use a tool, the model writes a request. The app around the model runs the tool and adds the result to the conversation.

Then the model reads the result and writes its next reply. The result reaches the model like a new prompt, one you didn't have to type. So a string of tool calls is like a string of automated prompts. The loop ends when a reply asks for no tool.

## The picture

![A conversation, read top to bottom. Your prompt asks: which one is longest? The model writes a request: wc -w poem*.txt. The app runs it and adds the result: 12, 23 and 51 words. The model reads that and answers: is poem3.txt. It asks for no tool, so the loop is done.](picture.svg)

## How it works

The model never sees a tool, only text about it. Before your question, the app adds a list of the tools to what the model reads: each tool's name, what it does and the inputs it takes. Qwen2.5, the small model in Try it, gets that list along with a rule: to call a tool, write its name and inputs between `<tool_call>` tags. Claude's API works the same way: when a request includes tools, it adds a special system prompt for the model that enables tool use.

The app reads every reply. If the reply asks for a tool, the app runs the tool, adds the result to the conversation, and runs the model again. If not, the reply is the answer, and the loop stops. Anthropic's docs describe each tool call as a round trip: the model asks, you execute, you report back, the model continues. Agents often also stop after a set number of steps, to keep control. The Python agent in Try it stops after five.

The result goes back to the model the same way your prompt does. Claude's API docs say to add a user message with one tool result for each tool call, and Qwen2.5's chat template writes the result into a user turn. So to the model, a string of tool calls reads like a string of prompts, written by the app instead of you.

Tools do what the model can't do well on its own. Without the tool, the same model got 34,591,289, not 35,646,474. In the first line of its working, it wrote 4821 as 5000 minus 79, which is 4921. The Toolformer paper makes the same point: language models struggle with arithmetic, where much simpler programs do well, so its model learned to call a calculator.

A coding agent works the same way, with tools for reading a file, editing it and running a command, and many steps in a row. Each tool call goes through the app before it runs, which is also where a hook can stop it. Anthropic's guide to building agents says agents are typically just LLMs using tools based on environmental feedback in a loop.

One model can run many agents. The model is like the species, the agent is like an individual of that species. Agents can be equipped with tools and permissions to accomplish tasks, and prohibited from others. In Claude Code, for example, allow rules let it use a tool without asking you first, and deny rules stop it from using a tool at all.

## Try it

The quick way: in any coding agent, in a new folder, ask: "Write three short poems of different lengths, each in its own text file. Then tell me which one is longest. Count the words, don't guess."

Watch what it does before it answers. It writes each poem with a tool call, then runs a command to count the words. Each result goes back to the model like a prompt you didn't type. In check.py's run, Claude Code on Haiku made four tool calls in a row: it wrote the three poems, counted their words with `wc -w` (12, 23 and 51 words), and only then answered that poem3.txt was the longest.

Or build a tiny agent yourself. Paste this into Python 3, after `pip install torch transformers`. The first run downloads Qwen2.5-0.5B-Instruct from Hugging Face, about 1 GB.

```python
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
```

What you should see:

```
model: <tool_call>
{"name": "multiply", "arguments": {"a": 4821, "b": 7394}}
</tool_call>
app: multiply gives 35646474
model: The product of 4821 and 7394 is 35646474.
```

The model's first reply is a request, not an answer. The app runs it, and the model's second reply uses the result. On another computer or version, the model's words may differ a little. Change the question, or add a `subtract` tool, to see what the model asks for.

## Sources and checks

- Anthropic (2024), [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents). Agents "are typically just LLMs using tools based on environmental feedback in a loop"; stopping conditions, "such as a maximum number of iterations", keep control.
- Anthropic, [How tool use works](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works) and [Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) (Claude API docs). Each tool call is a round trip ("the model asks, you execute, you report back, the model continues"); with tools, the API adds a special system prompt for the model that enables tool use. [Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls): "Add a `user` message with one `tool_result` block for each `tool_use` block".
- Anthropic, [Configure permissions](https://code.claude.com/docs/en/permissions) (Claude Code docs). Allow rules "let Claude Code use the specified tool without manual approval"; deny rules "prevent Claude Code from using the specified tool".
- Schick et al. (2023), [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761). Language models "struggle with basic functionality, such as arithmetic or factual lookup, where much simpler and smaller models excel"; its tools include a calculator.
- Qwen, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0): the model, and its chat template, which writes the tool list and the `<tool_call>` rule into what the model reads.

Computed by check.py: what Try it prints, the product 35,646,474, the tool list and the `<tool_call>` rule in what the model reads, the same model's answer without the tool (34,591,289) and its first line of working (5000 minus 79 for 4821; 5000 minus 79 is 4921), the download's size, the model's license, the tool's result written into a user turn by Qwen2.5's chat template, every quote above found in its source, and, in one live run, Claude Code's four tool calls for the quick Try it, each result sent back in a user message, the poems' word counts (12, 23 and 51 words) and its answer.

**How this was checked** (2026-12-11): check.py ran torch 2.15.0 and transformers 5.25.1 on Python 3.11.9, on a CPU, with Qwen2.5-0.5B-Instruct as Hugging Face served it that day, ran the quick Try it once in Claude Code 2.1.330 on Claude Haiku 5.5, and read the docs and papers above that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
