[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-12 · Checked 2026-12-12

# Harness engineering: the setup around an AI agent

A harness is what you set up around an AI agent ahead of time, so it works your way.

## The short answer

A coding agent is an AI model in an app with tools. Harness engineering sets up what goes around it ahead of time.

Instruction files tell the agent how you work. Skills and agents are jobs set up once. Hooks can block a step or deliver a message. Linters and scanners check its code. Handoff/memory links sessions. You can build many more parts.

When the agent makes a mistake, you add to the harness, so it's harder to repeat. Like a frame for a fruit tree, a harness doesn't grow the tree. It guides the growth.

## The picture

![An AI agent, the AI model in its app, in the middle. Above it, set up ahead of time: instructions, skills and agents. Below it, the parts that check and carry the work on: hooks, code tools, and handoff/memory. A frame drawn around them all is the harness.](picture.svg)

## How it works

A coding agent has two parts, as the agents lesson shows: the AI model, which decides what to do next, and the app around it, which carries out each step. Harness engineering is about everything else around them: the files in your project and the settings in the app that shape every session before you type a word.

The name took off in early 2026. On 2026-02-05, Mitchell Hashimoto wrote: "I've grown to calling this "harness engineering."" He describes it as "the idea that anytime you find an agent makes a mistake, you take the time to engineer a solution such that the agent never makes that mistake again." Six days later, OpenAI published "Harness engineering: leveraging Codex in an agent-first world", with the line "Humans steer. Agents execute."

**Instructions.** A file like CLAUDE.md or AGENTS.md sits in your project, and the agent reads it at the start of each session, alongside the system prompt, as the system prompt lesson shows. It holds how you work: the commands to run, the rules of the project, what to leave alone. OpenAI's team treats theirs "as the table of contents" rather than an encyclopedia: a short map that points to the documents with the details. An instruction is still a request. The model tries to follow it, but nothing makes it.

**Skills and agents.** A skill is a set of instructions for one kind of job, saved once in its own folder. Claude Code's docs put it this way: "Claude uses skills when relevant, or you can invoke one directly with `/skill-name`." A subagent is a helper the main agent can hand a job to. "Each subagent runs in its own context window with a custom system prompt", so it starts fresh, with only its own instructions, and sends back a summary. The agent reports lesson suggests one for checking another agent's work. You write each one once, and every later session can use it.

**Hooks.** A hook is code, not an instruction to the AI: a small program the app runs at set moments, such as just before each tool call. It checks the step and can allow it or block it, as the hooks lesson shows. It can also deliver a message: a hook can add text to what the model reads, like a key rule alongside each prompt you send, or a reminder at the start of each session. Claude Code's guide to hooks says they give "deterministic control: certain actions always happen rather than relying on the LLM to choose to run them." So the message arrives every time the hook runs and succeeds. Whether the model follows it is another matter: once delivered, it is text the model reads, like an instruction. (Claude Code also offers hooks that ask an AI model to decide. The ones in these lessons are plain code.) On my site I put it this way: "You write it once and the system enforces it from then on, without being asked and without being remembered." Use instructions for how you'd like the work done, and hooks for the few rules that must hold.

**Linters and scanners.** A linter is a program that reads code and flags likely mistakes without running it, like a name that is used but never set. A scanner looks through files for things that shouldn't be there, like a password or a private name. They give the agent a quick, exact check it can run on its own work, every time. OpenAI's team writes that "we enforce these rules with custom linters and structural tests." Before my lessons go public, a scan reads every file and stops the release if it finds the name of a private project or a folder path from my own computer.

**Automations.** Some jobs have steps that must run the same way, in the same order, every time: build, check, release. An automation is a script or command in the harness that runs them, so the agent calls one tool instead of remembering each step. My Reels are made this way: one command builds the video and the slides, then checks them, that every line stays on screen long enough to read and that no text runs off the edge.

**Handoff/memory.** When a session ends, what it worked out is gone, unless it was written down. Handoff and memory write it down, so the next session picks up where the last one left off, faster, and what earlier sessions learned isn't lost. A handoff is the note a session leaves before it stops: what it did, what's left, and what to watch out for. The next session reads it first. Memory lasts longer than one session: short notes the agent reads at the start of every session, like a rule you gave it and why, or a mistake not to repeat. My agent keeps one note per fact, with an index it reads first. Anthropic's guide to agents that work across many sessions says "each new session begins with no memory of what came before", and its fix is a progress file kept "alongside the git history." A later lesson says more about this.

**And more.** These are the common parts, not the whole list. A harness can hold any tool your work needs, like a script that checks the numbers in a report, or a check that a page has no broken links. A later lesson is about building your own.

On my site I wrote: "All of these "AI tools" are documents with specific formatting, in a specific place." And: "The writing became the tooling."

My own harness is Espalier (its repository isn't public right now). An espalier is "a fruit tree trained to grow flat against a frame". Two of its parts go past the basics:

- **The ledger.** "Known forward work lives in a ledger." Each row is one known problem, with a small read-only check that shows the problem is still there. "The headline counts are generated from the rows and checked by a test, so nobody can type them into agreement."
- **Seats.** Several sessions can work on one project at once. Each is a seat: "one session in its own checkout, under its own name." A seat claims the files it works on "so another does not duplicate them", and one seat can hand out the jobs. Each seat writes a handoff before its context gets too full.

A harness has limits. A hook only guards what it checks, as the hooks lesson shows, and Espalier's own README calls its hooks "seatbelts for agent drift, not a sandbox." The point is fewer repeated mistakes, not none.

## Try it

Save this as `harness_check.py` and run it in Python 3 with a project folder: `python harness_check.py my-project`. It needs nothing else. It looks for the files where Claude Code keeps each part. Other agents use similar files under other names.

```python
# List the parts of an AI agent harness that a project folder has.
import json, sys
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").expanduser()
if not root.is_dir():
    sys.exit(f"{root} is not a folder.")

def find(*patterns):
    return sorted(p.relative_to(root).as_posix() for pat in patterns for p in root.glob(pat))

hooks = [h for f in find(".claude/settings*.json")
         for groups in json.loads((root / f).read_text(encoding="utf-8-sig")).get("hooks", {}).values()
         for g in groups for h in g.get("hooks", [])]
parts = {
    "Instructions": find("CLAUDE.md", "AGENTS.md"),
    "Skills": find(".claude/skills/*/SKILL.md"),
    "Agents": find(".claude/agents/*.md"),
    "Hooks": hooks,
    "Code tools": find("ruff.toml", ".pre-commit-config.yaml", "eslint.config.*"),
    "Handoff/memory": find("HANDOFF*.md", "*progress*.txt", "*progress*.md", "MEMORY.md", "memory/*.md"),
}
rows = [f"{name:<15}{len(found) or '-':>2}" for name, found in parts.items()]
for left, right in zip(rows[:3], rows[3:]):   # two columns of three
    print(left, "   ", right)

print(sum(map(bool, parts.values())), "of", len(parts), "parts")
```

On a small example project that check.py builds, it prints this.

What you should see:

```
Instructions    1     Hooks           1
Skills          2     Code tools      1
Agents          1     Handoff/memory  -
5 of 6 parts
```

The example project has every part but a handoff or memory. Claude Code keeps its own memory notes in your home folder, outside the project, so the script doesn't count those. Run it on your own project to see which parts you have. Then ask your agent: "Before you stop, write HANDOFF.md: what you did, what's left, and what to watch out for."

## Sources and checks

- Mitchell Hashimoto (2026), [My AI Adoption Journey](https://mitchellh.com/writing/my-ai-adoption-journey), "Step 5: Engineer the Harness", 2026-02-05: "I've grown to calling this "harness engineering."" and "anytime you find an agent makes a mistake, you take the time to engineer a solution such that the agent never makes that mistake again."
- Ryan Lopopolo, OpenAI (2026), [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/), 2026-02-11: "Humans steer. Agents execute.", AGENTS.md "as the table of contents", and "we enforce these rules with custom linters and structural tests."
- Anthropic (2025), [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 2025-11-26: "each new session begins with no memory of what came before", and the progress file "alongside the git history."
- Claude Code docs, [Hooks guide](https://code.claude.com/docs/en/hooks-guide): hooks give "deterministic control: certain actions always happen rather than relying on the LLM to choose to run them."
- Claude Code docs, [Hooks](https://code.claude.com/docs/en/hooks): for `UserPromptSubmit` and `SessionStart` hooks, "Claude Code adds plain-text stdout as context that Claude can see and act on."
- Claude Code docs, [Skills](https://code.claude.com/docs/en/skills) ("Claude uses skills when relevant, or you can invoke one directly with `/skill-name`") and [Subagents](https://code.claude.com/docs/en/sub-agents) ("Each subagent runs in its own context window with a custom system prompt").
- My own writing, [From vibe coder to engineer](https://michaelbyrne.dev/notes/vibe-coder-to-engineer/): the hook callout, "All of these "AI tools" are documents with specific formatting, in a specific place." and "The writing became the tooling."
- My own agent harness, Espalier (its repository isn't public right now), and [its page on my site](https://michaelbyrne.dev/projects/espalier-harness/): the ledger, quoted from the page; the seats, from its workflow guide; "seatbelts for agent drift, not a sandbox", from its README.

Computed by check.py: the example project it builds, what Try it prints on it (5 of 6 parts), the six days between the two posts, and every quote above found in its source (but the Espalier workflow guide's and README's, which aren't online to read).

**How this was checked** (2026-12-12): check.py ran on Python 3.11.9 and read the pages above that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
