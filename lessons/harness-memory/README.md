[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-13 · Checked 2026-12-13

# Harness memory: what a harness is, and how it remembers

A harness is folders and files your agent reads and runs, and it remembers by writing things down.

## The short answer

A harness isn't just one program. It's folders and files laid out so an agent can find its way, with code tools where the work needs them, and a set way of using them.

The AI model doesn't change as you work. Each session starts fresh. What a harness remembers is written down in files the next session reads.

Files and folders are a big part. Harnesses often include code too, scripts and hooks that run as part of the system, and even that code is kept in a folder.

## The picture

![On the left, a project folder holding four files: CLAUDE.md, steps.md, check.py and memory. Small teal gears sit beside check.py, and a teal shield on the folder's edge. On the right, a first session with a red arrow down into memory, then a red arrow from memory to a second session.](picture.svg)

## How it works

The harness engineering lesson named the parts that go around an AI agent: instructions, skills and agents, hooks, code tools, handoff and memory. Look at where each one lives and you find the same thing every time: a file in a folder. Claude Code reads its instructions from CLAUDE.md, its skills from `.claude/skills`, its subagents from `.claude/agents` and its hooks from a settings file. On my site I wrote: "All of these "AI tools" are documents with specific formatting, in a specific place."

Three things turn a folder of files into a harness.

**A layout.** Every job of one kind keeps the same files in the same places, so an agent knows where to look before it starts. In this workshop, each lesson is a folder with the same files: README.md (the lesson page), post.md (every word on the Reel and slides), check.py (the code behind every number) and checks.md (the fact check). There are 16 lesson folders, all laid out the same way.

**Tools where the work needs them.** A small program sits beside the thing it checks, or at the step it guards. Each lesson's check.py sits beside the page whose numbers it computes. The build checks every line on the Reel before it writes the video. A scan runs at the release step and stops it if a private name or a folder path from my computer gets through.

**A set way of using the folders.** One file says the steps, in order. This workshop's POSTING.md lists 13 steps for each lesson, from "Start the lesson" to "Numbers, 48 hours later". Each step says who does it, the agent or me.

**Why each part is there.** Each part covers something the model can't do on its own. It can't know how you work, so instructions tell it. An instruction is only a request: Claude Code's docs say "Claude treats CLAUDE.md files and auto memory as context. They aren't enforced configuration." So for a rule that must hold every time, a hook runs code instead. A check script gives the same answer every time it runs, so the agent has something exact to test its work against. And when a session ends, what it worked out is gone, unless something wrote it down.

**How a harness remembers.** The AI model doesn't learn from your sessions: what it learned in training stays fixed while you use it. Claude Code's docs put it plainly: "Each Claude Code session begins with a fresh context window." Whatever carries over is text in a file that the next session reads. There are three common ways.

- **A handoff note.** Anthropic compares long agent work to "a software project staffed by engineers working in shifts", where "each new engineer arrives with no memory of what happened on the previous shift." Their fix is a progress file. Each new session is told to "Read the git logs and progress files to get up to speed on what was recently worked on." My Espalier harness hands off between sessions running at the same time, too. It can run several Claude Code sessions at once, each in its own copy of the project, called a seat. One seat, the dispatcher, hands out the jobs. The seats leave each other messages in git, and each new session reads the headlines when it starts, so it knows what's done and who is working on what.
- **Memory notes with an index.** Claude Code's auto memory keeps a MEMORY.md index, "one line per memory, loaded at session start", and a short file for each memory, which it reads only when it needs one. Only "the first 200 lines or 25KB of MEMORY.md" load at the start, so the index stays short. My coding agent keeps 595 notes in the memory folders of 61 projects. 182 of them are about how I want it to work, each with the reason.
- **A searchable store.** For what many projects know, my SQL workspace keeps one database that agents in any project can ask, as the last lesson shows.

**Recall.** A note only helps if it comes back at the right moment. Espalier's recall engine does that in two ways. It pushes: a hook puts a short note in front of the agent when that note's moment comes, such as a session starting or an edit failing. It only adds context and never blocks anything. And it pulls: the agent asks with a `/recall` command, which returns up to four matching notes, ranked two different ways, and the agent picks the one that answers.

**Four gaps to watch for.** Here is each one, and what fills it.

- **No handoff at the end.** A session that stops without writing down what's left leaves the next one guessing. A handoff note, or a progress file like Anthropic's, fills it.
- **No record of what was ruled out.** Notes tend to keep what worked. A dead end that isn't written down gets tried again. My SQL workspace records which findings confirm, refute or replace each other, so a ruled-out idea stays ruled out.
- **Nothing that checks a note is still true.** A note can go stale: a file gets renamed, a rule changes. Claude Code reminds the agent to "merge or drop stale entries" when its index gets long, and its docs suggest a regular review "to remove outdated or conflicting instructions." The Try it script below shows how long since each memory file changed.
- **Memory that breaks when a folder moves.** Claude Code files each project's memory under the project's path: "The `<project>` path is derived from the git repository." Move the folder and a new session can find none. The `autoMemoryDirectory` setting pins it to a fixed place.

Memory has limits. It is text the model reads, so it can be wrong, out of date, or skipped. Keep it short, and check it.

## Try it

Save this as `memory_age.py` and run it in Python 3 with a project folder: `python memory_age.py my-project`. It needs nothing else. It lists the files a project's agent remembers by, and how many days since each one changed.

```python
# List the files an agent remembers by, and how long since each one changed.
import sys, time
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").expanduser()
if not root.is_dir():
    sys.exit(f"{root} is not a folder.")

patterns = ["**/CLAUDE.md", "**/AGENTS.md", "HANDOFF*.md", "*progress*", "**/MEMORY.md", "**/memory/*.md"]
skip = {"node_modules", "site-packages"}   # other people's code, not this project's notes
found = {p for pat in patterns for p in root.glob(pat) if p.is_file() and not skip & set(p.relative_to(root).parts)}
found = sorted(found, key=lambda p: p.as_posix())
print(f"{'file':<24}days")
old = 0
for p in found:
    days = int((time.time() - p.stat().st_mtime) // 86400)
    old += days > 30
    print(f"{p.relative_to(root).as_posix():<24}{days:>4}{'  <- still true?' if days > 30 else ''}")

print(len(found), "files,", old, "not changed in 30 days")
```

On a small example project that check.py builds, it prints this.

What you should see:

```
file                    days
CLAUDE.md                  3
HANDOFF.md                 1
memory/MEMORY.md          12
memory/build-steps.md     64  <- still true?
4 files, 1 not changed in 30 days
```

The example project's build steps note hasn't changed in 64 days, so it's worth checking it still matches how the project builds. Claude Code keeps its own memory notes in your home folder, outside the project, under `~/.claude/projects`, so run it on that folder too. Then ask your agent: "Read each memory note, check it against the project as it is now, and tell me which are out of date."

## Sources and checks

- Claude Code docs, [How Claude remembers your project](https://code.claude.com/docs/en/memory): "Each Claude Code session begins with a fresh context window."; "Claude treats CLAUDE.md files and auto memory as context. They aren't enforced configuration."; MEMORY.md, "one line per memory, loaded at session start", and "the first 200 lines or 25KB of MEMORY.md"; "merge or drop stale entries"; "to remove outdated or conflicting instructions"; "The `<project>` path is derived from the git repository"; the `autoMemoryDirectory` setting.
- Anthropic (2025), [Effective harnesses for long-running agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents), 2025-11-26: "a software project staffed by engineers working in shifts", "each new engineer arrives with no memory of what happened on the previous shift", and "Read the git logs and progress files to get up to speed on what was recently worked on."
- My own writing, [From vibe coder to engineer](https://michaelbyrne.dev/notes/vibe-coder-to-engineer/): "All of these "AI tools" are documents with specific formatting, in a specific place."
- This workshop's own files: the lesson folders, POSTING.md's steps, and the release scan.
- My own coding agent's memory folders (not public): the notes and their kinds; my SQL workspace; and my Espalier harness, its recall engine and its seats (their repositories aren't public right now).

Computed by check.py: the example project it builds and what Try it prints on it, what it lists when run on a folder laid out like `~/.claude/projects`, each quote above found in its source, the lesson folders and POSTING.md's 13 steps, and, when it is told where my memory folders are, the notes (595 in 61 projects, 182 of them about how I want it to work), and, when it is told where Espalier is, the lines this page states about its recall engine and seats, each found in Espalier's own files.

**How this was checked** (2026-12-13): check.py ran on Python 3.11.9 and read the pages above that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
