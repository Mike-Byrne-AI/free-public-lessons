[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-13 · Checked 2026-12-13

# Specialised workspaces: a harness for each kind of work

Give each kind of work its own workspace, with a harness built for that work.

## The short answer

The harness engineering lesson set up a harness around one project. I don't build one harness for everything. I build a workspace for each kind of work I repeat, each with its own harness.

I have one for music videos, one for small business websites, and this one, for these lessons. Each has its own tools, checks and rules, made for that work.

Each fix goes back into its workspace, so every later job there starts ahead. Most of its checks are scripts any agent can run.

## The picture

![Three cards side by side, each its own workspace with its own harness: video, website and lessons. In each, the tool made for that work: the round tool, the starter and the fact check. In each, a red loop: its fixes go back into it. Above them, any coding agent, with a line to each.](picture.svg)

## How it works

The harness engineering lesson showed the parts that go around an AI agent: instructions, skills and agents, hooks, code tools, handoff and memory. Most of them were set up around one project. I keep a separate workspace for each kind of work, each in its own repository, with the tools, checks and rules that work needs. My website workspace makes each new site from a starter, and each lesson here starts from templates, so a new job begins with its files, checks and instructions already in place. Their repositories aren't public, so I describe them here instead of linking them.

The idea came while I worked on the first music video. I told its agents, on 2026-11-04: "The harness itself is an artifact, as well as the video. We want to build the top quality reusable workspace for this work." (I've fixed my typos in these quotes.) Three things show how that works.

**A tool that grew out of the work.** In my video workspace, each note I give on a video becomes a round. My words go in first, word for word. Then one agent builds the change, another tries to break it, a third fixes what broke, and a blind reader, who has seen none of the plans, watches the clip and says what looks wrong. Each round's workflow used to be written by hand. A minute before that note, I had said a fix for one scene "should probably become harness tooling." That note asked for the useful tools left in scratch folders too. The agents went through those folders and found the same helper scripts written again, round after round. One helper script had 154 copies before it joined the workspace. The round itself became a tool too: a round is now a short file, and the tool writes its workflow and lists every agent call it will make before anything runs.

**A check built for this work.** This workspace makes lessons, so its harness checks facts. Every sentence of a lesson page, and every line on its Reel and slides, goes to agents that haven't seen the work before. They label each line: checks out, simplified on purpose, or wrong. Another agent then tries to prove each "wrong" mistaken. What they find goes in a file beside the lesson, and the build won't call a lesson ready while a line is unchecked or a wrong one is unanswered. On the lesson before this one, it checked 143 lines. Each line it called wrong was fixed, or I decided to keep it, before the lesson went out.

**Any coding agent can pick it up.** What this workspace knows is written in its files: the steps for each week, the rules every lesson must pass, and each lesson's fact check. The rules run as checks, not only as advice. So I can open this workspace with any coding agent that reads files and runs commands, and it finds the same steps and the same checks. What one agent remembers on its own, outside the files, stays with that agent.

**What the records show.** I went back through each workspace's own records. In this workshop, I count a lesson in calendar days, from its first draft to its release, with other projects going on beside it. My first lesson took about two weeks, as I built its tools alongside other projects. Lesson 14 took a day. Each lesson now starts from one template, and one command builds its Reel and slides. On 2026-12-07, seven new drafts were started in 47 minutes.

My video workspace shows something else: more hands off, not faster. I gave the direction, the story and 147 notes. The agents made 3,022 pictures. 62 agent runs went more than 5 hours on their own, the longest 16 hours, while I worked on other things. The runs didn't get quicker: later ones did more checking, so they took longer.

My SQL workspace connects the others. It keeps one searchable database of 7,277 entries from 40 of my projects: documents, tools, findings, decisions, notes and more. It records which ones confirm, refute or replace each other. I made it to "look at and retrieve a finding from one project in any of the others so we can cross reference and cut down duplicate building." So an agent working in any project asks it before building, to see what another project already found. Agents have asked it 168 times, from more than 15 projects.

OpenAI's team put the split this way: "Humans steer. Agents execute." A workspace is where that steering is kept, so it carries over to the next job of that kind.

A workspace has limits. One built for one kind of work doesn't fit another, which is why I keep them apart. Building one takes time up front, which pays off only when the work repeats. And it doesn't do the work: the agents do, and you still steer.

## Try it

Save this as `new_job.py` and run it in Python 3 with a template folder and a name for the new job: `python new_job.py lesson-template my-lesson`. It needs nothing else. It copies the template into a new folder, then lists every line in its files still marked TODO.

```python
# Start a new job from a template folder, then list what is still to fill in.
import shutil, sys
from pathlib import Path
if len(sys.argv) != 3 or not Path(sys.argv[1]).is_dir() or Path(sys.argv[2]).exists():
    sys.exit("Run it as: python new_job.py <template folder> <new job name>. The new name must not be taken yet.")

template, job = Path(sys.argv[1]), Path(sys.argv[2])
shutil.copytree(template, job)
files = [p for p in sorted(job.rglob("*"), key=str) if p.is_file()]
print(len(files), "files copied from", template.name)
for f in files:
    for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if "TODO" in line:
            print(f"  to fill: {f.relative_to(job).as_posix()} line {n}")
```

On a small example template that check.py builds, it prints this.

What you should see:

```
4 files copied from lesson-template
  to fill: README.md line 1
  to fill: README.md line 3
  to fill: post.md line 2
```

The example template has an instructions file, a check script, a lesson page and a post, and three lines to fill in. Make a template for work you do again and again, with your instructions file and your checks in it, and start each job from it. Then ask your agent: "Make a template folder from this project: keep the rules and the checks, and mark what each new job has to fill in with TODO."

## Sources and checks

- Ryan Lopopolo, OpenAI (2026), [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/), 2026-02-11: "Humans steer. Agents execute."
- My own workspaces (their repositories aren't public right now): the video workspace's decisions file (my two 2026-11-04 notes, and that night's search of the scratch folders, 154 copies of one script; its 147 notes), its page on rounds (the steps of a round, and the tool that writes a round's workflow), its generated pictures (3,022) and its archived workflow runs' times (62 over 5 hours, the longest 16 hours); the website workspace's README (the starter); the SQL workspace's README (what I made it for), its research database (7,277 entries from 40 projects) and its log of the questions agents asked it (168 times, from more than 15 project folders).
- This workshop's own files: the start command, which writes a new lesson's files from templates; the fact check's steps; the last lesson's fact check record (143 lines); its git history and the lessons' Released dates (lesson 1: first draft 2026-10-12, released 2026-10-26); and my coding agent's session logs, for when the start command ran (lessons 7 to 13 on 2026-12-07, lesson 14 on 2026-12-12).

Computed by check.py: the example template it builds and what Try it prints on it, and the OpenAI quote found on its page. On 2026-12-13, check.py found each quote from my own workspaces and this workshop's records in its file, and printed each number the page gives from them.

**How this was checked** (2026-12-13): check.py ran on Python 3.11.9 and read the page above that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
