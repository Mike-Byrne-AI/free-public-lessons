# check.py for the lesson "Harness memory: what a harness is, and how it remembers".
# Part A runs the snippet printed in the lesson (read from README.md's Try it, so the two can't drift apart) on a small
# example project that it builds in a temporary folder: an instructions file, a handoff note and two memory notes, each
# dated a set number of days ago. It needs only Python 3.
# Part B checks every other number and quote the lesson states. It reads the three pages it quotes (it needs the
# internet), this workshop's own files when it runs inside it, and my coding agent's memory folders when it is told where
# they are: set LESSON_MEMORY to that folder (on my machine, ~/.claude/memory), and my Espalier harness when it is told
# where it is: set LESSON_HARNESS to its folder. Without them, it says so and skips those checks: neither is public.
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import html, os, re, shutil, subprocess, sys, tempfile, time, unicodedata, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = (HERE / "README.md").read_text(encoding="utf-8")

# ---- Part A: printed in the lesson ----
snippet = re.search(r"## Try it.*?```python\n(.*?)```", README, re.S).group(1)
project = {   # each file, its words, and how many days ago it last changed
    "CLAUDE.md": ("# How we work here\nRun the tests before you say it works.\n", 3),
    "HANDOFF.md": ("Done: the login page. Left: the tests for it.\n", 1),
    "memory/MEMORY.md": ("- [Build steps](build-steps.md): how this project builds\n", 12),
    "memory/build-steps.md": ("Build with make, then run the tests.\n", 64),
}
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "my-project"
    now = time.time()
    for name, (text, days) in project.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
        when = now - days * 86400 - 3600   # an hour past the whole day, so the count can't tip over while it runs
        os.utime(folder / name, (when, when))
    script = Path(tmp) / "memory_age.py"
    script.write_text(snippet, encoding="utf-8")
    run = subprocess.run([sys.executable, str(script), str(folder)], capture_output=True, text=True, check=True, cwd=tmp)
    print(run.stdout, end="")
    # Claude Code's own memory notes live in ~/.claude/projects/<project>/memory/: the same script, run on that folder
    home = Path(tmp) / "projects"
    notes = ["my-project/memory/MEMORY.md", "my-project/memory/build-steps.md", "other-project/memory/MEMORY.md"]
    for name in notes:
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text("a note\n", encoding="utf-8")
    run_home = subprocess.run([sys.executable, str(script), str(home)], capture_output=True, text=True, check=True, cwd=tmp)
    home_found = sum(f"{n:<24}" in run_home.stdout or n + " " in run_home.stdout for n in notes)
    # Checked, not printed. "~" becomes the home folder inside the script (Windows' own shells pass it on as typed), a
    # package's files under node_modules are left out, and a folder that isn't there gets a plain message.
    fake_home = Path(tmp) / "home"
    shutil.copytree(home, fake_home / ".claude" / "projects")
    at_home = dict(os.environ, HOME=str(fake_home), USERPROFILE=str(fake_home))
    tilde = subprocess.run([sys.executable, str(script), "~/.claude/projects"], capture_output=True, text=True, env=at_home, cwd=tmp)
    assert tilde.returncode == 0 and tilde.stdout == run_home.stdout, (tilde.stdout, tilde.stderr)
    (folder / "node_modules" / "some-package").mkdir(parents=True)
    (folder / "node_modules" / "some-package" / "AGENTS.md").write_text("a package's own file\n", encoding="utf-8")
    again = subprocess.run([sys.executable, str(script), str(folder)], capture_output=True, text=True, cwd=tmp)
    assert again.returncode == 0 and again.stdout == run.stdout, again.stdout
    typo = subprocess.run([sys.executable, str(script), str(folder) + "-typo"], capture_output=True, text=True, cwd=tmp)
    assert typo.returncode == 1 and typo.stderr.strip().endswith("is not a folder."), typo.stderr

# ---- Part B: everything else the lesson states as a number or a check ----
print("---- Part B ----")
print("Python", sys.version.split()[0])
print("Try it run on a ~/.claude/projects folder lists", home_found, "of its", len(notes), "memory files")

def plain(text):   # one form for the page and the quote: ligatures undone, curly quotes straight, spaces single
    text = unicodedata.normalize("NFKC", text)
    for a, b in [("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')]:
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text)

def page(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (lesson-check)"})) as r:
            text = r.read().decode("utf-8", errors="replace")
            return plain(text if url.endswith(".md") else html.unescape(re.sub(r"<[^>]+>", " ", text)))   # markdown keeps its <project>
    except Exception as e:   # a page that won't load is reported, not skipped quietly
        print(f"could not read {url}: {type(e).__name__}")
        return ""

quotes = {
    # the docs' markdown copy: the same words as the page, without the page's code formatting splitting them
    "https://code.claude.com/docs/en/memory.md": [
        "Each Claude Code session begins with a fresh context window.",
        "Claude treats CLAUDE.md files and auto memory as context. They aren't enforced configuration.",
        "one line per memory, loaded at session start",
        "the first 200 lines or 25KB of `MEMORY.md`",
        "merge or drop stale entries",
        "to remove outdated or conflicting instructions",
        "The `<project>` path is derived from the git repository",
        "autoMemoryDirectory",
    ],
    "https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents": [
        "a software project staffed by engineers working in shifts",
        "each new engineer arrives with no memory of what happened on the previous shift.",
        "Read the git logs and progress files to get up to speed on what was recently worked on.",
    ],
    "https://michaelbyrne.dev/notes/vibe-coder-to-engineer/": [
        'All of these "AI tools" are documents with specific formatting, in a specific place.',
    ],
}
for url, qs in quotes.items():
    text = page(url)
    for q in qs:
        print("quote found:", plain(q).replace("`", "")[:60], "->", plain(q) in text or plain(q).replace("`", "") in text)

# this workshop's own files: there when check.py runs inside it, not in a public copy of the lesson
WORKSHOP = HERE.parent.parent
if (WORKSHOP / "POSTING.md").is_file():
    lessons = sorted(p.parent.name for p in (WORKSHOP / "lessons").glob("*/README.md") if not p.parent.name.startswith("_"))
    same = [n for n in lessons if all((WORKSHOP / "lessons" / n / f).is_file() for f in ("README.md", "post.md", "check.py"))]
    print("lesson folders:", len(lessons), "with README.md, post.md and check.py:", len(same))
    posting = (WORKSHOP / "POSTING.md").read_text(encoding="utf-8")
    week = posting.split("## Each week", 1)[1].split("\n## ", 1)[0]
    steps = re.findall(r"^(\d+)\. \*\*(.+?)\*\*", week, re.M)
    print("POSTING.md steps each week:", len(steps), "first:", steps[0][1], "last:", steps[-1][1])
    print("the release scan has its list of private names:", "PRIVATE_NAMES" in (WORKSHOP / "release" / "public-cut.mjs").read_text(encoding="utf-8"))
else:
    print("not inside the workshop: its lesson folders and steps not counted here")

# my coding agent's memory folders: one folder a project, an index and one note a memory, each note marked with its kind
MEM = os.environ.get("LESSON_MEMORY")
if MEM:
    mem = Path(MEM).expanduser()
    folders = [d for d in mem.iterdir() if d.is_dir() and not d.name.startswith("_")]   # "_" folders are old copies kept after moves
    notes = [f for d in folders for f in d.glob("*.md") if f.name != "MEMORY.md"]
    kinds = {}
    for f in notes:
        m = re.search(r"^\s*type:\s*(\w+)", f.read_text(encoding="utf-8", errors="replace"), re.M)
        kinds[m.group(1) if m else "none"] = kinds.get(m.group(1) if m else "none", 0) + 1
    print("memory notes:", len(notes), "in", len({f.parent for f in notes}), "project folders; kinds:", dict(sorted(kinds.items(), key=lambda kv: -kv[1])))
else:
    print("LESSON_MEMORY not set: the memory notes not counted here")

# my Espalier harness: each line the lesson states about its recall engine and its seats, found in Espalier's own files
ESP = os.environ.get("LESSON_HARNESS")
if ESP:
    esp = Path(ESP).expanduser()
    def has(rel, *needles):
        text = re.sub(r"\s+", " ", (esp / rel).read_text(encoding="utf-8"))
        return all(n in text for n in needles)
    facts = [
        ("recall pushes: a hook adds a note when its trigger matches, on session start, a prompt, a tool call or a failed one",
         "tools/cc/hooks/_reinject.py", ["Recall engine: trigger-correlated context reinjection (the push side)",
                                         "SessionStart | UserPromptSubmit | PreToolUse | PostToolUse | PostToolUseFailure"]),
        ("recall only adds context and never blocks", "tools/cc/hooks/_reinject.py", ["it only injects context, it NEVER denies"]),
        ("recall pulls: /recall returns up to four candidates from two rankers, and the agent picks",
         ".claude/commands/recall.md", ["up to four candidates, two rankers, you pick"]),
        ("a seat is one Claude Code session in its own copy of the project", "tools/cc/seat.py",
         ["A seat is one Claude Code session in its own checkout"]),
        ("the dispatcher seat hands out the jobs", "tools/cc/mail.py", ["an ``assign`` is the dispatcher giving a job"]),
        ("the seats leave messages in git, and a new session reads the headlines when it starts", "tools/cc/mail.py",
         ["one append-only ref per machine on origin", "reads the headlines at SessionStart"]),
    ]
    for what, rel, needles in facts:
        print("Espalier:", what, "->", has(rel, *needles))
else:
    print("LESSON_HARNESS not set: the Espalier lines not checked here")
