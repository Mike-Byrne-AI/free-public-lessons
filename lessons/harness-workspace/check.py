# check.py for the lesson "Specialised workspaces: a harness for each kind of work".
# Part A runs the snippet printed in the lesson (read from README.md's Try it, so the two can't drift apart) on a small
# example template that it builds in a temporary folder: an instructions file, a check script, a lesson page and a post,
# with three lines marked TODO. It needs only Python 3.
# Part B checks every other number and quote the lesson states. It reads OpenAI's page (it needs the internet), and the
# files of my own workspaces when it is told where they are: set VIDEO_WORKSPACE and WEBSITE_WORKSPACE to their folders.
# Without them it says so and skips those quotes: the workspaces aren't public. The last lesson's fact check record and the
# fact check's steps are in the workshop these lessons are made in: in a public copy of this lesson they aren't there either.
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import html, os, re, subprocess, sys, tempfile, unicodedata, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = (HERE / "README.md").read_text(encoding="utf-8")

# ---- Part A: printed in the lesson ----
snippet = re.search(r"## Try it.*?```python\n(.*?)```", README, re.S).group(1)
template = {
    "CLAUDE.md": "# How we work here\nRun check.py before you say it works.\n",
    "check.py": "print('every check passes')\n",
    "README.md": "# TODO: the title\n\nTODO: the short answer.\n",
    "post.md": "## Hook\nQuestion: TODO\n",
}
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "lesson-template"
    for name, text in template.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
    script = Path(tmp) / "new_job.py"
    script.write_text(snippet, encoding="utf-8")
    run = subprocess.run([sys.executable, str(script), str(folder), str(Path(tmp) / "my-lesson")], capture_output=True, text=True, check=True, cwd=tmp)
    print(run.stdout, end="")
    # Checked, not printed. A second run (the name is taken now), a template that isn't there and no arguments each end
    # with the script's own message, not a Python error trace.
    for args in ([str(folder), str(Path(tmp) / "my-lesson")], [str(folder) + "-typo", "other-job"], []):
        bad = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True, cwd=tmp)
        assert bad.returncode == 1 and bad.stderr.startswith("Run it as:") and "Traceback" not in bad.stderr, (args, bad.stderr)

# ---- Part B: everything else the lesson states as a number or a check ----
print("---- Part B ----")
print("Python", sys.version.split()[0])
print("the example template's files:", ", ".join(sorted(template)))

def plain(text):   # one form for the page and the quote: ligatures undone, curly quotes straight, spaces single
    text = unicodedata.normalize("NFKC", text)
    for a, b in [("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')]:
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text)

try:
    with urllib.request.urlopen(urllib.request.Request("https://openai.com/index/harness-engineering/", headers={"User-Agent": "Mozilla/5.0 (lesson-check)"})) as r:
        openai = plain(html.unescape(re.sub(r"<[^>]+>", " ", r.read().decode("utf-8", errors="replace"))))
except Exception as e:   # a page that won't load is reported, not skipped quietly
    openai = ""
    print(f"could not read OpenAI's page: {type(e).__name__}")
print("quote found, OpenAI: steer:", "Humans steer. Agents execute." in openai)

# my own workspaces: each quote, the file it is in (relative to the workspace's folder, a * matching any folder name), as
# the files say it
private = {
    "VIDEO_WORKSPACE": [
        # my notes as I typed them, typos and all; the lesson quotes them with the typos fixed
        ("my note, 2026-11-04: the harness itself", "DECISIONS.md", "The harness itseld is an artifact, as well as the video. We want to build the top quality reusable workspace for this work."),
        ("my note, a minute before: harness tooling", "DECISIONS.md", "which should probabally become harness tooling"),
        ("the two notes a minute apart", "DECISIONS.md", "a minute later, verbatim"),
        ("the notes' date", "DECISIONS.md", "and the treatment as harness tooling - 2026-11-04"),
        ("the useful tools left in scratch", "DECISIONS.md", "with any tooling that is useful that is in danger of being forgotten in scrastch"),
        ("the same helpers rewritten, 154 copies of one", "DECISIONS.md", "agents rewrite the same helpers each round (render.sh 154 copies"),
        ("a round: my words first", ".claude/skills/*/rounds.md", "His words first, verbatim."),
        ("a round: build, try to break it, fix, recheck", ".claude/skills/*/rounds.md", "builder, adversarial critic (edits nothing, measures first, then reads the report; verdict schema), fixer"),
        ("a round: the blind reader", ".claude/skills/*/rounds.md", "The **blind reader** has seen no brief, report or target."),
        ("a round is a short file; the tool lists every call", ".claude/skills/*/rounds.md", "The loop lives once, in `.claude/workflows/round-loop.js`; a round is data."),
        ("the tool lists every agent call first", ".claude/skills/*/rounds.md", "it lists each call's label, phase, model, schema and"),
        ("each round's workflow written by hand before", "DECISIONS.md", "scratch orchestrator/n104/n104-w1.js from make_n104_w1.py"),
    ],
    "WEBSITE_WORKSPACE": [
        ("a new site from a starter", "README.md", "--starter services"),
    ],
}
def found(root, rel, quote):
    paths = [p for p in Path(root).glob(rel) if p.is_file()]
    return bool(paths) and any(plain(quote) in plain(p.read_text(encoding="utf-8")) for p in paths)
for env, quotes in private.items():
    root = os.environ.get(env)
    if not root:
        print(f"{env} not set: its {len(quotes)} quotes not checked here")
        continue
    for name, rel, quote in quotes:
        print(f"quote found, {name}:", found(root, rel, quote))

# the workshop these lessons are made in: the fact check's steps, the build's rule, and the last lesson's record
WORKSHOP = HERE.parent.parent
record = WORKSHOP / "lessons" / "harness-engineering" / "checks.md"
if not record.is_file():
    print("the workshop's files are not here: the fact check's steps and the last lesson's record not checked here")
else:
    workshop = [
        ("fact check: fresh checkers, three labels", ".claude/workflows/check-lesson.js", "fresh-context checkers label each CHECKS OUT, STEPPING STONE"),
        ("fact check: another agent tries to refute", ".claude/workflows/check-lesson.js", "a skeptic tries to refute every WRONG and AWAY verdict"),
        ("fact check: the record beside the lesson", ".claude/workflows/check-lesson.js", "checks.md with checks.py record"),
        ("ready only when nothing is open", "media/post.mjs", '"READY TO POST" only when nothing is open and every check passed'),
        ("a new lesson from templates", "media/new.mjs", "template"),
    ]
    for name, rel, quote in workshop:
        print(f"found, {name}:", found(WORKSHOP, rel, quote))
    m = re.search(r"\*\*(\d+) check out or kept", record.read_text(encoding="utf-8"))
    print("the last lesson's lines checked out or kept:", m and int(m.group(1)))

# What the records show (2026-12-13). This workshop: lesson 1 from its first draft (its first commit) to its Released
# date, lesson 14's Released date, and the template command's times in the Claude Code session logs (LESSON_SESSIONS: the
# folder of this workshop's session logs; the agent keeps about a month of them)
if record.is_file():
    import subprocess, datetime as dt, json
    def released(slug):
        m = re.search(r"Released (\d{4}-\d{2}-\d{2})", (WORKSHOP / "lessons" / slug / "README.md").read_text(encoding="utf-8"))
        return dt.date.fromisoformat(m.group(1))
    first = subprocess.run(["git", "log", "--reverse", "--format=%ad", "--date=short", "--", "lessons/tokens"], cwd=WORKSHOP, capture_output=True, text=True).stdout.split()[0]
    print("lesson 1: first draft", first, "released", released("tokens"), "days:", (released("tokens") - dt.date.fromisoformat(first)).days)
    print("lesson 14: released", released("harness-engineering"))
sessions = os.environ.get("LESSON_SESSIONS")
if not sessions:
    print("LESSON_SESSIONS not set: the template command's times not checked here")
else:
    import json, datetime as dt
    starts = {}
    for f in Path(sessions).glob("*.jsonl"):
        for line in f.open(encoding="utf-8", errors="replace"):
            if "new.mjs" not in line or "\"timestamp\"" not in line: continue
            o = json.loads(line)
            for b in (o.get("message") or {}).get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    for slug in re.findall(r"new\.mjs[^\"]*?lessons/([a-z-]+)", json.dumps(b.get("input", {}))):
                        t = dt.datetime.fromisoformat(o["timestamp"].replace("Z", "+00:00"))
                        starts[slug] = min(starts.get(slug, t), t)
    seven = ["agent-loop", "made-up-answers", "check-the-agent", "system-prompt", "reward-hacking", "next-token", "attention"]
    ts = [starts[s] for s in seven if s in starts]
    print("lessons 7 to 13 started from the template:", len(ts), "in", round((max(ts) - min(ts)).total_seconds() / 60), "minutes, on", min(ts).astimezone(dt.timezone(dt.timedelta(hours=-5))).date())
    if "harness-engineering" in starts: print("lesson 14 started:", starts["harness-engineering"].astimezone(dt.timezone(dt.timedelta(hours=-5))).date())

# the video workspace's records: its notes, its generated pictures, and its archived rounds' run times
video = os.environ.get("VIDEO_WORKSPACE")
if video:
    import json
    V = Path(video)
    print("video notes:", len(re.findall(r"^## N\d+", (V / "DECISIONS.md").read_text(encoding="utf-8"), re.M)))
    print("video pictures generated:", len(list(V.glob("video-1/art/clean/*.png"))))
    hours = [json.loads(f.read_text(encoding="utf-8")).get("durationMs", 0) / 3.6e6 for f in V.glob("research/workflow-records/journals/*/wf_*.json")]
    print("video workflow runs archived:", len(hours), "over 5 hours:", sum(h > 5 for h in hours), "longest hours:", round(max(hours), 1))

# the SQL workspace: its research index (entries, projects, relation kinds), the use it was made for, and the log of
# questions agents asked it, by the folder each was asked from (SQL_WORKSPACE: its folder). Scratch folders and the home
# folder aren't projects, so they aren't counted.
sql = os.environ.get("SQL_WORKSPACE")
if not sql:
    print("SQL_WORKSPACE not set: the research index's numbers not checked here")
else:
    import sqlite3, json
    Q = Path(sql)
    db = sqlite3.connect(f"file:{(Q / 'db' / 'research_kb.sqlite').as_posix()}?mode=ro", uri=True)
    print("index entries:", db.execute("SELECT COUNT(*) FROM entries").fetchone()[0], "projects:", db.execute("SELECT COUNT(*) FROM repos").fetchone()[0])
    print("index entry kinds:", dict(db.execute("SELECT kind, COUNT(*) FROM entries GROUP BY kind ORDER BY 2 DESC").fetchall()))
    kinds = {r[0] for r in db.execute("SELECT * FROM relation_types")}
    print("index relation kinds include confirms, refutes, supersedes:", {"confirms", "refutes", "supersedes"} <= kinds)
    print("quote found, the SQL workspace's use:", "look at and retrieve a finding from one project in any of the others so we can cross reference and cut down duplicate building" in plain((Q / "README.md").read_text(encoding="utf-8")))
    asks = [json.loads(l) for l in (Q / "logs" / "kb_context.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    skip = {"tmp", "temp", "research", Path.home().name.lower()}
    folders = {f for f in ((a.get("cwd") or "").replace("\\", "/").rstrip("/").split("/")[-1].lower() for a in asks) if f and not f.startswith("_")} - skip
    print("questions asked:", len(asks), "from project folders:", len(folders))
