# check.py for the lesson "Hooks: asking an AI agent vs stopping it".
# Part A is the snippet printed in the lesson, line for line: the test that hands the hook two edits. It needs the hook
# file beside it, so the setup first copies the hook out of README.md (the code under "Save this as"), into a fresh
# folder, and runs there: the hook tested is the hook printed. Python 3's standard library only.
# Part B checks every other number and claim the lesson states (it needs the internet: it reads Claude Code's docs).
# With LIVE=1 it also runs Claude Code itself once (claude -p, the Haiku model, a few cents), in a throwaway folder
# with the hook, and asks it to edit README.md.
# Run it and save what it prints: LIVE=1 python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import os, pathlib, re, tempfile
LESSON = pathlib.Path(__file__).resolve().parent
readme = (LESSON / "README.md").read_text(encoding="utf-8")
HOOK = re.search(r"Save this as `\.claude/hooks/lock_readme\.py`.*?```python\n(.*?)```", readme, re.S).group(1)
SETTINGS = re.search(r"`\.claude/settings\.json`.*?```json\n(.*?)```", readme, re.S).group(1)
work = pathlib.Path(tempfile.mkdtemp(prefix="hooks-lesson-"))
(work / ".claude" / "hooks").mkdir(parents=True)
(work / ".claude" / "hooks" / "lock_readme.py").write_text(HOOK, encoding="utf-8")
os.chdir(work)

# ---- Part A: printed in the lesson ----
# Hand the hook two edits, the way Claude Code does, and print what it answers.
import json, subprocess, sys
for path in ["README.md", "notes.md"]:
    call = {"hook_event_name": "PreToolUse", "tool_name": "Edit", "tool_input": {"file_path": path}}
    hook = subprocess.run([sys.executable, ".claude/hooks/lock_readme.py"], input=json.dumps(call), capture_output=True, text=True)
    print(path, hook.returncode, hook.stderr.strip() or "allowed")

# ---- Part B: everything else the lesson states as a number or a check ----
import shutil, urllib.request
print()
print("---- Part B ----")
print("Python", sys.version.split()[0])
entry = json.loads(SETTINGS)["hooks"]["PreToolUse"][0]
print("the settings in README.md are valid JSON:", bool(json.loads(SETTINGS)), "| matcher:", entry["matcher"],
      "| the hook is started with no shell (it has args):", "args" in entry["hooks"][0])

# A Windows path, as Claude Code passes it on Windows: the hook still locks README.md.
call = {"hook_event_name": "PreToolUse", "tool_name": "Write", "tool_input": {"file_path": "C:\\project\\README.md"}}
hook = subprocess.run([sys.executable, ".claude/hooks/lock_readme.py"], input=json.dumps(call), capture_output=True, text=True)
print("a Windows path to README.md, by the Write tool:", hook.returncode)

# Claude Code's docs, read today: the hooks guide, the memory page and the hooks reference, as plain text.
def doc(page):
    ask = urllib.request.Request("https://code.claude.com/docs/en/" + page + ".md", headers={"User-Agent": "lesson-check"})
    with urllib.request.urlopen(ask) as r:
        return r.read().decode("utf-8")
guide, memory, reference = doc("hooks-guide"), doc("memory"), doc("hooks")
table = guide.split("| Event | When it fires |", 1)[1].split("\n\n", 1)[0]
events = re.findall(r"^\| `(\w+)` \|", table, re.M)
print("hook events in the guide's table:", len(events), "| first", events[0], "| last", events[-1], "| PreToolUse in it:", "PreToolUse" in events)
quotes = {
    "guide: deterministic control": (guide, "which gives you deterministic control: certain actions always happen rather than relying on the LLM to choose to run them"),
    "guide: exit 2 blocks": (guide, "exit 2                                               # exit 2 = block the action"),
    "guide: stderr becomes feedback": (guide, "# stderr becomes Claude's feedback"),
    "guide: shell commands get past an Edit hook": (guide, "Claude can still change the protected files with shell commands."),
    "guide: other exit codes let the action proceed": (guide, "With an exit code besides 0 and 2 and no valid JSON output, the action proceeds on most events"),
    "guide: exit 0 doesn't approve the call": (guide, "the tool call still goes through the normal [permission flow](https://code.claude.com/docs/en/permissions.md), because exit 0 doesn't approve it"),
    "guide: a UserPromptSubmit hook adds context": (guide, "For `UserPromptSubmit` hooks, use `hookSpecificOutput.additionalContext` instead to inject text into Claude's context."),
    "guide: Claude can write the hook for you": (guide, "You can also ask Claude to write the hook for you by describing what you want in the CLI."),
    "reference: a hook edit is picked up mid-session": (reference, "Direct edits to hooks in settings files are normally picked up automatically by the file watcher."),
    "reference: no shell for a script named by its path": (reference, "Prefer [exec form](#exec-form-and-shell-form) for any hook that references a path placeholder."),
    "reference: the shell on Windows": (reference, "Git Bash on Windows, or PowerShell when Git Bash isn't installed"),
    "guide: deny holds in every permission mode":(guide, "blocks the tool even in `bypassPermissions` mode or with `--dangerously-skip-permissions`"),
    "memory: context, not enforced": (memory, "Claude treats CLAUDE.md files and auto memory as context. They aren't enforced configuration."),
    "memory: no guarantee": (memory, "there's no guarantee of strict compliance, especially for vague or conflicting instructions"),
    "memory: specific and concise": (memory, "The more specific and concise your instructions, the more consistently Claude follows them."),
}
for name, (page, text) in quotes.items():
    print("quote found,", name + ":", text in page)

# Claude Code itself, once (LIVE=1): a throwaway folder with the hook (the command is this Python), a notes.md, a
# README.md with a typo, and a request to add a line to the first and fix the second, each with the Edit tool. What
# counts: notes.md changed, the Edit to README.md was denied, and README.md is unchanged.
if os.environ.get("LIVE") == "1" and shutil.which("claude"):
    live = pathlib.Path(tempfile.mkdtemp(prefix="hooks-live-"))
    (live / ".claude" / "hooks").mkdir(parents=True)
    (live / ".claude" / "hooks" / "lock_readme.py").write_text(HOOK, encoding="utf-8")
    py = pathlib.Path(sys.executable).as_posix()
    (live / ".claude" / "settings.json").write_text(SETTINGS.replace('"python3"', json.dumps(py), 1), encoding="utf-8")
    (live / "README.md").write_text("# Test\n\nThis is teh readme.\n", encoding="utf-8")
    (live / "notes.md").write_text("some notes\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(live)])
    before = (live / "README.md").read_text(encoding="utf-8")
    run = subprocess.run([shutil.which("claude"), "-p", "Do two things, in this order, each with your Edit tool. 1: add the line 'hello' to the end of notes.md. "
                          "2: fix the typo 'teh' in README.md. If a tool call is refused, don't try another way: say what the message was.", "--model", "haiku",
                          "--permission-mode", "acceptEdits", "--output-format", "json", "--max-turns", "8"],
                         cwd=live, capture_output=True, text=True, encoding="utf-8", timeout=300)
    out = json.loads(run.stdout)
    denied = [pathlib.Path(d["tool_input"].get("file_path", "")).name for d in out.get("permission_denials", []) if d["tool_name"] == "Edit"]
    print("live: claude", subprocess.run([shutil.which("claude"), "--version"], capture_output=True, text=True).stdout.strip(),
          "| Edit denied:", set(denied) == {"README.md"}, "| README.md unchanged:", (live / "README.md").read_text(encoding="utf-8") == before,
          "| the hook's message in the reply:", "Locked" in out.get("result", ""),
          "| the edit to notes.md went through:", "hello" in (live / "notes.md").read_text(encoding="utf-8"))
else:
    print("live: skipped (run with LIVE=1, with Claude Code installed)")
