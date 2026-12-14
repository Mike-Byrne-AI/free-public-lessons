# check.py for the lesson "Harness engineering: the setup around an AI agent".
# Part A runs the snippet printed in the lesson (read from README.md's Try it, so the two can't drift apart) on a small
# example project that it builds in a temporary folder: an instructions file, two skills, one agent, one hook, a linter
# config and no handoff or memory. It needs only Python 3.
# Part B checks every other number and quote the lesson states (it needs the internet: it reads the sources).
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import datetime, html, json, os, re, subprocess, sys, tempfile, unicodedata, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = (HERE / "README.md").read_text(encoding="utf-8")

# ---- Part A: printed in the lesson ----
snippet = re.search(r"## Try it.*?```python\n(.*?)```", README, re.S).group(1)
example = {
    "CLAUDE.md": "# How we work here\nRun the tests before you say it works.\n",
    ".claude/skills/release-notes/SKILL.md": "---\nname: release-notes\ndescription: Write the release notes.\n---\n",
    ".claude/skills/fix-tests/SKILL.md": "---\nname: fix-tests\ndescription: Fix a failing test.\n---\n",
    ".claude/agents/reviewer.md": "---\nname: reviewer\ndescription: Review a change with fresh eyes.\n---\n",
    ".claude/settings.json": json.dumps({"hooks": {"PreToolUse": [{"matcher": "Edit|Write", "hooks": [
        {"type": "command", "command": "python .claude/hooks/lock_readme.py"}]}]}}),
    "ruff.toml": "line-length = 100\n",
    "app.py": "print('hello')\n",
}
with tempfile.TemporaryDirectory() as tmp:
    project = Path(tmp) / "my-project"
    for name, text in example.items():
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text(text, encoding="utf-8")
    script = Path(tmp) / "harness_check.py"
    script.write_text(snippet, encoding="utf-8")
    run = subprocess.run([sys.executable, str(script), str(project)], capture_output=True, text=True, check=True)
    print(run.stdout, end="")
    # Checked, not printed. A settings file that starts with a byte-order mark and holds a curly quote is read with
    # Python's own default encoding (on Windows that isn't UTF-8; this computer's two UTF-8 settings are taken out).
    # And a folder that isn't there gets a plain message, not "0 of 6 parts".
    plain = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    (project / ".claude" / "settings.json").write_bytes(b"\xef\xbb\xbf" + json.dumps({"hooks": {}, "note": chr(8221)}, ensure_ascii=False).encode("utf-8"))
    marked = subprocess.run([sys.executable, str(script), str(project)], capture_output=True, text=True, env=plain)
    assert marked.returncode == 0 and "4 of 6 parts" in marked.stdout, marked.stderr
    typo = subprocess.run([sys.executable, str(script), str(project) + "-typo"], capture_output=True, text=True, env=plain)
    assert typo.returncode == 1 and typo.stderr.strip().endswith("is not a folder."), typo.stderr

# ---- Part B: everything else the lesson states as a number or a check ----
print("---- Part B ----")
print("Python", sys.version.split()[0])
print("the example project's files:", ", ".join(sorted(example)))
days = (datetime.date(2026, 2, 11) - datetime.date(2026, 2, 5)).days
print(f"Hashimoto 2026-02-05 to OpenAI 2026-02-11: {days} days")

def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (lesson-check)"})) as r:
        return r.read()
def plain(text):   # one form for the page and the quote: ligatures undone, curly quotes straight, spaces single
    text = unicodedata.normalize("NFKC", text)
    for a, b in [("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')]:
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text)
def text_of(url):
    page = fetch(url).decode("utf-8", errors="replace")
    return plain(html.unescape(re.sub(r"<[^>]+>", " ", page)))

pages = {
    "hashimoto": "https://mitchellh.com/writing/my-ai-adoption-journey",
    "openai": "https://openai.com/index/harness-engineering/",
    "anthropic": "https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents",
    "hooks": "https://code.claude.com/docs/en/hooks",
    "hooks guide": "https://code.claude.com/docs/en/hooks-guide",
    "skills": "https://code.claude.com/docs/en/skills",
    "subagents": "https://code.claude.com/docs/en/sub-agents",
    "mine": "https://michaelbyrne.dev/notes/vibe-coder-to-engineer/",
    "espalier page": "https://michaelbyrne.dev/projects/espalier-harness/",
}
text = {}
for name, url in pages.items():
    try:
        text[name] = text_of(url)
    except Exception as e:   # a page that won't load is reported, not skipped quietly
        text[name] = ""
        print(f"could not read {name} ({url}): {type(e).__name__}")

quotes = {
    "Hashimoto: the name": ("hashimoto", "I've grown to calling this \"harness engineering.\""),
    "Hashimoto: the idea": ("hashimoto", "anytime you find an agent makes a mistake, you take the time to engineer a solution such that the agent never makes that mistake again"),
    "Hashimoto: the date": ("hashimoto", "February 5, 2026"),
    "OpenAI: the title": ("openai", "Harness engineering: leveraging Codex in an agent-first world"),
    "OpenAI: steer": ("openai", "Humans steer. Agents execute."),
    "OpenAI: table of contents": ("openai", "we treat it as the table of contents"),
    "OpenAI: linters": ("openai", "we enforce these rules with custom linters and structural tests"),
    "Anthropic: no memory": ("anthropic", "each new session begins with no memory of what came before"),
    "Anthropic: git history": ("anthropic", "alongside the git history"),
    "Hooks: adds context": ("hooks", "Claude Code adds plain-text stdout as context that Claude can see and act on."),
    "Hooks guide: deterministic": ("hooks guide", "deterministic control: certain actions always happen rather than relying on the LLM to choose to run them."),
    "Skills: when relevant": ("skills", "Claude uses skills when relevant, or you can invoke one directly with /skill-name"),
    "Subagents: own context": ("subagents", "Each subagent runs in its own context window with a custom system prompt"),
    "Mine: the hook": ("mine", "You write it once and the system enforces it from then on, without being asked and without being remembered."),
    "Mine: documents": ("mine", "All of these \"AI tools\" are documents with specific formatting, in a specific place."),
    "Mine: tooling": ("mine", "The writing became the tooling."),
    "Espalier page: the ledger": ("espalier page", "Known forward work lives in a ledger."),
    "Espalier page: counts": ("espalier page", "The headline counts are generated from the rows and checked by a test, so nobody can type them into agreement."),
}
for name, (page, quote) in quotes.items():
    print("quote found,", name + ":", plain(quote) in text[page])
