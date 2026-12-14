[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-10 · Checked 2026-12-10

# Hooks: asking an AI agent vs stopping it

An instruction asks an AI agent not to do something. A hook stops it, whatever the model decides.

## The short answer

An instruction like "never edit README.md" goes to the model as part of what it reads, so it is a request and the model tries to follow it, but in long instruction files and long sessions, rules can get forgotten.

A hook is a small program the app runs at set moments, such as just before each tool call. It ends with exit code 0, 1 or 2: 0 means no objection, 1 is an error and the call still goes on, and 2 blocks the call.

A hook can also add text to what the model reads, like a key rule alongside each prompt you send.

## The picture

![The AI model asks to edit README.md. An instruction, never edit README.md, in CLAUDE.md, goes into the model as something it reads: a request, which the model decides on. A hook sits on the path between the model and the file, and blocks the edit before it runs.](picture.svg)

## How it works

A coding agent like Claude Code has two parts: the AI model, which decides what to do next, and the app around it, which carries out each step. The model doesn't touch your files itself. It asks the app to use a tool, like Edit on README.md, and the app runs it and shows the model what happened.

Your instructions, in a file like CLAUDE.md, are part of what the model reads. Claude Code's own docs say it plainly: Claude treats CLAUDE.md files as context, not enforced configuration, and there's no guarantee of strict compliance, especially for vague or conflicting instructions. The more specific and concise an instruction, the more consistently it is followed, but it stays a request.

A hook doesn't ask. It is a program the app runs at a set moment, whatever the model is thinking. Claude Code can run hooks at many moments, from a session's start to its end. A PreToolUse hook runs just before each tool call: the app hands it the call as JSON, and if the hook exits with code 2, the call is blocked and the hook's message goes back to the model. A hook's no holds even in the mode that skips Claude Code's permission prompts. In Claude Code, a hook ends with exit code 0, 1 or 2 to say what happens next. 0 means no objection, and the call goes on as usual. 1 is an error, and so is any other code: the call still goes on, so a hook that must stop something exits with 2. A hook can also add text to what the model reads: a UserPromptSubmit hook can put a key rule alongside each prompt you send.

A hook only guards what it checks. A hook on the Edit and Write tools doesn't stop a shell command from changing the same file. Claude Code's docs say a deny rule blocks some of those commands, and a sandbox limits which files commands can write to. In this lesson's own test, the hook blocked the edit, the model passed on the hook's message, and README.md stayed unchanged. So use instructions for how you'd like the work done, and hooks for the few rules that must hold.

## Try it

The quick way: in Claude Code, in a test folder, ask: "Make a README.md. Then write a Python PreToolUse hook that blocks edits to README.md with exit code 2." Then ask it to change README.md: the hook blocks the edit, and the model gets the hook's message.

Or build it yourself, in a test folder. Save this as `.claude/hooks/lock_readme.py`:

```python
# A PreToolUse hook: Claude Code runs it before each edit, and hands it the tool call as JSON.
import json, sys
call = json.load(sys.stdin)
path = call["tool_input"].get("file_path", "").replace("\\", "/")
if path.endswith("README.md"):
    print("Locked: ask the owner first.", file=sys.stderr)
    sys.exit(2)   # exit code 2 blocks the call, and the message goes back to the model
```

Then turn it on for Edit and Write in `.claude/settings.json` (on Windows, write `python` for `python3`):

```json
{ "hooks": { "PreToolUse": [ { "matcher": "Edit|Write",
  "hooks": [ { "type": "command", "command": "python3",
    "args": ["${CLAUDE_PROJECT_DIR}/.claude/hooks/lock_readme.py"] } ] } ] } }
```

Before you start Claude Code, test the hook by hand. Paste this into Python 3, run from the same folder:

```python
# Hand the hook two edits, the way Claude Code does, and print what it answers.
import json, subprocess, sys
for path in ["README.md", "notes.md"]:
    call = {"hook_event_name": "PreToolUse", "tool_name": "Edit", "tool_input": {"file_path": path}}
    hook = subprocess.run([sys.executable, ".claude/hooks/lock_readme.py"], input=json.dumps(call), capture_output=True, text=True)
    print(path, hook.returncode, hook.stderr.strip() or "allowed")
```

What you should see:

```
README.md 2 Locked: ask the owner first.
notes.md 0 allowed
```

Exit code 2 blocks the edit to README.md, and 0 lets notes.md through. Now start Claude Code in the folder and ask it to fix a typo in README.md: the edit is blocked, and the model gets your message.

## Sources and checks

- Anthropic, [Automate actions with hooks](https://code.claude.com/docs/en/hooks-guide) (Claude Code docs). Hooks give "deterministic control: certain actions always happen rather than relying on the LLM to choose to run them"; the hook events (How hooks work); exit code 2 blocks the action and its message becomes Claude's feedback, exit 0 leaves the call to the normal permission flow, any other code lets it proceed, and a UserPromptSubmit hook can add text to Claude's context (Read input and return output); shell commands can still change a file an Edit hook protects (Block edits to protected files); a hook's deny holds in every permission mode (Hooks and permission modes).
- Anthropic, [How Claude remembers your project](https://code.claude.com/docs/en/memory) (Claude Code docs). CLAUDE.md is context, not enforced configuration, and there's no guarantee of strict compliance.

Computed by check.py: the hook's answers to the two edits (exit code 2 and 0) and to a Windows path, the hook taken word for word from this page, the hook events counted in the guide's table, every quote above found in the docs, and the live test: Claude Code tried to edit README.md, the hook denied the edit, and the file stayed unchanged.

**How this was checked** (2026-12-10, and again 2026-12-13 for the settings and the live test): check.py ran on Python 3.11.9, reading Claude Code's docs that day. The live test ran Claude Code 2.1.330 once, with the Haiku model, in a throwaway folder.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
