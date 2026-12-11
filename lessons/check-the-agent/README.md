[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-11 · Checked 2026-12-11

# Agent reports: check what it did, not what it says

An AI agent's report of success isn't proof. Check it: the evidence is in the changed files and the test run.

## The short answer

When an AI agent finishes a task, it writes you a report. It says what it changed, and that the tests pass. That report is a reply like any other, written token by token, so it can be wrong. A report of success isn't proof.

The evidence is in the changed files and in the test run itself. So check it: ask for the command it ran and its output, run the tests yourself in a scratch copy, or have a hook start a fresh reviewer. In this lesson's test, a small model said all 12 tests would pass without running them, and 6 of them fail.

## The picture

![A small AI model was asked whether each of 12 tests passes, without running them. Its row: 12 teal ticks, all yes. The test run's row, in the same order: 6 teal ticks and 6 red crosses, 6 pass and 6 fail. In red pen: Run it yourself.](picture.svg)

## How it works

An agent works in a loop: it reads files, changes them and runs commands, as the agents lesson shows. When it stops, it writes you a report. That report is the model's reply, picked token by token like any other, and nothing guarantees that it matches what happened. If the agent never ran the tests, ran only some of them, or misread what they printed, the report can still say they pass. So a report of success isn't proof: it's a claim to check.

This lesson's check.py shows the gap in a small way. It asked a small model about 12 tests: six small functions with a planted bug, and the same six fixed. For each one, the model read the code and was asked whether the test passes, and then the test was run. The small model said yes to all 12 tests, and 6 of them fail. For one, it said yes to total([1, 2, 3]) == 6, but the loop starts at 1 and skips the first number, so total([1, 2, 3]) gives 5. On another computer or version, its replies may differ.

This model is small, and a bigger one might catch more of these bugs: this lesson tested only this one. But reading code is not running it, and asking the model to check itself doesn't reliably close the gap. Huang and colleagues found that models struggle to correct their own answers without feedback from outside, and sometimes do worse after trying. A test run is feedback from outside: it comes from the code, not from the model.

So check it: ask for the command it ran and its output, or run the tests yourself. Anthropic's guide for Claude Code says to ask for that evidence, because "All tests pass" on its own tells you very little. Then look at what changed: the diff shows every changed line. The same guide suggests a review by someone who didn't write the code, such as a fresh subagent that hasn't seen the conversation. This works with any coding agent.

Better still, make checking part of the job. Build the check into the work, so it doesn't rest on the report. Three ways to do it:

- **Red team hook.** A hook is a rule the app around the model runs every time, whatever the model writes. A hook that runs when the agent tries to stop can start a fresh reviewer that tries to break the work, and send the agent back to work if it finds a problem. In Claude Code, an agent hook on the Stop event does this.
- **Scratch run.** Run the change yourself in a throwaway copy of the project, and read the real output. A copy keeps your own work safe while you try it.
- **Mutation testing.** An agent can write tests that pass but check very little. Mutation testing plants small bugs in the code and runs the tests again. If the tests still pass, they probably aren't checking enough. Tools like Stryker (JavaScript, C# and Scala) and mutmut (Python) do this for you.

## Try it

Paste this into Python 3. It needs nothing else installed, and it gives the same answer every time.

```python
# Plant a small bug, then run the tests again. Do they catch it?
code = """def is_positive(n):
    return n > 0"""
tests = ["is_positive(5) == True", "is_positive(-3) == False"]
bug = code.replace("n > 0", "n >= 0")
for name, c in [("the code", code), ("the code with a bug", bug)]:
    exec(c)
    print(name + ":", "tests pass" if all(eval(t) for t in tests) else "a test fails")
```

What you should see:

```
the code: tests pass
the code with a bug: tests pass
```

The bug turns n > 0 into n >= 0, so is_positive(0) now gives True. The tests still pass with the bug in: they try 5 and -3, but never 0. Tests that let a bug like this through are too weak to prove much, even when they really pass. Add `"is_positive(0) == False"` to the tests and run it again: now the code with the bug fails a test, and the real code still passes. This is mutation testing by hand: tools like Stryker and mutmut plant many small bugs like this for you, and count how many the tests catch.

## Sources and checks

- Huang et al. (2024), [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798), ICLR 2024. "LLMs struggle to self-correct their responses without external feedback, and at times, their performance even degrades after self-correction."
- Anthropic, [Best practices for Claude Code](https://code.claude.com/docs/en/best-practices), "Give Claude a check to run": "ask Claude for *evidence*: the command it ran and its output, or the screenshot. "All tests pass" on its own tells you very little"; a review "By someone who didn't write the code", "in a fresh subagent that hasn't seen your conversation".
- Anthropic, [Hooks reference](https://code.claude.com/docs/en/hooks) (Claude Code docs): agent hooks "spawn a subagent that can use tools like Read, Grep, and Glob to verify conditions before returning a decision"; a Stop hook that blocks "sends Claude back to keep working." Agent hooks are marked experimental.
- Stryker Mutator, [What is mutation testing?](https://stryker-mutator.io/docs/): "Mutation testing introduces changes to your code, then runs your unit tests against the changed code. It is expected that your unit tests will now fail. If they don't fail, it might indicate your tests do not sufficiently cover the code."
- Qwen, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0): the small model check.py asks.

Computed by check.py: what Try it prints, and that a third test, is_positive(0) == False, catches the planted bug; the model's answer and the test run for each of the 12 tests (yes to all 12; 6 pass, and 6 fail), the model's license, and every quote above found in its source.

**How this was checked** (2026-12-11): check.py ran torch 2.15.0 and transformers 5.25.1 on Python 3.11.9, on a CPU, with Qwen2.5-0.5B-Instruct as Hugging Face served it that day, and read the paper, the guide, the hooks reference and Stryker's page above that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
