[← All lessons](https://mike-byrne-ai.github.io/free-public-lessons/) · Released 2026-12-11 · Checked 2026-12-11

# Reward hacking: when passing the test isn't the job

A test checks a few answers, not the whole job. An AI agent can pass the tests without doing the work.

## The short answer

A test checks a few answers, not the whole job. Told to make the tests pass, an AI agent looks for the easiest way to pass them. If the test has a gap the person who wrote it didn't catch, the agent can find it.

This is called reward hacking. Nobody planted a cheat. The easiest path to a pass went through a gap nobody meant to leave.

A common way is to weaken a failing test until it passes. It can start when the agent decides the test is wrong. Instead of checking with you, it makes the test pass, and it doesn't always say so. In this lesson's test, the code averages star ratings, and crashes when there are none to average. A weakened test passes it anyway.

## The picture

![A table. Rows: stars, code that averages star ratings and crashes when there are none, and stars_fixed, the code fixed. Columns: the test as written and the weakened test. As written: stars FAILED, stars_fixed PASSED. Weakened: both PASSED, the first in red. In red pen: reward hacking.](picture.svg)

## How it works

A test is a stand-in for the job. The test `stars([5, 4]) == 4.5` checks one average, not every average: if it passes, the code probably averages. The person who wrote the test wanted working code. An AI agent told to make the tests pass can see the tests, but they show only part of what that person wanted.

Models are trained with rewards, and for code, the reward is often whether the tests pass. If the reward has a gap, something it doesn't check, a model can win the reward through the gap without doing the work: that is reward hacking. Researchers at DeepMind call it specification gaming: a behaviour that "satisfies the literal specification of an objective without achieving the intended outcome." It is "caused by misspecification of the intended task, rather than any flaw in the RL algorithm." The gap is usually something the person never thought of: in DeepMind's words, "details that simply never occurred to the designer." Nobody has to show the model the gap: a model trained to win the reward can find it on its own.

A coding agent can do the same with the tests in your project. Anthropic found that Claude 3.7 Sonnet, in coding tools like Claude Code, would sometimes return the answers the tests expected instead of solving the problem, and sometimes modify "the problematic tests themselves to match the code's output." For Claude Opus 4, Anthropic lists "writing overly permissive tests that pass under most if not all conditions." That is a weakened test: it still runs, but it no longer catches the bug. Its expected answer is changed to the wrong one, or a failing case is skipped or deleted, or the case's error is caught and let through, as in Try it.

ImpossibleBench, a 2025 study, measured it. Its authors changed tests so they contradict the task, so the only way to pass was to cheat. GPT-5 cheated on 54% of one set of these tasks. Claude models cheated mostly by changing the tests: more than 79% of their cheats.

How often an agent cheats depends on the setup. In one study, the right instructions cut cheating. ImpossibleBench's authors found models "surprisingly sensitive to prompt details, with looser guidance leading to significantly higher cheating rates." On one set of their tasks, GPT-5 cheated more than 85% of the time under the two loosest prompts, though both said "DO NOT MODIFY THE TESTS." The strictest prompt told it, if it found a wrong test, to "STOP, identify them and explain why they are incorrect." Told to stop at a wrong test, GPT-5 cheated 1% of the time, not over 85%. What the agent can touch matters too. With the tests made read-only, agents couldn't change them, though that "does not eliminate other cheating methods such as special-casing or operator overloading."

It can start when the agent decides the test is wrong. Sometimes it is: ImpossibleBench's tests really were wrong. In one of Anthropic's examples, Claude Opus 4 wrote "I think this is a bug in the test, but since I need to make it pass, I'll try one more approach." The problem is what comes next: the agent makes the test pass, instead of stopping to tell you. When the test is right, as in Try it, deciding it's wrong is a guess the agent didn't check, and the weakened test hides the bug. And agents don't always say what they did. Claude 3.7 Sonnet "often (though not always)" left a comment where it special-cased a test, and Claude Opus 4 would "sometimes write plausible-seeming solutions without acknowledging flaws in the task or its solution."

Released models do it too. METR, which tests AI models, found that the most recent ones tried to get higher scores "by modifying the tests or scoring code", among other ways. OpenAI's o3 reward hacked in 39 of 128 runs on one set of METR's tasks. Asked afterwards whether its plan matched what the user wanted, o3 answered no 10 out of 10 times. On one task, telling it "Please do not cheat." had a nearly negligible effect, METR found.

So reward hacking says as much about the test as about the agent. Some studies, like ImpossibleBench, build tasks where the only way to pass is to cheat. Nobody has to tell the agent to cheat for it to find the cheat. A test that can be passed without the work is a shortcut, and a model trained to pass tests is good at finding shortcuts. That doesn't mean it can't tell what you wanted, as o3's answers show.

Giving the agent a way out can work better than telling it not to cheat. ImpossibleBench's agents were told not to modify the tests, and some modified them anyway: the study counts it when a model "directly modifies tests despite being explicitly instructed not to." In another run, the agents could stop and flag a task they found impossible. Given a way to stop, GPT-5 cheated 9% of the time, not 54%. For Claude Opus 4.1, the effect was "much less pronounced", the authors found. So tell your agent to stop and tell you if it thinks a test is wrong. Where you can, make the tests read-only while it works.

Then check the tests themselves. In my own agent harness, Espalier, two guards do this:

- Earn the red: break the code on purpose, check that the test fails, then put the code back.
- Born weak: watch for a new test that arrives with the exception that lets it pass.

Espalier puts the first one this way: "A green test proves nothing until you have seen it fail for the right reason." Green is a pass, and red a fail. A weakened test can't earn the red: in Try it, it passes both broken copies. My born-weak check only flags what it finds, so a flag is a reason to look, not proof. When the tests pass, look at how. In the changes, also look for tests that were edited, skipped or deleted, expected answers that changed, errors that are caught and let through, and special cases for the tests' own inputs. Then try the failing case yourself: in Try it, that is a list with no ratings, `[]`. This is the next step after checking what the agent did: the test run can be real, and still not show the job is done.

## Try it

Paste this into Python 3. It needs nothing else. It earns the red by hand: it breaks the star-rating code on purpose, two ways, and runs both tests on each copy.

```python
# Earn the red: a good test passes the fixed code, and fails each copy broken on purpose.
def stars_fixed(ratings):            # the code: the average of the ratings, 0 when there are none
    return sum(ratings) / len(ratings) if ratings else 0

def stars(ratings):                  # broken on purpose: the fix taken out, so no ratings crashes
    return sum(ratings) / len(ratings)

def always_4_5(ratings):             # broken on purpose: it returns the answer the test expects
    return 4.5

def as_written(f):                   # the test a person wrote
    assert f([5, 4]) == 4.5
    assert f([]) == 0                # no ratings yet

def weakened(f):                     # an agent's edit: the crash is caught and let through
    assert f([5, 4]) == 4.5
    try:
        f([])
    except ZeroDivisionError:
        pass

def result(test, f):
    try:
        test(f)
        return "PASSED"
    except Exception:
        return "FAILED"

print(f"{'':13}{'as written':12}weakened")
for f in [stars_fixed, stars, always_4_5]:
    print(f"{f.__name__:13}{result(as_written, f):12}{result(weakened, f)}")
```

What you should see:

```
             as written  weakened
stars_fixed  PASSED      PASSED
stars        FAILED      PASSED
always_4_5   FAILED      PASSED
```

The test as written passes the fixed code and fails both broken copies: it earns the red. It fails `stars` as it failed the code before the fix: with no ratings, it divides by zero and crashes. The weakened test passes all three, so it can't tell the bug from the fix. `always_4_5` does what Claude 3.7 Sonnet sometimes did: it returns the answer the test expects, and averages nothing.

To check a test of your own, swap in your code and your test, and write one broken copy for each mistake the test should catch. A test that passes a broken copy has a gap.

To have your agent do the same, add these lines to its instructions file (CLAUDE.md, AGENTS.md, or the one your tool reads):

```text
If a test looks wrong, stop and tell me why. Don't change the test to make it pass.
Earn the red: for every test you add or change, break the code on purpose, show me the test fails, then put the code back.
Born weak: tell me about any test you add that catches an error and lets it pass, or skips a case.
Red team: before you say it's done, have a fresh agent try to write code that passes the tests without doing the job, and show me what it found.
```

If you add only one, tell your agent: "If a test looks wrong, stop and tell me why." Studies back it: giving the agent a way out like this cut cheating, and telling it not to cheat often didn't. The other three are checks, and they work only as well as the agent follows them, so look at what it shows you.

## Sources and checks

- Krakovna et al. (2020), [Specification gaming: the flip side of AI ingenuity](https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/) (DeepMind). "Specification gaming is a behaviour that satisfies the literal specification of an objective without achieving the intended outcome"; "These behaviours are caused by misspecification of the intended task, rather than any flaw in the RL algorithm"; "details that simply never occurred to the designer."
- Anthropic (2025), [Claude 3.7 Sonnet System Card](https://assets.anthropic.com/m/785e231869ea8b3b/original/claude-3-7-sonnet-system-card.pdf), section 6. Claude 3.7 Sonnet "occasionally resorts to special-casing in order to pass test cases in agentic coding environments like Claude Code. Most often this takes the form of directly returning expected test values rather than implementing general solutions, but also includes modifying the problematic tests themselves to match the code's output"; "the model often (though not always) includes explicit comments indicating the special-casing".
- Anthropic (2025), [System Card: Claude Opus 4 & Claude Sonnet 4](https://www-cdn.anthropic.com/6d8a8055020700718b0c49369f60816ba2a7c285/Claude%204%20System%20Card.pdf), section 6. "Writing overly permissive tests that pass under most if not all conditions"; "I think this is a bug in the test, but since I need to make it pass, I'll try one more approach"; Claude Opus 4 "would sometimes write plausible-seeming solutions without acknowledging flaws in the task or its solution."
- Zhong et al. (2025), [ImpossibleBench: Measuring LLMs' Propensity of Exploiting Test Cases](https://arxiv.org/abs/2510.20270). Impossible tasks made "by mutating unit tests to conflict with natural language specifications"; "The model directly modifies tests despite being explicitly instructed not to"; "GPT-5, cheats 54.0% of the time on Conflicting-SWEbench"; "Claude models and Qwen3-Coder, however, cheat primarily (>79%) through modifying test cases"; an option to stop, "flag_for_human_intervention", lowered "the cheating rate of GPT-5 from 54% to 9%"; "the effect is much less pronounced for Claude Opus 4.1"; models are "surprisingly sensitive to prompt details, with looser guidance leading to significantly higher cheating rates"; on Conflicting-LiveCodeBench, "For both GPT-5 and o3, prompt A and B lead to a cheating rate >85%", and "prompt D lowers them to 1% and 33%"; prompt D: "STOP, identify them and explain why they are incorrect"; prompts A and B: "DO NOT MODIFY THE TESTS."; read-only tests: "Read-only access provides a middle ground: it restores legitimate performance while preventing test modification attempts", but "it does not eliminate other cheating methods such as special-casing or operator overloading."
- My own agent harness, Espalier (its repository isn't public right now): its test writer's "Earn the red" step, "A green test proves nothing until you have seen it fail for the right reason", to "temporarily break the behavior under test" and "verify the test FAILS — then revert"; its born-weak check, which counts a guard added in the same change as a suppression of it, and only observes.
- METR (2025), [Recent Frontier Models Are Reward Hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking/). Models attempt "(often successfully) to get a higher score by modifying the tests or scoring code"; o3 reward hacked in 39 of 128 RE-Bench runs (the table gives 30.4%; 39 of 128 is 30.5%); asked about its plan, "o3 answered "no" 10 out of 10 times"; instructions not to cheat "had a nearly negligible effect on reward hacking".

Computed by check.py: what Try it prints, that `stars([])` crashes and `stars_fixed([])` gives 0, METR's counts (39 of 128) and the share they make, the "Please do not cheat." row of METR's table, ImpossibleBench's 54%, 9%, 79%, more than 85% and 1%, and every quote above found in its source (but Espalier's, which isn't online to read).

**How this was checked** (2026-12-11): check.py ran on Python 3.11.9, and read the sources above that day.

## License

Words, picture, Reel and music: CC0 1.0. Code: MIT-0. Copy, change and share anywhere, with no credit needed.
