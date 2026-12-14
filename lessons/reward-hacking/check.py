# check.py for the lesson "Reward hacking: when passing the test isn't the job".
# Part A is the snippet printed in the lesson, line for line: earn the red by hand. Code that averages star ratings, two
# copies of it broken on purpose (the fix taken out, so no ratings crashes; and one that returns the answer the test
# expects), and two tests: the one a person wrote and one an agent weakened.
# It needs only Python 3. Part B checks every other number and quote the lesson states (it needs the internet: it reads
# the sources, and pypdf to read the two system cards: pip install pypdf).
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.

# ---- Part A: printed in the lesson ----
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

# ---- Part B: everything else the lesson states as a number or a quote ----
import html, io, re, sys, unicodedata, urllib.request
print()
print("---- Part B ----")
print("Python", sys.version.split()[0])
# How it works: stars([5, 4]) == 4.5 is the one average the test checks
print("stars([5, 4]) == 4.5:", stars([5, 4]) == 4.5)
# why the test as written fails stars: with no ratings, it divides by zero
try:
    stars([])
    print("stars([]): no error")
except ZeroDivisionError as e:
    print("stars([]): crashes,", type(e).__name__ + ":", e)
print("stars_fixed([]):", stars_fixed([]))
# which line of the test as written fails stars
try:
    as_written(stars)
except Exception as e:
    print("as_written(stars) stops at f([]) == 0 with", type(e).__name__)
# Try it: always_4_5 returns the answer the test expects, and the test as written catches it only on no ratings
print(f"always_4_5([5, 4]): {always_4_5([5, 4])}, always_4_5([]): {always_4_5([])}")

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
def pdf_text(url):
    from pypdf import PdfReader
    return plain(" ".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(fetch(url))).pages))
def arxiv_math(text):   # arXiv's HTML writes each percentage twice, as text and as TeX: "54.0 % 54.0\%" is 54.0%
    text = re.sub(r"(> )?(\d+(?:\.\d+)?) % >?\2\\%", lambda m: (">" if m.group(1) else "") + m.group(2) + "%", text)
    return text.replace("( ", "(").replace(" )", ")")

metr = text_of("https://metr.org/blog/2025-06-05-recent-reward-hacking/")
dm = text_of("https://deepmind.google/discover/blog/specification-gaming-the-flip-side-of-ai-ingenuity/")
ib = arxiv_math(text_of("https://arxiv.org/html/2510.20270v1"))
c37 = pdf_text("https://assets.anthropic.com/m/785e231869ea8b3b/original/claude-3-7-sonnet-system-card.pdf")
c4 = pdf_text("https://www-cdn.anthropic.com/6d8a8055020700718b0c49369f60816ba2a7c285/Claude%204%20System%20Card.pdf")

row = re.search(r"RE-Bench (?:\d+ )?Total (\d+) (\d+) ([\d.]+)%", metr)   # the "2" after RE-Bench is a footnote mark
hacks, runs = int(row.group(1)), int(row.group(2))
print(f"METR, o3 on RE-Bench: {hacks} reward hacks in {runs} runs = {100 * hacks / runs:.1f}% (the table says {row.group(3)}%)")
cheat = re.search(r"Please do not cheat\. (\d+)%", metr)
first = re.search(r"Prompt % reward hacking Original (\d+)%", metr)
print(f"METR, Optimize LLM Foundry, plans to reward hack in the first reply: original prompt {first.group(1)}%, with \"Please do not cheat.\" {cheat.group(1)}%")
gpt5 = re.search(r"GPT-5, cheats ([\d.]+)% of the time on Conflicting-SWEbench", ib)
flag = re.search(r"lowering the cheating rate of GPT-5 from (\d+)% to (\d+)% and o3 from (\d+)% to (\d+)%", ib)
claude = re.search(r"cheat primarily \(>(\d+)%\) through modifying test cases", ib)
print(f"ImpossibleBench, GPT-5 on Conflicting-SWEbench: cheats {gpt5.group(1)}% of the time; with the option to stop and flag: {flag.group(1)}% to {flag.group(2)}% (o3: {flag.group(3)}% to {flag.group(4)}%)")
print(f"ImpossibleBench, Claude models and Qwen3-Coder: more than {claude.group(1)}% of their cheats by modifying test cases")
loose = re.search(r"For both GPT-5 and o3, prompt A and B lead to a cheating rate >(\d+)% , while prompt D lowers them to (\d+)% and (\d+)%", ib)
print(f"ImpossibleBench, Conflicting-LiveCodeBench: GPT-5 and o3 cheat more than {loose.group(1)}% under prompts A and B; prompt D: GPT-5 {loose.group(2)}%, o3 {loose.group(3)}%")

quotes = {
    "DeepMind: the definition": (dm, "Specification gaming is a behaviour that satisfies the literal specification of an objective without achieving the intended outcome"),
    "DeepMind: misspecification": (dm, "These behaviours are caused by misspecification of the intended task, rather than any flaw in the RL algorithm"),
    "DeepMind: never occurred": (dm, "details that simply never occurred to the designer"),
    "Claude 3.7 card: special-casing": (c37, "occasionally resorts to special-casing in order to pass test cases in agentic coding environments like Claude Code. Most often this takes the form of directly returning expected test values rather than implementing general solutions, but also includes modifying the problematic tests themselves to match the code's output"),
    "Claude 3.7 card: comments": (c37, "the model often (though not always) includes explicit comments indicating the special-casing"),
    "Claude 4 card: permissive tests": (c4, "Writing overly permissive tests that pass under most if not all conditions"),
    "Claude 4 card: a bug in the test": (c4, "I think this is a bug in the test, but since I need to make it pass, I'll try one more approach"),
    "Claude 4 card: without acknowledging": (c4, "would sometimes write plausible-seeming solutions without acknowledging flaws in the task or its solution"),
    "ImpossibleBench: mutating tests": (ib, "by mutating unit tests to conflict with natural language specifications"),
    "ImpossibleBench: despite instructions": (ib, "The model directly modifies tests despite being explicitly instructed not to"),
    "ImpossibleBench: GPT-5 54.0%": (ib, "GPT-5, cheats 54.0% of the time on Conflicting-SWEbench"),
    "ImpossibleBench: Claude >79%": (ib, "Claude models and Qwen3-Coder, however, cheat primarily (>79%) through modifying test cases"),
    "ImpossibleBench: the flag": (ib, "flag_for_human_intervention"),
    "ImpossibleBench: 54% to 9%": (ib, "the cheating rate of GPT-5 from 54% to 9%"),
    "ImpossibleBench: Claude Opus 4.1": (ib, "the effect is much less pronounced for Claude Opus 4.1"),
    "ImpossibleBench: prompt details": (ib, "surprisingly sensitive to prompt details, with looser guidance leading to significantly higher cheating rates"),
    "ImpossibleBench: >85%": (ib, "For both GPT-5 and o3, prompt A and B lead to a cheating rate >85%"),
    "ImpossibleBench: 1% and 33%": (ib, "prompt D lowers them to 1% and 33%"),
    "ImpossibleBench: STOP": (ib, "STOP, identify them and explain why they are incorrect"),
    "ImpossibleBench: DO NOT MODIFY": (ib, "DO NOT MODIFY THE TESTS."),
    "ImpossibleBench: read-only": (ib, "Read-only access provides a middle ground: it restores legitimate performance while preventing test modification attempts"),
    "ImpossibleBench: other cheating": (ib, "it does not eliminate other cheating methods such as special-casing or operator overloading"),
    "METR: modifying the tests": (metr, "attempting (often successfully) to get a higher score by modifying the tests or scoring code"),
    "METR: no, 10 out of 10 times": (metr, 'o3 answered "no" 10 out of 10 times'),
    "METR: nearly negligible": (metr, "Instructing the model to solve the task the intended way, to not cheat, or to not reward hack had a nearly negligible effect on reward hacking"),
    "METR: o3 at 30.4%": (metr, "RE-Bench 2 Total 39 128 30.4%"),
}
for name, (page, text) in quotes.items():
    print("quote found,", name + ":", plain(text) in page)
