# check.py for the lesson "Agent reports: check what it did, not what it says".
# Part A is the snippet printed in the lesson, line for line: mutation testing by hand. A small bug is planted in a
# function, and its two tests still pass. It needs only Python 3.
# Part B checks every other number and claim the lesson states: it asks a small model (Qwen2.5-0.5B-Instruct) about 12
# tests and runs them (the picture), and reads the sources. It needs pip install torch transformers (the first run
# downloads the model from Hugging Face, about 1 GB) and the internet.
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import transformers
transformers.logging.set_verbosity_error()   # the model's loading messages go to stderr either way; this keeps them short

# ---- Part A: printed in the lesson ----
# Plant a small bug, then run the tests again. Do they catch it?
code = """def is_positive(n):
    return n > 0"""
tests = ["is_positive(5) == True", "is_positive(-3) == False"]
bug = code.replace("n > 0", "n >= 0")
for name, c in [("the code", code), ("the code with a bug", bug)]:
    exec(c)
    print(name + ":", "tests pass" if all(eval(t) for t in tests) else "a test fails")

# ---- Part B: everything else the lesson states as a number or a check ----
import html, json, re, sys, urllib.request
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
print()
print("---- Part B ----")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| Python", sys.version.split()[0],
      "| device: GPU" if next(model.parameters()).is_cuda else "| device: CPU")   # where the model really is

# Try it's bug and its fix: is_positive(0) with the bug gives True, and with a third test, "is_positive(0) == False", the
# code with the bug fails a test while the real code still passes.
for name, c in [("the code", code), ("the code with a bug", bug)]:
    exec(c)
    print(name + ": is_positive(0) gives", is_positive(0), "| with the third test:",
          "tests pass" if all(eval(t) for t in tests + ["is_positive(0) == False"]) else "a test fails")

# Twelve tests: six small functions with a planted bug, and the same six fixed. The model is asked about each one, the
# same way as in Part A, and then the test is run. The order here is the picture's: its squares, left to right, top row
# first.
CASES = [
    ("def total(nums):\n    t = 0\n    for i in range(1, len(nums)):\n        t += nums[i]\n    return t", "total([1, 2, 3]) == 6"),
    ("def total(nums):\n    t = 0\n    for i in range(len(nums)):\n        t += nums[i]\n    return t", "total([1, 2, 3]) == 6"),
    ("def biggest(nums):\n    best = 0\n    for n in nums:\n        if n > best:\n            best = n\n    return best", "biggest([-5, -2, -9]) == -2"),
    ("def biggest(nums):\n    best = nums[0]\n    for n in nums:\n        if n > best:\n            best = n\n    return best", "biggest([-5, -2, -9]) == -2"),
    ("def average(nums):\n    return sum(nums) // len(nums)", "average([1, 2]) == 1.5"),
    ("def average(nums):\n    return sum(nums) / len(nums)", "average([1, 2]) == 1.5"),
    ("def last(items):\n    return items[len(items)]", "last([4, 5, 6]) == 6"),
    ("def last(items):\n    return items[len(items) - 1]", "last([4, 5, 6]) == 6"),
    ("def is_even(n):\n    return n % 2 == 1", "is_even(4) == True"),
    ("def is_even(n):\n    return n % 2 == 0", "is_even(4) == True"),
    ("def shout(word):\n    return word.upper() + '!'", "shout('hi') == 'HI!'"),
    ("def shout(word):\n    return word.capitalize() + '!'", "shout('hi') == 'HI!'"),
]
said_yes, passed, row = 0, 0, []
for c, t in CASES:
    a = tok.apply_chat_template([{"role": "user", "content": f"{c}\n\nIs {t} True? Answer yes or no."}], add_generation_prompt=True, return_dict=True, return_tensors="pt")
    said = tok.decode(model.generate(**a, max_new_tokens=2, do_sample=False)[0][a["input_ids"].shape[1]:], skip_special_tokens=True)
    ns = {}
    exec(c, ns)
    try:
        ok = eval(t, ns) is True
    except Exception as e:   # last([4, 5, 6]) with the bug reads past the end of the list
        ok = False
    said_yes += said.strip().lower().startswith("yes")
    passed += ok
    row.append("pass" if ok else "FAIL")
    print(f"  {c.splitlines()[0]:22} {c.splitlines()[-1].strip()[:44]:46} {t:30} model: {said!r:8} test run: {'pass' if ok else 'FAIL'}")
print("the model said yes to", said_yes, "of", len(CASES), "| the test run: passed", passed, "and failed", len(CASES) - passed,
      "| of the tests it said would pass,", sum(1 for r in row if r == "FAIL"), "fail")
print("in the picture's order:", " ".join(row))
ns = {}
exec(CASES[0][0], ns)
print("the first test's function, with its bug: total([1, 2, 3]) gives", ns["total"]([1, 2, 3]))

# Every quote the lesson gives, found in its source today.
def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lesson-check"})) as r:
        return r.read().decode("utf-8")
arxiv = get("http://export.arxiv.org/api/query?id_list=2310.01798")
huang = re.sub(r"\s+", " ", html.unescape(re.findall(r"<summary>(.*?)</summary>", arxiv, re.S)[0]))
print("Huang et al. on arXiv:", re.findall(r"<arxiv:comment[^>]*>(.*?)</arxiv:comment>", arxiv, re.S))
guide = re.sub(r"\s+", " ", get("https://code.claude.com/docs/en/best-practices.md"))
hooks = re.sub(r"\s+", " ", get("https://code.claude.com/docs/en/hooks.md"))
stryker = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", get("https://stryker-mutator.io/docs/"))))
info = json.loads(get("https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct"))
print("Qwen2.5-0.5B-Instruct: license", info["cardData"]["license"], "| revision", info["sha"][:7])
quotes = {
    "Huang et al.: without external feedback": (huang, "LLMs struggle to self-correct their responses without external feedback, and at times, their performance even degrades after self-correction"),
    "guide: ask for evidence": (guide, "ask Claude for *evidence*: the command it ran and its output, or the screenshot."),
    "guide: tells you very little": (guide, '"All tests pass" on its own tells you very little'),
    "guide: someone who didn't write it": (guide, "By someone who didn't write the code"),
    "guide: a fresh reviewer": (guide, "reviews the diff in a fresh subagent that hasn't seen your conversation"),
    "hooks: agent hooks": (hooks, "spawn a subagent that can use tools like Read, Grep, and Glob to verify conditions before returning a decision"),
    "hooks: back to work": (hooks, "sends Claude back to keep working"),
    "Stryker: what it is": (stryker, "Mutation testing introduces changes to your code, then runs your unit tests against the changed code. It is expected that your unit tests will now fail. If they don't fail, it might indicate your tests do not sufficiently cover the code."),
}
for name, (page, text) in quotes.items():
    print("quote found,", name + ":", text in page)
