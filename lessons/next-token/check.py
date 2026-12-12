# check.py for the lesson "How do models learn?".
# Part A is the snippet printed in the lesson, line for line: a tiny model (a score for every word after every word of a
# 20-word text, 100 numbers) that guesses the word after 'the', is nudged once toward 'sun', then nudged at every place in
# the text 100 times, printing its chances each time.
# It needs only Python 3. Part B checks every other number and quote the lesson states (it needs the internet: it reads
# the sources).
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.

# ---- Part A: printed in the lesson ----
# Watch a tiny model learn which word comes after 'the'.
import math
text = "the sun is hot . the sea is cold . the sun is up . the sky is blue .".split()
words = sorted(set(text))
score = {w: {v: 0.0 for v in words} for w in words}   # the model: a score for every word after every word
def chances(w):                                       # the scores after w, as chances that add up to 100%
    e = {v: math.exp(s) for v, s in score[w].items()}
    return {v: e[v] / sum(e.values()) for v in e}

def nudge(w, nexts):                                  # the real next word's score up by 1 minus its chance,
    c = chances(w)                                    # every other word's down by its chance
    for nxt in nexts:
        for v in words:
            score[w][v] += ((v == nxt) - c[v]) / len(nexts)

def show(when):
    c = chances("the")
    print(f"{when:10}" + "  ".join(f"{v} {c[v]:3.0%}" for v in ["sun", "sea", "sky", "hot"]))

show("start")
nudge("the", ["sun"])                                 # one guess: the text says 'the sun'
show("one nudge")
after = {w: [b for a, b in zip(text, text[1:]) if a == w] for w in words}
for step in range(100):                               # every place in the text, 100 times
    for w in words:
        nudge(w, after[w])

show("100 steps")

# ---- Part B: everything else the lesson states as a number or a quote ----
import html, re, sys, urllib.request
print()
print("---- Part B ----")
print("Python", sys.version.split()[0])
print("words in the text:", len(text), "| different words:", len(words), words, "| numbers in the model:", sum(len(r) for r in score.values()))
print("after 'the' in the text:", {v: after["the"].count(v) for v in sorted(set(after["the"]))}, "of", len(after["the"]))
# the one nudge, from the start: the scores it changes and the chances it gives
score = {w: {v: 0.0 for v in words} for w in words}
start = chances("the")
print("start, after 'the': every word", f"{start['sun']:.1%}", "| the loss (surprise at 'sun'): ln 10 =", f"{-math.log(start['sun']):.2f}")
nudge("the", ["sun"])
c = chances("the")
print("one nudge: score of 'sun'", f"{score['the']['sun']:+.2f}", "| every other word's", f"{score['the']['hot']:+.2f}",
      "| chances: sun", f"{c['sun']:.1%}", "| each other word", f"{c['hot']:.1%}", "| loss now", f"{-math.log(c['sun']):.2f}")
# the nudge is the way down the loss: each score's change is minus the slope of the loss, measured here by moving each
# score a little and seeing how much the surprise at 'sun' changes
score = {w: {v: 0.0 for v in words} for w in words}
def loss():
    return -math.log(chances("the")["sun"])
slopes = {}
for v in ("sun", "hot"):
    score["the"][v] += 1e-6; up = loss(); score["the"][v] -= 2e-6; down = loss(); score["the"][v] += 1e-6
    slopes[v] = (up - down) / 2e-6
print("slope of the loss: 'sun'", f"{slopes['sun']:+.3f}", "| any other word", f"{slopes['hot']:+.3f}", "(the nudge is minus these: +0.9 and -0.1)")
# the training as in Part A, and its chances after 100 and 1,000 steps
score = {w: {v: 0.0 for v in words} for w in words}
nudge("the", ["sun"])
for step in range(1, 1001):
    for w in words:
        nudge(w, after[w])
    if step in (100, 1000):
        c = chances("the")
        print(f"after {step} steps, after 'the':", {v: f"{c[v]:.1%}" for v in words if c[v] > 0.005}, "| each other word", f"{c['hot']:.2%}")

def text_of(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lesson-check"})) as r:
        page = r.read().decode("utf-8", errors="replace")
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page)))
qwen = text_of("http://export.arxiv.org/api/query?id_list=2412.15115")
llama = text_of("https://arxiv.org/html/2407.21783v3")
card = text_of("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/main/README.md")
quotes = {
    "Qwen2.5 report: 18 trillion tokens": (qwen, "we have scaled the high-quality pre-training datasets from the previous 7 trillion tokens to 18 trillion tokens"),
    "Qwen2.5 report: after pre-training": (qwen, "we implement intricate supervised finetuning with over 1 million samples, as well as multistage reinforcement learning"),
    "Llama 3 paper: next-token prediction": (llama, "pre-training a large language model (LLM) on the resulting data to perform next-token prediction"),
    "Llama 3 paper: which data is removed": (llama, "We remove domains that contain large amounts of personally identifiable information (PII), and domains with known adult content."),
    "Qwen2.5-0.5B-Instruct model card: 0.49B": (card, "Number of Parameters: 0.49B"),
}
for name, (page, text_) in quotes.items():
    print("quote found,", name + ":", text_ in page)
