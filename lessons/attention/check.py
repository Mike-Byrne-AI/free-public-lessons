# check.py for the lesson "Attention: how each token looks back at the others".
# Part A is the snippet printed in the lesson, line for line: where one attention head of a small model
# (Qwen2.5-0.5B-Instruct, layer 5, head 5, counting from 0) looks from the word "it".
# It needs: pip install torch transformers (the first run downloads the model from Hugging Face, about 1 GB).
# Part B checks every other number and claim the lesson states (it also needs the internet: it reads the sources).
# Run it and save what it prints: python check.py > check.out.txt
# Its first lines must be exactly README.md's "What you should see" box: media/tools/allowed_text.py checks that.
import transformers
transformers.logging.set_verbosity_error()   # the model's loading messages go to stderr either way; this keeps them short

# ---- Part A: printed in the lesson ----
# Show where one attention head in a small AI model looks, from the word "it".
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision="7ae5576", attn_implementation="eager")
ids = tok("The animal didn't cross the street because it", return_tensors="pt").input_ids
shares = model(ids, output_attentions=True).attentions[5][0, 5, -1]   # layer 5, head 5 (counting from 0), from the last token, "it"
cells = [f"{tok.decode([t]):>8} {s.item():4.0%}" for t, s in zip(ids[0], shares)]
for i in range(0, len(cells), 3):                                      # three tokens to a line
    print("  ".join(cells[i:i + 3]))

# ---- Part B: everything else the lesson states as a number or a check ----
import html, json, re, sys, urllib.request
import torch
print()
print("---- Part B ----")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| Python", sys.version.split()[0],
      "| device: GPU" if next(model.parameters()).is_cuda else "| device: CPU")   # where the model really is
cfg = model.config
print("layers:", cfg.num_hidden_layers, "| attention heads in each:", cfg.num_attention_heads,
      "| in all:", cfg.num_hidden_layers * cfg.num_attention_heads)
print("the shares of 'it' add up to:", f"{shares.sum().item():.4f}", "| each share:", [f"{s:.4f}" for s in shares.tolist()])
with torch.no_grad():
    att = torch.stack(model(ids, output_attentions=True).attentions)[:, 0]   # layers, heads, from, to
pieces = [tok.decode([t]) for t in ids[0]]
# A token looks only back: from 'cross' (the 5th token), every share for the tokens after it is 0.
q = pieces.index(" cross")
print("from 'cross', the shares for the tokens after it, in every head:", att[:, :, q, q + 1:].abs().max().item())
# The same shares worked out by hand, from the head's own numbers: the token's numbers going into layer 5 (after the
# layer's norm), turned into queries, keys and values by the layer's learned weights; head 5's query and its key set
# turned by the position angles (RoPE), multiplied, divided by 8 (the square root of 64), turned into shares.
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
A = model.model.layers[5].self_attn
print("query, key, value weights in layer 5 (out, in):", tuple(A.q_proj.weight.shape), tuple(A.k_proj.weight.shape), tuple(A.v_proj.weight.shape),
      "| key-value sets:", cfg.num_key_value_heads, "| heads to a set:", cfg.num_attention_heads // cfg.num_key_value_heads)
with torch.no_grad():
    hs = model(ids, output_hidden_states=True).hidden_states[5]
    x = model.model.layers[5].input_layernorm(hs)
    T, hd = ids.shape[1], cfg.hidden_size // cfg.num_attention_heads
    qh = A.q_proj(x).view(1, T, cfg.num_attention_heads, hd).transpose(1, 2)
    kh = A.k_proj(x).view(1, T, cfg.num_key_value_heads, hd).transpose(1, 2)
    vh = A.v_proj(x).view(1, T, cfg.num_key_value_heads, hd).transpose(1, 2)
    cos, sin = model.model.rotary_emb(x, torch.arange(T)[None])
    qr, kr = apply_rotary_pos_emb(qh, kh, cos, sin)
    kv = 5 // (cfg.num_attention_heads // cfg.num_key_value_heads)
    scores = (qr[0, 5, -1] @ kr[0, kv].T) / hd ** 0.5
    by_hand = torch.softmax(scores, -1)
    plain = torch.softmax((qh[0, 5, -1] @ kh[0, kv].T) / hd ** 0.5, -1)
    mix = by_hand @ vh[0, kv]
print("numbers in each query, key and value:", hd, "| divided by:", hd ** 0.5)
print("scores from 'it':", {p: round(v, 2) for p, v in zip(pieces, scores.tolist())})
print("by hand, the shares from 'it':", {p: f"{v:.1%}" for p, v in zip(pieces, by_hand.tolist())},
      "| largest gap from the model's:", f"{(by_hand - shares.detach()).abs().max().item():.1e}")
print("without the position turn:", {p: f"{v:.0%}" for p, v in zip(pieces, plain.tolist())})
print("the mix of the values: numbers", mix.numel())
# Averaged over all 336 heads, the share of the attention of 'it' that goes to each token.
mean = att[:, :, -1, :].mean(dim=(0, 1))
print("averaged over every head, from 'it':", {p: f"{m:.1%}" for p, m in zip(pieces, mean.tolist())})

# The head was picked on the sentence above. On 8 new sentences, does it give the pronoun's attention more to the first
# noun than to the second? (Fixed before this check ran; all 8 are new to the head.)
NEW = [("The dog chased the ball because it", " dog", " ball", " it"),
       ("The car hit the wall because it", " car", " wall", " it"),
       ("The teacher thanked the student because she", " teacher", " student", " she"),
       ("The boat passed the bridge because it", " boat", " bridge", " it"),
       ("The bird left the nest because it", " bird", " nest", " it"),
       ("The phone fell off the desk because it", " phone", " desk", " it"),
       ("The man helped the boy because he", " man", " boy", " he"),
       ("The river flooded the town because it", " river", " town", " it")]
more = 0
for s, a, b, p in NEW:
    i2 = tok(s, return_tensors="pt").input_ids
    pc = [tok.decode([t]) for t in i2[0]]
    with torch.no_grad():
        h = model(i2, output_attentions=True).attentions[5][0, 5]
    r = h[pc.index(p)]
    wa, wb = r[pc.index(a)].item(), r[pc.index(b)].item()
    more += wa > wb
    print(f"  {s!r}: {a.strip()} {wa:.0%}, {b.strip()} {wb:.0%}")
print("the head gave the first noun more attention in", more, "of", len(NEW), "new sentences")

# Does the head work out what the pronoun means? On 6 sentences where the grammar points the pronoun at the SECOND noun,
# does it give that noun more attention than the first? (Added 2026-12-07 after a review, its reading rule fixed before
# it ran: 5 or more of 6 would mean it follows the grammar. One sentence first used "waiters", which the tokenizer cuts
# in two, so it was swapped for "men" before its result was seen.)
AGREE = [("The boys thanked the girl because she", " boys", " girl", " she"),
         ("The girls thanked the boy because he", " girls", " boy", " he"),
         ("The dogs chased the cat because it", " dogs", " cat", " it"),
         ("The kings praised the queen because she", " kings", " queen", " she"),
         ("The man met the women because they", " man", " women", " they"),
         ("The men served the woman because she", " men", " woman", " she")]
right = 0
for s, a, b, p in AGREE:
    i2 = tok(s, return_tensors="pt").input_ids
    pc = [tok.decode([t]) for t in i2[0]]
    with torch.no_grad():
        h = model(i2, output_attentions=True).attentions[5][0, 5]
    r = h[pc.index(p)]
    wa, wb = r[pc.index(a)].item(), r[pc.index(b)].item()
    right += wb > wa
    print(f"  {s!r}: {a.strip()} {wa:.1%}, {b.strip()} {wb:.1%}")
print("the head gave the noun the grammar points to (the second) more attention in", right, "of", len(AGREE), "sentences")

def text_of(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lesson-check"})) as r:
        page = r.read().decode("utf-8", errors="replace")
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", page)))
vaswani = text_of("http://export.arxiv.org/api/query?id_list=1706.03762")
vaswani_full = text_of("https://ar5iv.labs.arxiv.org/html/1706.03762")   # the paper's full text, for the quotes from its body
olsson = text_of("http://export.arxiv.org/api/query?id_list=2209.11895")
qwen = re.sub(r" +\)", ")", text_of("https://arxiv.org/html/2412.15115"))   # its citation links leave a space before ")"
sinks = text_of("http://export.arxiv.org/api/query?id_list=2309.17453")
explainer = text_of("http://export.arxiv.org/api/query?id_list=2408.04619")
b1b = text_of("https://www.3blue1brown.com/lessons/attention")
info = json.loads(urllib.request.urlopen(urllib.request.Request("https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct", headers={"User-Agent": "lesson-check"})).read())
print("Qwen2.5-0.5B-Instruct: license", info["cardData"]["license"], "| revision", info["sha"][:7])
quotes = {
    "Vaswani et al.: based solely on attention": (vaswani, "the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely"),
    "Vaswani et al.: an attention function": (vaswani_full, "An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key."),
    "Vaswani et al.: Scaled Dot-Product Attention": (vaswani_full, "We call our particular attention \"Scaled Dot-Product Attention\""),
    "Vaswani et al.: dot products of the query with all keys": (vaswani_full, "We compute the dot products of the query with all keys"),
    "Vaswani et al.: a softmax for the weights": (vaswani_full, "and apply a softmax function to obtain the weights on the values."),
    "Olsson et al.: induction heads develop": (olsson, "induction heads develop at precisely the same point as a sudden sharp increase in in-context learning ability, visible as a bump in the training loss."),
    "Qwen2.5 report: GQA": (qwen, "Grouped Query Attention (GQA, Ainslie et al., 2023) for efficient KV cache utilization"),
    "Qwen2.5 report: RoPE": (qwen, "Rotary Positional Embeddings (RoPE, Su et al., 2024) for encoding position information"),
    "Xiao et al.: attention sink": (sinks, "the emergence of attention sink is due to the strong attention scores towards initial tokens as a \"sink\" even if they are not semantically important"),
    "Cho et al.: Transformer Explainer": (explainer, "we introduce Transformer Explainer, an interactive visualization tool for non-experts to learn Transformers"),
    "3Blue1Brown: the lesson's title": (b1b, "Attention in transformers, step-by-step"),
    "Cho et al.: a live GPT-2": (explainer, "Running a live GPT-2 instance directly in the browser"),
}
for name, (page, text) in quotes.items():
    print("quote found,", name + ":", text in page)
