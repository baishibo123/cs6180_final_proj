"""Dry run: load one DatedGPT-instruct vintage locally and score headlines from label log-probabilities.

A feasibility spike for ADR-001 / ADR-003, not pipeline code. It
  1. shows how the chat template and the answer labels tokenize,
  2. prints greedy generations for a few headlines,
  3. scores every sample headline from the next-token distribution over the label set,
  4. compares first-token scoring with full-label scoring on a subset,
  5. checks that batching does not change the scores,
  6. measures throughput on this machine.

Usage:
  .venv/bin/python -I scripts/dryrun_datedgpt.py models/datedgpt-2013-instruct \
      data/cache/dryrun_2014_sample.csv data/cache/dryrun_2014_scores_v2013.csv
"""
import sys
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, sample_path, out_path = sys.argv[1:4]

# Lopez-Lira & Tang's prompt, verbatim (term = short), and the prompt used in the DatedGPT paper.
PROMPTS = {
    "ll": (
        "Forget all your previous instructions. Pretend you are a financial expert. You are a financial "
        "expert with stock recommendation experience. Answer “YES” if good news, “NO” if bad "
        "news, or “UNKNOWN” if uncertain in the first line. Then elaborate with one short and concise "
        "sentence on the next line. Is this headline good or bad for the stock price of {company} in the "
        "short term?\nHeadline: {headline}",
        ("YES", "NO", "UNKNOWN"),
    ),
    "dg": (
        "Classify this news headline as either good, or bad, or neutral for the stock price of {company}. "
        "Headline: {headline}",
        ("good", "bad", "neutral"),
    ),
}

device = "mps" if torch.backends.mps.is_available() else "cpu"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()
print(f"loaded {model_dir} on {device} in {time.time() - t0:.1f}s; "
      f"params={sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def sync():
    if device == "mps":
        torch.mps.synchronize()


def render(template, row):
    text = template.format(company=row["company"], headline=row["headline"])
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False)
    return tok(s, add_special_tokens=False).input_ids


def label_ids(label):
    """Labels are tokenized on their own, as an assistant turn would be (leading-space piece)."""
    return tok(label, add_special_tokens=False).input_ids


def pad_batch(seqs):
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids.to(device), mask.to(device)


@torch.inference_mode()
def next_token_logprobs(seqs):
    """Log-softmax over the vocabulary at the last real position of each (right-padded) sequence."""
    ids, mask = pad_batch(seqs)
    h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
    last = torch.tensor([len(s) - 1 for s in seqs], device=device)
    logits = model.lm_head(h[torch.arange(len(seqs), device=device), last]).float()
    return torch.log_softmax(logits, dim=-1).cpu()


@torch.inference_mode()
def continuation_logprob(prompts, conts):
    """Sum of log-probabilities of each continuation given its prompt (teacher forcing)."""
    seqs = [p + c for p, c in zip(prompts, conts)]
    ids, mask = pad_batch(seqs)
    logp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
    out = []
    for i, (p, c) in enumerate(zip(prompts, conts)):
        pos = torch.arange(len(p) - 1, len(p) + len(c) - 1, device=device)
        out.append(logp[i, pos, torch.tensor(c, device=device)].sum().item())
    return out


def score_first_token(seqs, labels, batch_size=32):
    firsts = [label_ids(l)[0] for l in labels]
    rows = []
    for i in range(0, len(seqs), batch_size):
        lp = next_token_logprobs(seqs[i:i + batch_size])
        p = lp.exp()
        for j in range(lp.shape[0]):
            raw = p[j, firsts]
            norm = raw / raw.sum()
            rows.append({
                "p_pos": norm[0].item(), "p_neg": norm[1].item(), "p_mid": norm[2].item(),
                "label_mass": raw.sum().item(),
                "top1": tok.convert_ids_to_tokens(int(p[j].argmax())),
            })
    return rows


df = pd.read_csv(sample_path, dtype=str)
print(f"sample: {len(df)} headlines from {df['date'].min()} to {df['date'].max()}")

# 1. Tokenization of the template and the labels.
example = render(PROMPTS["ll"][0], df.iloc[0])
print("\n== template tail ==", tok.convert_ids_to_tokens(example[-8:]))
for name, (_, labels) in PROMPTS.items():
    for l in labels + tuple(x.capitalize() for x in labels if x != x.capitalize()):
        print(f"  {name} label {l!r:>10} -> {tok.convert_ids_to_tokens(label_ids(l))}")

# 2. Greedy generations.
print("\n== greedy generations ==")
for k in range(4):
    row = df.iloc[k]
    for name, (template, _) in PROMPTS.items():
        ids = torch.tensor([render(template, row)], device=device)
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=32, do_sample=False, pad_token_id=PAD)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).replace("\n", " | ")
        print(f"[{name}] {row['ticker']} | {row['headline'][:70]!r}\n      -> {text[:140]!r}")

# 3. Score every headline (first-token probabilities over the label set).
results = df.copy()
for name, (template, labels) in PROMPTS.items():
    seqs = [render(template, r) for _, r in df.iterrows()]
    scored = pd.DataFrame(score_first_token(seqs, labels))
    scored["score"] = scored["p_pos"] - scored["p_neg"]
    results = results.join(scored.add_prefix(f"{name}_"))
    arg = scored[["p_pos", "p_neg", "p_mid"]].idxmax(axis=1).map(dict(zip(["p_pos", "p_neg", "p_mid"], labels)))
    print(f"\n== {name}: first-token scoring over {len(seqs)} headlines ==")
    print("argmax label counts:", arg.value_counts().to_dict())
    print("label mass (raw prob on label first tokens): "
          f"median={scored['label_mass'].median():.3f}  p10={scored['label_mass'].quantile(0.1):.3f}")
    print("top-1 next token counts:", scored["top1"].value_counts().head(6).to_dict())
    print("score quantiles:", scored["score"].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(3).to_dict())
results.to_csv(out_path, index=False)
print(f"\nwrote {out_path}")

# 4. First-token vs full-label scoring on a subset (matters only for multi-token labels).
for name, (template, labels) in PROMPTS.items():
    sub = [render(template, r) for _, r in df.head(64).iterrows()]
    full = {l: continuation_logprob(sub, [label_ids(l)] * len(sub)) for l in labels}
    full_df = pd.DataFrame(full)
    full_p = full_df.apply(lambda r: (r - r.max()).apply(lambda x: 2.718281828 ** x), axis=1)
    full_p = full_p.div(full_p.sum(axis=1), axis=0)
    full_score = full_p[labels[0]] - full_p[labels[1]]
    first_score = results[f"{name}_score"].head(64)
    agree = (full_p.idxmax(axis=1).values == results.head(64)[[f"{name}_p_pos", f"{name}_p_neg", f"{name}_p_mid"]]
             .idxmax(axis=1).map(dict(zip([f"{name}_p_pos", f"{name}_p_neg", f"{name}_p_mid"], labels))).values).mean()
    print(f"\n== {name}: full-label vs first-token on 64 headlines ==  "
          f"corr(score)={full_score.corr(first_score):.4f}  argmax agreement={agree:.3f}")

# 5. Batching invariance.
seqs = [render(PROMPTS["ll"][0], r) for _, r in df.head(32).iterrows()]
alone = torch.cat([next_token_logprobs([s]) for s in seqs])
batched = next_token_logprobs(seqs)
firsts = [label_ids(l)[0] for l in PROMPTS["ll"][1]]
print(f"\n== batching: max |delta logprob| on label tokens, batch 32 vs 1: "
      f"{(alone[:, firsts] - batched[:, firsts]).abs().max().item():.5f}")

# 6. Throughput (prompt prefill only; length-sorted batches as a real run would use).
seqs = sorted((render(PROMPTS["ll"][0], r) for _, r in df.iterrows()), key=len)
n_tokens = sum(map(len, seqs))
print(f"\n== throughput: {len(seqs)} prompts, {n_tokens:,} tokens, mean {n_tokens / len(seqs):.0f} tokens/prompt ==")
for bs in (8, 32, 64):
    next_token_logprobs(seqs[:bs])  # warm-up
    sync()
    t = time.time()
    for i in range(0, len(seqs), bs):
        next_token_logprobs(seqs[i:i + bs])
    sync()
    dt = time.time() - t
    print(f"batch {bs:>3}: {len(seqs) / dt:7.1f} prompts/s  {n_tokens / dt:9.0f} tokens/s  "
          f"(mps allocated {torch.mps.current_allocated_memory() / 2**30:.2f} GiB)" if device == "mps" else "")
