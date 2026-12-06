# Colab Runbook for LLM Scoring

How the DatedGPT scoring runs (ADR-001, ADR-003, ADR-013) execute on Google Colab without
spending compute units on bugs or losing results.

**Status:** all eight parts agreed, the last on 2026-12-05; the scripts under `colab/` follow
them. Each part was agreed on its own before it was written here. The Requirements section lists
what the parts must satisfy. Appendix A holds the
platform facts the design relies on; the parts cite them as A1, A2, … Proposed ADR entries are
collected in §8 for merging into `decisions.md`.

## Parts

1. Seams: what crosses between the Mac, Drive and Colab — *agreed 2026-12-01; control channel
   2026-12-02; Drive I/O 2026-12-05*
2. Packaging and pre-upload checklist — *agreed 2026-12-05*
3. Environment and inference engine — *agreed 2026-12-05*
4. Dry run and compute-unit projection — *agreed 2026-12-05*
5. Main run: work units, resume, flushing to Drive — *agreed 2026-12-05*
6. Verification and auto-shutdown — *agreed 2026-12-05*
7. Colab risks and mitigations — *agreed 2026-12-05*
8. Proposed ADR entries — *agreed 2026-12-05*

---

## Requirements

What the parts must satisfy, as the user set it. How each one is met is decided in the parts named
in brackets.

From the brief (2026-12-01):
- **R1.** Data is uploaded before the session; code may be pasted into cells. [2, 3]
- **R2.** A fast dry run comes first, so that bugs cost no main-run compute units. [4]
- **R3.** The job saves everything worth keeping, to Drive or as a download. [5, 6]
- **R4.** The runtime shuts itself down, but only after the saves are confirmed. [6]
- **R5.** Colab's own behavior is designed for: session limits and disconnects, the ephemeral
  disk, Drive speed and sync, GPU availability and the compute-unit rate, preinstalled library
  versions, Hugging Face download speed, and resuming after a disconnect. [3, 5, 7]

Added 2026-12-02:
- **R6. The VM disk must never fill.** The user has lost saved files this way before. Drive does
  not enlarge the disk (A4). Through the mount, a written file would stay on the VM disk until
  DriveFS had uploaded it (A26); with Drive I/O through the API (§1, 2026-12-05), the disk holds
  only the job's own files. [4, 5]
  - Delete each vintage's weights and Hugging Face cache once it is scored (2.69 GB each, A19;
    cache locations A28).
  - Check free space before every write, and stop below a threshold.
  - Write under a temporary name and rename when complete.
  - Have the dry run measure free space after each step.
  - Drive quota is not a concern.
- **R7. Confirm each unit in the cloud before deleting its local copy.** The mount cannot confirm
  a single file. Only `flush_and_unmount()` confirms, and it covers everything pending and ends
  the mount; mounting again asks for consent again (A8, A25, A26). Decided 2026-12-02: each unit
  is uploaded through the Drive API, and its local copy is deleted only once the checksum Drive
  reports matches the local one (A29, A30). [5, 6]
- **R8. The control channel must survive changes to the CLI.** The CLI is the primary channel and
  the web UI the fallback (§1, agreed 2026-12-02). [3, 6]
  - Pin the CLI version, and keep the web UI as a fallback that runs the same job file.
  - Judge success from the job's outputs, not from the CLI's exit status: release 0.8.0 exits 0
    even when the job raises (A27).
  - Run the job as a kernel execution, not as a detached process. The job verifies its outputs
    and calls `runtime.unassign()` itself, since the CLI's own teardown may never run (A9, A22).
  - Print progress within the CLI's idle-output limit, or start the job with `--timeout 0` (A23).
  - Authorize the Drive API before the job starts (A30): through the CLI with a cell that launch
    runs, since `colab auth` never completes in 0.8.0 or 0.8.1 (A36, §6); in the web UI with a
    cell. The job never starts authorization itself: it checks that the credentials work and stops
    at once if they do not.
  - The CLI cannot pin a runtime version (A23), so `env_check` records library versions and the
    golden comparison (§4) judges correctness.

Added 2026-12-05:
- **R9. Nothing secret in the repository.** The GitHub repository is public, so `docs/` and
  `colab/` hold no credentials, tokens, private Drive links or Drive file IDs. [3, 5, 6]
  - The job finds Drive files by path under its root folder, never by a file ID written in code.
  - Any secret that is ever needed lives in Colab's secrets or in a local untracked file.
  - `run.json` and the logs record chosen settings and library versions, never the whole
    environment or any credential.

---

## 1. Seams: what crosses between the Mac, Drive and Colab

**Status:** agreed 2026-12-01.

Colab runs only the forward pass. Rendering prompts, tokenizing, routing rows to vintages and
de-duplicating happen on the Mac before upload; normalizing and joining back happen on the Mac
afterwards. ADR-002's `vintage_router → scorer` becomes `build_requests` on the Mac (routing
included) and `colab_job` on Colab.

```
news_filter → [ build_requests → pack_bundle ] ⇒ Drive:bundles/<id> ⇒ colab_job ⇒ Drive:runs/<id> ⇒ [ collect_scores ] → signal_table → return_join
                                                                         └─ stage → env_check → dry_run → main_run → verify → unassign   (Parts 3–6)
```

```python
# Mac, upstream of Colab
def build_requests(headlines: DataFrame, spec: PromptSpec, routing: Routing) -> tuple[Requests, RowMap]:
    # Render prompts, tokenize, route each row to its vintages (y-1 and v2024), dedup by content.
    # Rows dated before 2014-01-01 are context only (ADR-005) and go to no vintage, so scored
    # years 2014-2023 use vintages 2013-2022 and 2024.
    # headlines(row_id, date, company, headline[, context])
    #   -> Requests(vintage, prompt_key, input_ids, n_tokens), unique per (vintage, prompt_key)
    #   -> RowMap(row_id, arm, vintage, prompt_key)    the arm lives only here: a prompt scored once serves every arm

def pack_bundle(requests: Requests, spec: PromptSpec, out: Path) -> Manifest:
    # Cut requests into work units and write them with a checksummed manifest.
    # -> units/<unit_id>.parquet (one vintage each, sorted by n_tokens)
    # -> manifest.json (per-unit sha256/rows/tokens, revisions and weight sha256, candidate token ids, code sha256)

# Colab: specified in Parts 3-6
def colab_job(bundle: Path, mode: Literal["dry", "main"]) -> RunDir:
    # -> runs/<run_id>/scores/<unit_id>.parquet, one output per input unit, each with a done marker (§5)
    # -> run.json (dtype, batch layout, GPU, library versions)

# Mac, downstream
def collect_scores(run: Path, bundle: Path, rows: RowMap, allow_missing: bool = False) -> SignalTable:
    # Check every unit against its done marker and its input unit (§5, §6), then join back to rows.
    # -> signal_table(row_id, ticker, date, arm, vintage, lp_good, lp_bad, lp_neutral, lp_Good, lp_Bad,
    #    label_mass). Raw log-probabilities only: the score is deferred (ADR-010 amendment, ADR-003).

ScoreRow = (prompt_key: int64, cand_logprob: f32[C], top_id: i32[k], top_logprob: f32[k])
```

**Why this seam:**
- One tokenizer serves every vintage (A18), so tokenizing once on the Mac yields exactly the
  token IDs that Colab would compute per vintage.
- The Colab image changes often (A11). Keeping the tokenizer and chat template off Colab removes
  two parts that would drift with it; the Mac spike stays the reference.
- Exact token counts are known before upload, so the cost projection (Part 4) needs no guess.
- Rendering and tokenizing millions of prompts is CPU work that should not run while a GPU is
  billed.
- Colab does not depend on the headline table's schema: only `prompt_key` crosses the seam. The
  context selection of ADR-005 also runs on the Mac; to Colab it is only a longer token sequence.

**`prompt_key`** is a 64-bit content hash of the token-id sequence. `pack_bundle` fails on a
collision (one key, two different sequences).
- Identical prompts are scored once: the same company and headline at different URLs stays as
  separate rows (ADR-011), but its prompt is scored once. Rows are unchanged, so ADR-004 is
  unaffected, and in bf16 or fp16 one prompt cannot receive two scores from two batch layouts.
- A score is identified by `(prompt_key, vintage revision, numerics, session)`. Every contrast
  uses scores from one session (below), so a score is reused only within its session, and a later
  bundle carries every prompt its contrasts need.

**Outputs are raw.** For each prompt Colab stores the full-vocabulary log-softmax at the last
position for a candidate-token list, a superset of the labels, plus the top 10. In the first
bundle the candidates are good, bad, neutral, Good and Bad; "Neutral" is three tokens, so it shows
up only in the top 10. `label_mass`, and later any normalizing and the score, are computed on the
Mac. Extra columns cost nothing next to the forward pass, and a later change to the label set
(ADR-010) needs no rerun; a change to the prompt still does.

**Work unit:** a run of one vintage's prompts, sorted by length. One input file maps to one output
file; this is the smallest piece that is resumed and verified. Its size is set in Part 5.

**Tokenizer provenance.** The shared tokenizer is LLaMA's (A20), fixed in early 2023, so it is not
point-in-time for earlier vintages; it affects only segmentation and is tolerated for now.

**Control channel and compute (agreed 2026-12-02).**
- The Colab CLI is the primary channel and the web UI the fallback (A21–A27). Both run the same
  job file, and the job does not depend on which one started it.
- One session at a time, with no parallel sessions. Throughput comes from larger batches, sized
  by the dry run on the actual GPU (Part 4).
- The target GPU is G4. What to do when no G4 can be had is decided together with ADR-010, since
  in bf16 and fp16 the GPU type changes the scores.
- *Agreed 2026-12-05:* every Drive read and write goes through the Drive API, and Drive is never
  mounted. The job checks each file against the checksum Drive reports (A29). Authorization
  happens once per session, before the job: a cell that sets `USE_AUTH_EPHEM=0` and calls
  `auth.authenticate_user()`, run by launch through the CLI (§6) or pasted into the web UI, so both
  channels hold the same kind of credentials (A30). `colab auth` would do the same, but in 0.8.0
  and 0.8.1 it never delivers the pasted code (A36). DriveFS, its disk cache (A26) and the mount's consent step (A25) drop out.
- *Agreed 2026-12-05:* the main run finishes within one session. In bf16, and to a lesser degree
  in fp16, the scores depend on the GPU type, the batch layout and possibly the library versions,
  so vintages scored in two sessions, on a Colab image that changed in between, would carry an
  environment difference into the ADR-002 contrast. §4 shows, before the main run starts, that the
  run fits in one session.
- *Agreed 2026-12-05:* every contrast uses scores from one session, in every dtype. In bf16 and
  fp16 the scores depend on the environment. In fp32 the difference is at the level of rounding,
  but cuBLAS does not promise identical results across toolkit versions (A34), and one rule for
  every dtype keeps one run folder per contrast. A bundle therefore holds every arm its contrasts
  compare. The context-arm bundle (ADR-005 amendments of 2026-12-05) holds all three of its arms,
  scored in one session: ctx_none (layout B without the context block), ctx_top5 and ctx_placebo.
  Its contrasts stay inside it; ctx_none is not the first bundle's paper-prompt baseline, so nothing
  from the first bundle is scored again. Arms live only in the RowMap, so the pipeline needs no
  special path.

---

## 2. Packaging and pre-upload checklist

**Status:** agreed 2026-12-05.

The Mac builds the bundle and checks it before upload. The job trusts nothing it downloads: it
checks every file against the manifest.

```
Mac
  build_requests ─┬─► Requests ─► pack_bundle ─► data/bundles/<id>/      manifest.json, units/, golden/
                  └─► RowMap   ─► data/bundles/<id>.rowmap               (never uploaded)
  check_bundle(data/bundles/<id>/)                                        re-reads from disk; raises on failure
  copy data/bundles/<id>/ with Drive for desktop
        │
        ▼
Drive   My Drive/datedgpt-scoring/bundles/<id>/                          written only by the Mac
        My Drive/datedgpt-scoring/runs/<run_id>/                         written only by the job (Part 5)
        │
        ▼
Colab   colab exec --env BUNDLE_ID=<id>     job: hash(manifest) == <id>; each unit's Drive checksum == manifest (Part 3)
```

```python
def pack_bundle(requests: Requests, spec: PromptSpec, golden: Golden, out: Path,
                unit_tokens: int) -> Manifest:
    # Refines §1. Per vintage: sort by n_tokens, cut into units of about `unit_tokens` tokens (Part 5).
    # -> units/<unit_id>.parquet   prompt_key int64 | input_ids list<int32> | n_tokens int32
    # -> golden/                   inputs.parquet (2,000 vintage-2013 prompts, unit schema),
    #                              reference.parquet (ScoreRows in the same order, Mac fp32), golden.json
    # -> manifest.json             no timestamps, so packing the same requests gives the same bytes
    # bundle id = sha256(manifest.json)[:16]: the folder name commits to every byte inside

def check_bundle(bundle: Path, rows: RowMap, spec: PromptSpec) -> None:
    # Mac, before upload. Re-reads everything from disk; raises at the first failure.
```

**Manifest,** the contract with the job:

| Field | Content |
|---|---|
| `spec` | prompt template and its id; chat prefix and suffix, BOS id and suffix ids; candidates (string, id, piece, label) in output order; top_k; vocabulary size |
| `tokenizer` | sha256 of `tokenizer.json` and `tokenizer.model` (A18, A20) |
| `vintages` | year → repository, revision, `model.safetensors` sha256 (A19) |
| `units` | unit_id → vintage, rows, tokens, maximum length, sha256 |
| `golden` | vintage, rows, reference numerics (fp32, Mac), sha256 of inputs and references |
| `totals` | rows and tokens per vintage, the input to Part 4's cost projection |
| `builder` | sha256 of the Mac code that built the bundle |

**`check_bundle`,** every item a hard failure:
1. Identity: the folder name equals the manifest's hash; each unit's sha256, rows and tokens match
   the manifest.
2. Unit contents: rows sorted by `n_tokens`; `n_tokens == len(input_ids)`; every id below 32,000.
3. Keys: `prompt_key` recomputed from `input_ids` matches; no key maps to two sequences (§1); each
   `(vintage, prompt_key)` sits in exactly one unit.
4. Coverage: every RowMap entry resolves to a unit row, and every unit row is referenced.
5. Prompt shape: every sequence starts with BOS and ends with the tokens of ` [/INST]`, so the
   last position is where the label is read; a sample decodes back to the rendered prompt.
6. Pins: revisions and weight hashes match A19; candidate ids decode to the label strings.
7. Size: tokens per vintage and total bytes are printed for Part 4.

**Choices:**
- **A folder, not a tar archive.** The job downloads units one vintage at a time, so the VM disk
  holds only what is being scored (R6). Each unit is checked against Drive's checksum before it is
  downloaded (A29), so an upload that has not finished shows up as a missing unit before any GPU
  work. The FAQ's advice to archive (A7) concerns reads through the mount, which is not used.
- **Content-addressed bundles.** The same requests give the same id, so nothing is uploaded twice,
  and the job accepts only the bundle named by `BUNDLE_ID`. New requests, such as the context arm
  later, make a new bundle. Scores are not reused across sessions (§1), so a bundle carries every
  arm its contrasts compare, as the context-arm bundle does. The Mac writes only `bundles/` and the
  job only `runs/`, so no folder has two writers.
- **A golden unit.** 2,000 vintage-2013 prompts spread evenly over the length ranking, shortest
  and longest included (those weights are already on the Mac), with reference outputs computed on
  the Mac in fp32, on MPS, one prompt per forward pass. It holds 2,000 rather than a few hundred
  because the dtype comparison the user approved uses 2,000 headlines (§4). The dry run compares
  Colab's outputs with them. The reference is deliberately not computed by the job's own code,
  which would carry any bug of the job into its own reference. Before the main run this is
  the only check that catches a silent numeric bug, such as a wrong position, wrong candidate ids
  or wrong padding.

**Mac side, built 2026-12-05:** `pipeline/scoring.py` (`build_requests`, `collect_scores`) and
`pipeline/bundle.py` (`make_golden`, `pack_bundle`, `check_bundle`).
- The final bundle is `53423332cdb8e09d` (2026-12-05), and it passed `check_bundle`: 21 units of
  at most about 8M tokens (§5); 2,227,806 requests and 134.3M tokens, of which 68.2M for the y−1
  vintages and 66.1M for v2024; prompts of 60.3 tokens on average and 184 at most; 128 MB.
- It replaces the first bundle, `22d829ac9c9d4c1c`, after the headline table was rebuilt (IBKR
  prices from US exchanges only, the ADR-018 revision). Format, prompt spec and golden unit are
  unchanged. A bundle changes its id whenever `news_filter` reruns.
- By projection (50 % of datasheet peak, A3's rate, and about 15 min of fixed costs for setup and
  11 weight downloads), a run of it costs about 5 CU and 40 min in bf16, and 15 CU and 1.7 h in
  fp32. The measurement session (§4) replaces these numbers with measured ones. At the G4 rate
  `colab usage` showed on 2026-12-05, 12.35 CU/h rather than A3's 8.71 (A38), every CU figure here
  is 42 % higher: about 8 CU in bf16 and 22 CU in fp32.
- The context-arm bundle is `c1da43eabac2b74c` (ADR-005): 71 units, 3,505,726 requests and 530.4M
  tokens, vintages 2013–2022 only; prompts of up to 682 tokens; 585 MB. Its own golden unit holds
  2,000 vintage-2013 prompts of 38–589 tokens. On the same assumptions, plus about 20 min of fixed
  costs for 10 vintages and 71 units, one run costs about 15 CU and 1.75 h in bf16, and 55 CU and
  6.3 h in fp32. With the gate's 1.2 margin, that is 2.1 h and 18 CU, or 7.5 h and 66 CU. Either
  fits a 12 h session and the 387.5 CU balance of 2026-12-05. At the live rate (A38) the CU become
  about 22 and 78, or 26 and 93 with the margin: still inside the balance.
- *2026-12-06:* the main bundle is now `e263bf28b39afbd4`, which replaces `53423332cdb8e09d` after
  the ADR-002 amendment added vintage y: every 2014–2023 row is scored by vintages y−1, y and 2024.
  It passed `check_bundle`: 32 units, 3,337,243 requests and 201.3M tokens over vintages 2013–2024
  (2023 newly needed), prompts of at most 184 tokens, 183 MB. Its golden unit is byte-identical to
  the old bundle's. In fp16 (ADR-010, 2026-12-06), at the measured 100,356 tokens/s and the live
  rate, it takes about 33 min of compute, 0.85 h and 11 CU with fixed costs. Together with the
  context-arm bundle the session needs about 2.7 h and 33 CU, or 3.2 h and 39 CU with the 1.2
  margin. Both bundles were copied to Drive on 2026-12-06.

---

## 3. Environment and inference engine

**Status:** agreed 2026-12-05.

The job installs nothing. It spends its first seconds checking the environment and the inputs,
and only then uses the GPU.

```
Mac   colab new --gpu G4 → Drive sign-in (§6) → colab exec -f job.py --env BUNDLE_ID=<id> --env MODE=dry|main --env DTYPE=fp32|bf16|fp16
VM job
  env_check ──► run.json["env"]         stop at once: no CUDA · not G4 · Drive credentials rejected · disk below threshold · HF unreachable
  stage ──────► manifest: hash == BUNDLE_ID; every unit's Drive checksum == manifest
  per vintage v (order: Part 5)
    fetch_weights(v) ─► /content/weights/v ─ sha256 == manifest ─► load_model
    units of v ─► score_batch …                  (Parts 4–5)
    rm -r /content/weights/v                     (R6)
```

`env_check` runs before `stage`, the reverse of the order sketched in §1, so that the cheapest
checks come first.

```python
def env_check(want: EnvSpec) -> EnvReport:
    # Before any GPU work. Raises on: no CUDA, GPU not the requested type, Drive credentials rejected,
    # free disk below threshold, HF unreachable. Everything else is recorded, not enforced.
    # -> run.json["env"]: GPU name and capability, driver, CUDA, Python, torch, transformers,
    #    safetensors, huggingface_hub, hf-xet, numerics flags

def stage(bundle_id: str, drive: DriveIO) -> Manifest:
    # manifest.json via the API → sha256[:16] == bundle_id → every unit present with Drive checksum == manifest

def fetch_weights(pin: VintagePin, dst: Path) -> Path:
    # config.json + model.safetensors at revision=<40-char sha> into dst; sha256 == manifest, else raise.
    # The caller deletes dst once the vintage is scored (R6).

def load_model(path: Path, numerics: Numerics) -> torch.nn.Module:
    # Numerics(dtype: "fp32" | "bf16" | "fp16", attn: "sdpa", tf32: False); TF32 is turned off explicitly
    # and recorded. In bf16 and fp16 the GEMM reduction settings stay at PyTorch's defaults and are recorded.

def score_batch(model, seqs: list[np.ndarray], cand_ids: np.ndarray, k: int) -> ScoreBatch:
    # The spike's math: right-pad → model.model → hidden state at each row's last real position
    # → lm_head → fp32 log_softmax over the full vocabulary → cand_logprob [B, C], top-k ids and values [B, k]
```

**Engine: HF transformers from the image's preinstalled stack; no vLLM.**
- **Nothing to install.** The image already has torch, transformers, safetensors,
  huggingface_hub, hf-xet, pyarrow and googleapiclient (A10, A29). vLLM 0.34.0 would replace the
  image's torch in every session (A13), and the image changes weekly (A11).
- **A frozen batch layout.** ADR-010's provisional bf16 default needs one. With HF the job cuts
  the batches itself, so the layout follows from the unit and the batch size. vLLM's scheduler
  groups requests on its own, and its batch invariance is in beta and untested on DatedGPT (A14).
- **The spike's math.** It is the computation verified in `verified-facts.md` §4, so the golden
  comparison differs only in environment.
- **Prefill only.** vLLM's main strengths (continuous batching, a paged KV cache, CUDA graphs for
  decoding) serve generation, which this workload does not do.
- vLLM could score label tokens directly (A31), so the choice is about environment and numerics,
  not capability. HF may be slower; the dry run measures it, and vLLM is reconsidered only if the
  measured cost exceeds the budget.

**Defaults:**
- **Versions** are not pinned, since the CLI cannot pin a runtime (A23). `env_check` records
  them, and the golden comparison (Part 4) judges correctness.
- **Weights:** `config.json` and `model.safetensors` per vintage, at the full revision (A16),
  SHA256-checked and deleted once scored (R6). `HF_XET_HIGH_PERFORMANCE=1`, a download timeout
  above the 10 s default, and backoff on HTTP 429 (A17).
- **No Hugging Face token.** The repositories are public, and `--env` values are written in plain
  text to the CLI's local history (A27).
- **TF32 off in fp32,** set explicitly and recorded: TF32 keeps only 10 mantissa bits.
- **Three dtypes:** fp32, bf16 and fp16, for ADR-010 to choose from. fp16 was added on 2026-12-05
  for the measurement in §4. The spike measured its batching noise at 0.006 in label probability,
  against 0.031 for bf16 and 0 for fp32 (`verified-facts.md` §4).

---

## 4. Dry run and compute-unit projection

**Status:** agreed 2026-12-05.

Bugs are caught where they cost least, and the main run starts only once measurements on G4 show
that it fits in one session (§1) and in the compute-unit balance. There are three stages: a
rehearsal on the Mac, a short measurement session, and a preflight at the start of the main
session.

```
stage 0   Mac, 0 CU             job.py with TARGET=local: device cpu | mps, DriveIO on a local folder
                                golden unit + a small real slice; one run killed midway and resumed (Part 5)
                                the reaper against a local stand-in for the unassign address (§7)
                                catches crashes, shapes, the run layout, the upload-and-verify path, a golden mismatch
stage 1   Colab G4, MODE=dry    a measurement session of its own, ~20–25 min; no score from it enters the study
          ├ env_check, stage                                        (§3)
          ├ golden    golden unit vs the Mac fp32 reference, in fp32, bf16 and fp16
          ├ layout    golden at one prompt per batch vs at 8k-token batches, per dtype
          ├ sweep     real units, the longest included; batch_tokens 8k, 16k, 32k, … per dtype → tokens/s, GPU memory
          ├ repeat    golden twice at the chosen batch_tokens, compared bit for bit, per dtype (§6)
          ├ io        one vintage: download, sha256, load; one output: upload, Drive checksum, delete
          ├ disk      free disk after each step
          ├ project   hours and CU of the full run, per dtype
          └ report    dry.json + summary.md → runs/<run_id>/, confirmed by Drive checksum; unassign by the reaper, as its test (§7)
main      Colab G4, MODE=main   one session (§1)
          preflight   env_check, stage, golden + layout in the chosen numerics
          gate        hours × 1.2 ≤ session time left   and   CU × 1.2 ≤ balance left, at dry.json's rate
          pass → main run (Part 5)        fail → report to Drive, unassign
          guard       the same test after every unit, at the rate measured in this run (§5)
```

```python
def dry_run(manifest: Manifest, drive: DriveIO, dtypes: list[str]) -> DryReport:
    # MODE=dry. -> runs/<run_id>/dry.json: env; golden and layout differences per prompt; sweep table;
    #    bit-for-bit repeat per dtype; IO times; free disk after each step; chosen batch_tokens and
    #    projection per dtype. A dtype that fails (fp16 overflow, no batch size that fits) is
    #    recorded and the others are still measured. The sweep runs on every unit of the golden
    #    vintage, in bit-reversed batch order, so each 20 s point mixes short and long prompts.

def summarize(dry: DryReport) -> str:
    # -> runs/<run_id>/summary.md, the readable result of the measurement session. Measured data
    #    first: env; golden and layout differences per dtype as quantiles (50/90/99/max) next to
    #    their thresholds, top-1 agreement, and whether the golden repeats bit for bit; the sweep
    #    table; IO times; free disk. Then the projection per dtype and whether it would pass the
    #    gate. It states no preference between dtypes: ADR-010 is decided from it. Also runs on the
    #    Mac from a downloaded dry.json.

def project(dry: DryReport, manifest: Manifest, numerics: Numerics) -> Projection:
    # hours = Σ_v tokens_v / tokens_per_s + vintages × weight time + units × commit time + setup
    # CU = hours × rate

def preflight(manifest: Manifest, drive: DriveIO, numerics: Numerics, dry: DryReport,
              limits: Limits) -> None:
    # Start of MODE=main; raises if a check or the gate fails. The gate runs before the first unit at
    # dry.json's rate; the guard repeats it after every unit at the measured rate, so a first unit
    # slower than dry.json stops the run after one unit. On a resume in the same session, the golden
    # must also equal the run's golden.parquet bit for bit (§6).
    # dry.json comes from the run named by --env DRY=<run_id>, required on Colab with the four limits.
    # It may belong to an earlier bundle: tokens/s depends on the GPU, the dtype and the batch size.
    # Limits(session_start, session_hours, cu_balance, cu_rate) come in through --env:
    # session_start is when `colab new` returned; session_hours is the plan's limit (12 h in
    # general, up to 24 h on Pro+, A2); cu_balance and cu_rate come from `colab usage` (A21).
```

**Thresholds,** fixed here before any measurement is seen:

| Check | Passes when | Why |
|---|---|---|
| Every output, every dtype | every log-probability finite and ≤ 0 | fp16 can overflow where bf16 cannot. `collect_scores` rejects the same. *Amended 2026-12-06 (ADR-010, user):* in fp16 a score unit's prompt with a value that is not finite is left out and listed in the unit's done marker; the run stops once the bundle's left-out prompts exceed `DROP_MAX_FRACTION` of its requests (0.001 by default). The golden unit stays strict in every dtype. |
| Golden, fp32 | max abs. difference in candidate log-probability ≤ 1e-3 against the Mac fp32 reference | Two correct fp32 implementations differ by far less; a wrong position, wrong ids or a padding error by far more. |
| Layout, fp32 | the two layouts agree within the same 1e-3 | The bound catches bugs; the measured difference is reported for ADR-010. A new batch size can change the GEMM kernels and their summation order, so a much tighter bound could fail without a bug. |
| Golden, bf16 and fp16 | max abs. difference in candidate probability ≤ 0.1 against the same reference | About three times the largest bf16 batching shift the spike measured (0.031 in label probability, `verified-facts.md` §4); fp16 shifted less (0.006). It catches bugs only. |
| Layout, bf16 and fp16 | recorded, not checked | This is the noise ADR-010 weighs. |
| Repeat, every dtype | recorded: the two passes bit-identical or not | It decides whether a crash can resume in the same session (§6). cuBLAS promises bit-wise repeats for its matrix products only (A34); this checks the whole forward pass. |
| Batch size | start at 8k tokens and double; stop once tokens/s gains under 5 % or GPU memory passes 80 %; keep the smallest size within 5 % of the best | Larger batches (§1), up to where they stop paying. Each point runs at least 20 s after a warm-up batch. |

Top-1 agreement is reported but not checked, since a near tie can flip legitimately.

**Choices:**
- **A measurement session of its own, before the main session.** On G4 the dtype changes the
  projected cost about fourfold (datasheet peaks, Appendix A), and ADR-010 is open. Measuring the
  three dtypes on the GPU that will run the job lets ADR-010 be decided on measured cost and noise.
  The session produces no score the study compares, so the one-session rule (§1) is untouched. It
  costs about 4–5 CU (20–25 min at the 12.35 units per hour that `colab usage` showed, A38).
  - *Amended 2026-12-06 (user):* the measurement runs as the first step of the session that also
    runs the main runs (§6, same-session steps). Getting a G4 took from half an hour to hours on
    2026-12-05 and 2026-12-06, and every queue needs someone for the sign-in. The first measurement
    session already gave the dtype decision its numbers. The user chose fp16 on 2026-12-06 (ADR-010,
    to be recorded in `decisions.md`). The measurement step still measures all three dtypes, writes
    `dry.json` and `summary.md`, and gates the main steps that follow it.
- **fp16 joined on 2026-12-05.** The user approved measuring fp32 and fp16 on the same 2,000
  headlines before deciding by cost; those 2,000 headlines are the golden unit (§2). The speed that
  enters the projection comes from the sweep on real units, since 2,000 headlines take only
  seconds. On G4 the datasheet gives fp16 the same tensor peak as bf16 (Appendix A).
- **A written result.** `summary.md` lays the measurements out before any total. The main session
  records the ADR-010 decision from it in `decisions.md`.
- **The main session needs nobody watching.** Its preflight and gate run against the thresholds
  above and the dtype chosen in ADR-010. If they fail, the job writes its report to Drive and
  unassigns, so no compute unit is spent idle.
- **Stage 0 runs the same job file.** `TARGET=local` swaps in a DriveIO on a local folder, takes
  cpu or mps as the device, and skips the G4 check and `unassign`; the reaper posts to a local
  stand-in instead (§7). If Drive API credentials are
  set up on the Mac, the Drive API DriveIO can also be tried there against a scratch folder, at no
  compute-unit cost. `colab/stage0.py` builds a stage-0 bundle (the golden unit and two small units
  of vintage 2013) and runs every step. On the Mac fp32 runs at about 400 tokens/s, so
  `--golden-rows 200` keeps the measurement-session part to minutes.

**Stage 0, first run on 2026-12-05** (real vintage-2013 weights, mps). Every check passed:
- MODE=main was killed after its first unit and resumed in the same folder, with a bit-identical
  golden; it scored only the unit left, and `collect_scores` accepted all 3,000 rows.
- The golden unit differed from the Mac reference by at most 6.3e-05 in candidate log-probability
  (fp32, 2,000 prompts).
- MODE=dry measured fp32, bf16 and fp16, each repeating bit for bit, and ended with the reaper test
  through the local stand-in.
- On mps the layout differences, 0.031 in bf16 and 0.006 in fp16, repeat the spike's
  (`verified-facts.md` §4). The sweep found no gain above 2,048 tokens per batch on this GPU, so
  its speeds say nothing about G4.

**Measurement session, first run on 2026-12-05** (G4, NVIDIA RTX PRO 6000 Blackwell Server Edition,
torch 2.14.1+cu130, transformers 5.24.0). The three dtypes were measured in 3.5 minutes:

| dtype | golden, max against the Mac fp32 reference | layout, max | tokens/s at 8,192 | at 16,384 | repeat |
|---|---|---|---|---|---|
| fp32 | 5.34e-05 in log-probability | 5.03e-05 | 21,772 | 20,603 | bit-identical |
| bf16 | 0.0497 in probability | 0.0612 | 100,911 | 86,953 | bit-identical |
| fp16 | 0.00614 in probability | 0.00812 | 100,356 | 86,513 | bit-identical |

Every golden check passed, and peak GPU memory stayed between 3 % and 7 %. The run then failed at the
output-upload test, on HTTP 308 (A39), before it wrote dry.json and summary.md. Unit commits of the
main run use the same resumable upload, so they would all have failed. The transport now builds its
connection with `build_http()`, and the session has to run again for dry.json.

A second measurement session, on another VM on 2026-12-06, gave the same golden and layout
differences in fp32 and bf16 to every printed digit, and throughput within 0.1 % (fp32 at 21,761
tokens/s, bf16 at 100,885). A kernel restart then interrupted it (A40).

The scoring session ran on 2026-12-06, from 12:23 to 14:46 UTC, as one chain on one G4 (§6). The
measurement (`e263bf28b39afbd4/dry-20261206T122459Z`) gave the earlier golden and layout differences
to every printed digit in all three dtypes: fp32 at 21,738 tokens/s, bf16 at 101,028 and fp16 at
100,659. Both main runs in fp16 are complete, and neither left a prompt out (ADR-010):

| Run | Units | Rows | Tokens | Golden max, top-1 agreement | Hours |
|---|---|---|---|---|---|
| `e263bf28b39afbd4/main-fp16-20261206T122459Z` | 32 | 3,337,243 | 201,259,794 | 0.00614, 0.9995 | 0.62 |
| `c1da43eabac2b74c/main-fp16-20261206T122459Z` | 71 | 3,505,726 | 530,407,136 | 0.00599, 0.9965 | 1.56 |

The reaper test passed at the end (§7). The Pro account's balance fell from 200.01 to 171.13 CU,
28.9 CU in all. That includes an A100 with no CLI record, probably from the web UI, which launch
released on sight (§6). The c1da step ran a second time to finish it (A41), so its `outcome.json`
gives the hours of that second attempt alone. The hours above are the first attempt's, 13:07 to
14:41 UTC in its `log.txt`.

---

## 5. Main run: work units, resume, flushing to Drive

**Status:** agreed 2026-12-05.

A job that crashes is resumed by running the same command again in the same session. Every output
is confirmed on Drive before its local copy is deleted (R7), and every score in a run folder comes
from one session (§1).

```
colab exec -f job.py --env MODE=main …      after a crash: the same command; same VM → same session → resume
job
  open_run ─► Drive runs/<bundle_id>/main-<dtype>-<session>/      session id on the VM disk (new VM → new id)
  preflight (§4)
  pending_units ─► manifest order, minus units with done/<u>.json in this folder
  for v in 2013 … 2022, 2024:
    fetch_weights(v) → load_model                                   (§3)
    for u in pending units of v:
      score_unit ─► /content/runs/…/scores/<u>.parquet              .tmp → rename (R6)
      Committer ═► Drive …/scores/<u>.parquet ─ md5 == local ─► …/done/<u>.json ─► rm local   (R7, background)
      guard: session time, CU, disk · progress line ≤ 20 s · log.txt to Drive after each unit
    rm -r weights(v)                                                (R6)
  Committer.drain ─► verify, unassign                               (§6)
```

`run_id` is `<bundle_id>/<mode>-<dtype>-<session>`, or `<bundle_id>/dry-<session>` for the
measurement session. Under `My Drive/datedgpt-scoring/runs/`:

```
<bundle_id>/
  dry-<session>/              run.json  golden-<dtype>.parquet  dry.json  summary.md  log.txt  outcome.json
  main-<dtype>-<session>/     run.json  golden.parquet  log.txt
                              scores/<unit_id>.parquet      ScoreRow (§1)
                              done/<unit_id>.json           rows, tokens, md5, sha256, bytes, seconds, dropped
```

```python
def open_run(manifest: Manifest, mode: str, numerics: Numerics, drive: DriveIO) -> Run:
    # session = /content/.session_id: the UTC start time of the first job on this VM, stored with the
    # kernel's boot_id. A missing file or a different boot_id means a new session, hence a new folder.
    # The first call in a session writes run.json (settings, env, batch_tokens, limits); later calls
    # in the session reuse the folder. MODE=main refuses to start if a complete run (§6) of the
    # same bundle and dtype exists, unless RERUN=1. RERUN=1 also stamps a new start time, so a
    # restart from zero gets a new folder even on the same VM. Starts the reaper if none runs (§7).

def pending_units(run: Run, manifest: Manifest, drive: DriveIO) -> list[UnitPin]:
    # Manifest order minus units with a done marker in this folder. Local *.parquet files without a
    # marker go to the Committer first; *.tmp files are deleted.

def score_unit(model, unit: UnitPin, numerics: Numerics, batch_tokens: int, out: Path) -> Path:
    # Input through the API, sha256 == manifest. Frozen batches: rows in file order, a new batch
    # whenever B × max_len would pass batch_tokens. Writes out.tmp, fsync, rename.
    # -> prompt_key int64 | cand_logprob list<f32>[C] | top_id list<i32>[k] | top_logprob list<f32>[k]

class Committer:                     # one background thread; scoring waits while 2 outputs are queued
    def submit(self, unit_id: str, local: Path) -> None: ...
    def drain(self) -> None: ...     # waits for all; raises if a commit failed for good
    # Per output: trash same-name files in scores/ (A33) → upload (resumable, A29; backoff on
    # 403/429/5xx) → Drive md5Checksum == local md5, else trash and retry, 3 times → create
    # done/<unit_id>.json → delete the local file.

def guard(run: Run, limits: Limits, tokens_left: int, tokens_per_s: float) -> None:
    # After each unit: raises StopRun if the rest no longer fits the session time or the CU balance
    # with the gate's 1.2 margin (§4), or if free disk falls below the threshold (R6).
```

**Resume:**
- **Same session.** The job raised, the kernel restarted, or the CLI lost its connection. The same
  `colab exec` command finds the folder through the session id, commits finished local outputs
  first, and scores only units without a done marker, once the golden matches the run's
  `golden.parquet` bit for bit (§6).
- **New session,** after the runtime was lost: a new folder, and the run starts from zero, in
  every dtype (decided 2026-12-05). The incomplete folder stays on Drive and never enters the
  study. Comparing its golden scores and finished units with the new run's measures the difference
  between sessions, an input to ADR-010.

**Choices:**
- **One run folder per session.** The session id lives on the VM disk, and Colab deletes a VM when
  it has been idle for a while or reaches its maximum lifetime (A32), so a new runtime gets a new
  id. The FAQ does not say outright that the disk goes with the VM, so the id is also tied to the
  kernel's boot_id. The one-session rule (§1) therefore holds by construction.
- **Units of 8M tokens,** set when packing (§2). By projection a unit takes about 1.5 min of G4 in
  bf16 and 5 min in fp32; the final bundle has 21 units, each with at most about 20 MB of output
  (169,347 rows in the largest).
  A crash costs at most the unit being scored.
- **Background commits, at most 2 waiting.** Uploads overlap scoring, so they cost no GPU time.
  When Drive slows down, scoring waits instead of filling the disk, so at most 2 unconfirmed
  outputs sit on the VM disk. Each thread has a Drive connection of its own: httplib2, under
  googleapiclient, is not thread-safe, and the committer uploads while the main thread downloads.
- **The done marker is the commit's second phase.** Only the job knows that an upload's checksum
  matched, and the marker records it. Each marker is its own file, created once, so no shared
  ledger is ever rewritten. An upload left without a marker is moved to the trash, which can be
  undone for 30 days (A33), before the unit is committed again. `collect_scores` reads only units
  with a marker.
- **The guard stops a run that can no longer finish.** Such a run would be restarted from zero
  anyway, so it stops as soon as the rest no longer fits, instead of paying for an attempt that
  will be superseded.
- **Progress is visible on Drive.** The runtime stays alive while the kernel executes (A22),
  whether or not the CLI is still connected. The count of done markers and `log.txt` show how far
  the run has got.

---

## 6. Verification and auto-shutdown

**Status:** agreed 2026-12-05.

The runtime is released only once everything worth keeping is confirmed on Drive (R4). Success is
judged from the outputs on Drive, never from the CLI's exit status, which is 0 even when the job
raises (R8, A27). Whether the job succeeds or fails, the G4 does not stay assigned with nothing to
do.

```
VM job (MODE=dry | main)
  try       open_run → preflight → units or dry-run steps (§4–§5)
            resume in the same session: golden == the run's golden.parquet, bit for bit, else StopRun
            Committer.drain → verify → outcome "complete"
  except    StopRun (gate, guard, stall, golden changed) → "stopped";   any other exception → "failed"
  finally   on failure, drain ≤ 5 min → outcome.json + log.txt, confirmed by Drive checksum → runtime.unassign() (A9)
  watchdog  thread: no progress for 15 min → "stall" to log.txt → the finally path, run from this thread
VM reaper   own process: no heartbeat for 20 min → POST unassign, whatever state the kernel is in (§7)
Mac launch  (the exit status of colab exec is ignored, A27)
  before allocating, 0 CU  CLI 0.8.0 · no runtime listed · bundle hashes to its id · MODE=main: dry.json's projection
  outcome.json on Drive    runtime still listed 2 min later → colab stop (A21, A35)
  no outcome.json          log.txt unchanged for 20 min → job dead → colab stop;   otherwise still running
  runtime gone, no outcome wait 5 min for Drive for desktop to sync outcome.json, then report it lost
Mac collect_scores (§1)    per unit: sha256 == done marker · keys == input unit, in order · finite, ≤ 0 · top k descending
                           golden.parquet vs the Mac reference, §4 thresholds · every RowMap row scored → run accepted
```

```python
# VM
def verify(run: Run, manifest: Manifest, drive: DriveIO) -> Outcome:
    # From Drive metadata, with no download. Per manifest unit: exactly one done marker; a live
    # scores/<unit_id>.parquet whose md5Checksum equals the marker's md5; rows and tokens == manifest.
    # Other live files of that name are trashed (A33), so the Mac finds one file per unit.
    # MODE=dry: run.json, dry.json, summary.md and golden-<dtype>.parquet per measured dtype present.
    # -> Outcome(status="complete" | "incomplete", per-unit table, totals, hours, CU estimate)

def finish(run: Run, outcome: Outcome, drive: DriveIO, keep_min: int = 0) -> None:
    # On failure, Committer.drain for at most 5 min first. Then outcome.json and the final log.txt,
    # each confirmed by Drive checksum, then runtime.unassign(), tried 3 times (A9).
    # keep_min > 0 (KEEP_ON_FAIL_MIN; any outcome but "complete"): no unassign; keep_until = now +
    # keep_min goes into the heartbeat, and the reaper (§7) releases the runtime then unless a new
    # job has started. TARGET=local never unassigns.

class Watchdog:                      # a daemon thread, started by open_run
    # Progress = batches scored, outputs confirmed, dry-run steps finished. If none moves for 15 min,
    # it sets the stop flag that the main thread checks after each batch, writes "stall" to log.txt
    # and runs finish(outcome "stopped") itself, since the main thread may be stuck in a CUDA call.

# Mac
def launch(bundle_id: str, mode: str, dtype: str, plan_hours: int, keep_min: int = 0) -> Outcome:
    # colab new --gpu G4 → Drive sign-in → colab usage (balance, rate) → colab exec -f job.py --timeout 0
    # --env … → outcome.json from Drive → the backstop above. Reads the run folder through Drive for
    # desktop, at a path from --drive, DATEDGPT_DRIVE_ROOT or colab/.local.json, which git ignores (R9).
    # The Drive sign-in replaces `colab auth`, which hangs (A36): a background `colab exec` runs
    # colabtools' authenticate_user() with USE_AUTH_EPHEM=0 and, for that cell only, an input() that
    # prints gcloud's sign-in link and waits for a code file; the code pasted on the Mac reaches it by
    # `colab upload` (the Contents API, A24), and the cell deletes the file once read. A short exec
    # then lists My Drive/datedgpt-scoring through the Drive API from the runtime. After 2 failed
    # attempts (the kernel is restarted after each) the runtime is stopped before the job. Each poll reads
    # `colab sessions` before Drive, since the job writes its outcome before it releases the runtime.
    # On macOS, caffeinate keeps the Mac from idle sleep while launch runs.
```

`colab/launch.py` implements this; its first `colab` call signs the CLI in once, in the browser.

**`outcome.json`** carries one status:

| Status | Set when |
|---|---|
| `complete` | every unit, or in `MODE=dry` every report file, is confirmed and verified |
| `incomplete` | the job ended normally, but `verify` found a unit missing or a count wrong |
| `stopped` | a `StopRun`: the gate (§4), the guard (§5), a stall, or a golden that changed on resume; the reason is recorded |
| `failed` | any other exception; the traceback is in `log.txt` |

Only `complete` leads on to `collect_scores`. Any other status means a new session that starts from
zero (§5), unless the runtime was kept with `KEEP_ON_FAIL_MIN` and the run resumes in it.

**`collect_scores` on the Mac** (§1) decides whether a run enters the study. It takes nothing from
the job on trust; it reads `outcome.json` only for the record (hours, compute units).
1. The run: `run.json` names this bundle. A folder holds one session (§5), so every score comes
   from one session (§1).
2. Each unit: a done marker; the output's sha256 equals the marker's; the ScoreRow schema; the
   input unit's `prompt_key`s, in the same order, minus the marker's `dropped` list (a marker
   without it drops nothing). A row with a dropped prompt in any of its routes is then dropped from
   every vintage and arm of its bundle, and the drops are counted and reported (ADR-010).
3. Values: every log-probability finite and ≤ 0; the top k in descending order, ties allowed.
4. Golden: the run's `golden.parquet` against the Mac fp32 reference, with §4's thresholds for the
   run's dtype: 1e-3 in candidate log-probability for fp32, 0.1 in candidate probability for bf16
   and fp16. `golden.parquet` holds ScoreRows in the order of `golden/inputs.parquet`, scored in
   the run's numerics and batch size.
5. Coverage: every RowMap row finds its score. With `allow_missing`, units without a marker are
   skipped and this item is not enforced.

Items 2, 3 and 5 are built (`pipeline/scoring.py`, 2026-12-05); items 1 and 4 are still to add.

**Choices:**
- **`score_unit` checks its output before writing it.** Keys equal the input unit's, in the same
  order; every value is finite; log-probabilities are ≤ 0; the top k are in descending order. A
  failure raises before anything is written, so a NaN never reaches Drive.
  - *Amended 2026-12-06 (ADR-010, user):* in fp16, rows with a value that is not finite are left
    out first, and their `prompt_key`s go into the done marker as `dropped` (always written, empty
    when none). The marker's `rows` stays the unit's input count, so the file holds `rows −
    len(dropped)` rows. A batch's rows do not interact, so the others are unaffected. Each drop is
    logged, the run counts them across its units (a resume included), and it stops with "stopped"
    once they exceed `DROP_MAX_FRACTION` × the bundle's requests: 3,338 prompts for
    `e263bf28b39afbd4`, 3,506 for `c1da43eabac2b74c`. `launch.py main --drop-max-fraction F` lifts
    it. `outcome.json` reports `dropped` and `dropped_keys` per unit. In fp32 and bf16 a value that
    is not finite still raises, and so does any in the golden unit, the check against the Mac
    reference.
- **`verify` reads only Drive metadata.** Each output's md5 was compared when it was committed
  (§5), so `verify` checks completeness: one marker per unit, its file present, the counts right.
  A complete run is what makes `MODE=main` refuse a second run of the same bundle and dtype (§5).
- **A resume in the same session needs a bit-identical golden.** cuBLAS gives bit-wise identical
  results on every run for one toolkit version on GPUs of the same architecture and SM count,
  provided one CUDA stream is active (A34). The job scores on one stream (the Committer thread does
  no GPU work), sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA starts, and records it in
  `run.json`. A job edited between a crash and its resume can then continue if the edit left the
  numerics alone, and is stopped if it did not. A34 covers only the matrix products, so §4's
  measurement session scores the golden unit twice in each dtype and compares the two passes bit
  for bit. Where they differ, same-session resume is off in that dtype: a crash then means a
  restart from zero with `RERUN=1` (§5).
- **`collect_scores` is the final judge.** It runs on another machine, from the files alone, and
  checks the golden against the Mac reference again.
- **A backstop on the Mac.** If the kernel dies before `finally` runs, nothing on the VM releases
  the runtime. `launch` acts only on evidence on Drive: an outcome with the runtime still listed,
  or a log unchanged for longer than a live job ever leaves it. `log.txt` goes to Drive right after
  `open_run`, then from a thread of its own at most every 2 min while the job makes progress
  (`LOG_EVERY_S`), and at once when the watchdog fires. A live job therefore never leaves it
  unchanged for more than 2 min plus the 15 min of a stall, and the watchdog's own stop never looks
  dead. A job whose log is still moving is never stopped. The backstop works only while `launch` runs, that is while the Mac is awake; the
  reaper (§7) covers the same cases on the VM.
- **No grace period after a failure (decided 2026-12-05).** The main run is meant to run unwatched,
  and a runtime kept with nobody at it only burns compute units: half an hour of G4 is about
  4.4 CU (A3), close to a whole no-context run in bf16 (about 5 CU by projection, §2). A run that did
  not finish starts again from zero in a new session (§5), so what a failure leaves unconfirmed has
  no later use. When someone watches, as in the first main run, `--env KEEP_ON_FAIL_MIN=30` keeps
  the runtime for a fix and a resume in the same session.
- **Everything worth keeping is on Drive (R3):** scores, done markers, `golden.parquet`,
  `run.json`, `dry.json`, `summary.md`, `log.txt` and `outcome.json`. None of it needs the CLI's
  download (A24), and the weights can always be fetched again from Hugging Face.
- **Short limits.** A stall after 15 min without progress; a drain after a failure of at most
  5 min; the backstop at 20 min. An idle G4 costs about 8.7 CU per hour (A3), and a batch takes
  seconds, so 15 min without progress means something is wrong. Every Drive call has a timeout, so
  no call waits forever.

**Same-session steps (2026-12-06, user).** One allocation and one sign-in serve every step: the
measurement, then the main run of each bundle. The user watches with the agent, and a step that
fails is fixed and run again on the same runtime. Compute units matter less than another queue.

```
launch.py hold [--hold-min 180]            colab new → sign-in → hold cell: waits for the go file; at its deadline it releases
launch.py dry  --attach N --keep-after M --keep K
launch.py main --attach N --bundle A --dtype fp16 --dry A/dry-S --keep-after M --keep K
launch.py main --attach N --bundle B --dtype fp16 --dry A/dry-S --keep K      the last step: the reaper releases, as its test (§7)
each --attach step   upload /content/.datedgpt_go → the waiting cell ends → sign-in check (AUTH_OK, same kernel) → job → watch
```

- **The kernel is never idle while the runtime is kept.** The backend keeps a runtime while its
  kernel executes (A22). So the hold cell, and a finished job with `KEEP_AFTER_MIN` (after success)
  or `KEEP_ON_FAIL_MIN` (after a failure), wait in the cell for the go file that the next step
  uploads. The reaper holds off until the same deadline. Without a go file, the cell releases the
  runtime at the deadline, so a forgotten runtime costs at most that long. A job and a new hold cell
  delete a go file left from earlier, since the kernel runs cells in turn and no step can be waiting
  on it.
- **One session id.** It is the start of the first job on the VM (§5), so every step writes
  `runs/<bundle>/dry-S` or `main-fp16-S` with the same S. A step run again after a fix resumes its
  own folder under §5's rules, including the bit-identical golden.
- **Gates count from the allocation.** `hold` writes the runtime's name and ready time to
  `colab/.held.json`, which git ignores. Each attached step passes that time as `SESSION_START`, and
  the Mac's pre-gate subtracts the hours already used. The context-arm bundle's gate uses the
  measurement step's `dry.json`, as §4 allows. Its own golden unit is still checked in its preflight.
- **The Mac watches each step as before**, with two changes. Run folders count from the ready time.
  An `outcome.json` counts only if its `ended` is no earlier than the step's start, since an
  earlier attempt may have left one in the same folder. A complete step with `--keep-after` ends as
  "kept" and needs no stop. A launch-side failure after attaching holds the runtime again, for
  2 h, instead of stopping it.
- **Never restart the kernel while a job runs** (A40). `launch` restarts it only after a failed
  sign-in attempt, when the sign-in cell is the one running.
- **Every step sends every setting, defaults too** (A41). The steps share one kernel, and the
  kernel's environment keeps what an earlier step set. `KEEP_AFTER_MIN`, `DROP_MAX_FRACTION` and
  `DTYPES_DRY` therefore go with every step, and the fake CLI in `colab/tests` keeps one
  environment per runtime, as the kernel does.
- **The no-grace rule above still holds for unwatched runs.** This session runs every step with
  `--keep 120`.
- **Two accounts (2026-12-06, user).** After two hours of 502s on G4 allocations, the CLI was
  signed in to a Colab Pro account instead, on the user's guess that Pro gets a G4 sooner. Drive
  stays with the account of Drive for desktop: the runtime's sign-in (§1) may pick any account,
  and the job uses that account's My Drive. The CLI keeps its sign-in in the macOS keychain
  (service `google-colab-cli`) and has no logout command, so switching means deleting that entry.
  A runtime granted to the old account after the switch can no longer be released by the CLI, so
  a process holding the old sign-in in memory watched that account for 20 min first.
- **Sign-in with nobody at the Mac (2026-12-06, user).** Once, on the Mac, the user made an OAuth
  credential for the Drive API with the public OAuth client that Colab's own sign-in uses on the
  runtime (A30). It is an `authorized_user` file kept outside the repository (R9), at
  `~/.config/datedgpt/drive_adc.json` with mode 600, and the one-off script that made it is not
  kept either. When the file exists, launch uploads it to `/content/.datedgpt_adc.json` (the
  Contents API, A24) and points `GOOGLE_APPLICATION_CREDENTIALS` at it. The runtime is then signed
  in without a pasted code, and the job's `--env` carries only that path (A27). The file grants
  full Drive access until it is revoked (Google Account → Security → third-party access, "Google
  Cloud SDK") or deleted. The pasted-code sign-in stays as the fallback.
- **One command for the session:** `launch.py chain --bundles e263bf28b39afbd4,c1da43eabac2b74c
  --dtype fp16` runs the hold, the measurement on the first bundle, and the main run of each bundle
  in order, each attached. It stops at the first step that fails, whose runtime then waits `--keep`
  minutes, and prints the command that resumes from there (`--attach NAME --dry RUN_ID --bundles
  …`).
- **A G4 from the web UI is adopted (2026-12-06).** The CLI lists every runtime on its account,
  with the proxy URL and token that `colab exec` needs, so launch writes the local record that
  `colab new` would have written for one it has no record of. That covers a G4 the user connects in
  the web UI, on the same account, and one granted after `colab new` gave up (A37), which used to
  be released. Anything else without a record is still released. Once a hold or a step has its
  runtime, it releases any second one every minute, since one session runs at a time (§1).

---

## 7. Colab risks and mitigations

**Status:** agreed 2026-12-05.

R5 lists the Colab behaviors the design must allow for. The table maps each risk to its mitigation
and to what it can still cost. One gap turned up and is closed by the reaper below.

| Risk | Mitigation | Remaining cost |
|---|---|---|
| The job hangs, or the kernel dies | The watchdog thread (§6), the reaper (below) and the Mac backstop (§6) | about 20 min of G4, 2.9 CU |
| The runtime is lost mid-run (A32) | A new session starts from zero (§5); the gate keeps a 1.2 margin (§4) | one more run, by projection at the live rate (§2, A38): about 8 CU in bf16 and 22 CU in fp32 for the first bundle, 22 and 78 CU for the context-arm bundle |
| No G4 can be had (A1, A23, A37) | `launch` retries `colab new` with backoff (5 min doubling to 30, or to `--retry-cap-min`) and gives up after 2 h by default (`--wait-gpu`); each request may wait 15 min instead of the CLI's 120 s, and a G4 that Colab assigns after the CLI gave up, or that the user connects in the web UI, is adopted (§6). It never switches GPU type by itself; the fallback is decided with ADR-010 (§1) | delay only |
| The session's time limit or the compute-unit balance runs out (A2) | The gate and the guard, with the balance and rate read from `colab usage` (§4, §5) | none |
| The image changes between sessions (A11) | `env_check` records versions; preflight re-checks the golden and re-measures speed on the first unit, so an incompatible library fails there (§4) | one failed preflight, about 1 CU |
| A batch runs out of GPU memory on a new image | The sweep keeps memory under 80 % (§4); running out raises a Python exception, which ends through `finally` (§6) | as for a lost runtime |
| Hugging Face is slow or rate-limited (A16, A17) | Longer timeouts and backoff on 429; the dry run's io step measures the download, and the projection includes it (§4) | idle GPU while each vintage loads; above 1 min per vintage, the next one is fetched while the current one is scored |
| Drive is slow or fails (A7, A29) | Committer backoff; scoring waits once 2 outputs are queued (§5); every Drive call has a timeout (§6) | Drive unreachable for more than about 20 min stops the run, which then starts again from zero |
| A runtime left over from earlier keeps billing | `launch` runs `colab sessions` first and allocates nothing while any runtime is listed, which also keeps to one session at a time (§1); it checks again at the end | none |
| The CLI changes or breaks (A21, A27) | CLI 0.8.0 pinned on the Mac; success read from Drive (§6); the web UI runs the same job file (R8) | none |
| The VM disk fills (R6) | Weights deleted per vintage; at most 2 unconfirmed outputs; free space checked before writes and measured in the dry run (§4, §5) | none |
| The bundle is not fully uploaded | `stage` checks every unit's Drive checksum before any GPU work (§2, §3) | about 0.3 CU |
| A step needs a fix in the middle of an attended session (§6) | Steps attach to one held runtime; a failed step waits in its cell for the fixed run (`KEEP_ON_FAIL_MIN`); a restart is never used to stop a job (A40) | the minutes until the fix, at 12.35 CU/h (A38) |

`launch` needs someone at the Mac for about a minute at the start, since the runtime's Drive
sign-in asks for a pasted code (A30, A36). After that the run needs nobody.

### The reaper

**The gap.** A hung execution still counts as the kernel executing, so the runtime stays alive
(A22), and on Pro+ the idle timeout starts only once code stops running (A2). A hung job with
nothing to stop it would bill until the session's limit or until the balance runs out: 12 h of G4
is about 105 CU, 24 h about 209 CU (A3). The watchdog thread (§6) cannot act while the main thread
holds the GIL inside native code, or once the kernel process has died. The Mac backstop acts only
while the Mac is awake, and a MacBook sleeps when its lid is closed.

```
VM
  kernel  job: after each batch, wait step and drain step ──► /content/.heartbeat   (time, run_id, keep_until, release)
  reaper  its own process session, started once per VM by open_run
          every 10 s: release set, or heartbeat older than 20 min and now > keep_until
                      → line to /content/reaper.log → POST http://$TBE_RUNTIME_ADDR/unassign   (A9)
```

```python
def start_reaper(stale_min: int = 20) -> None:
    # subprocess.Popen(start_new_session=True) plus a pid file: one reaper per VM. It lives on if the
    # kernel hangs, holds the GIL, dies or restarts, and it ends with the VM. It runs no job code and
    # sends the request that runtime.unassign() sends (A9). Without TBE_RUNTIME_ADDR, no reaper.

def heartbeat(run: Run, keep_until: float = 0, release: bool = False) -> None:
    # Writes /content/.heartbeat through a temporary file and a rename. After a failure, finish (§6)
    # sets keep_until to now + KEEP_ON_FAIL_MIN; the next job's heartbeats reset it. release asks the
    # reaper to act at once: the measurement session's test.
```

The reaper looks every 10 s rather than every minute, so that the measurement session's test, which
waits 60 s for the release, is not decided by the reaper's timing; a look reads one small file.

**Choices:**
- **A process of its own, not a thread.** It acts whatever state the kernel is in, and needs
  nothing from the Mac. The job itself still runs as a kernel execution (R8); the reaper runs no
  job code.
- **Why another process can release the runtime.** `runtime.unassign()` is a POST without
  credentials to the address in `TBE_RUNTIME_ADDR` (A9), and the reaper inherits that variable
  from the kernel. This was read from the source, not run, so it is tested before any main run:
  - in stage 0, on the Mac, against a local stand-in for that address, with a short staleness
    limit;
  - at the end of the measurement session, which asks the reaper to release the runtime. If the
    job is still alive 60 s later, the reaper failed: the job records that in `outcome.json` and
    releases the runtime itself. The main run then relies on the Mac backstop, and the Mac has to
    stay awake.
- **Three layers, one case each.** The watchdog thread stops a job whose main thread is stuck in a
  healthy process, and still writes `outcome.json`. The reaper releases a runtime whose kernel is
  dead or holds the GIL. The Mac backstop releases a runtime whose own release request failed.
  What the reaper leaves unconfirmed belongs to a run that starts again from zero (§5), as after
  any failure (§6).
- **20 min, as for the Mac backstop.** A live job writes a heartbeat after every batch and inside
  every wait loop, and so does the watchdog's own stop while it drains. Only a job that has made no
  progress at all for 20 min is ended.
- **`KEEP_ON_FAIL_MIN` lives in the reaper.** `finish` (§6) writes `keep_until` into the heartbeat;
  the watchdog thread only stops stalled jobs. Working in the runtime by hand for longer than
  20 min after a job also needs `KEEP_ON_FAIL_MIN`, or the reaper stopped.

---

## 8. Proposed ADR entries

**Status:** agreed 2026-12-05 and brought up to date on 2026-12-06 (same-session steps, fp16, the
new main bundle); final, for the main session to merge into `decisions.md`: the first block as an
amendment at the end of ADR-013, the second as a new entry under the next free number (ADR-020
when this was written). ADR-010 needs nothing from here: the main session recorded its numerics,
fp16, on 2026-12-06 from the measurement in §4, and the GPU fallback is named in the ADR-013
amendment below.

```markdown
**Amendment (2026-12-05, user): G4, driven by the Colab CLI; Drive through its API; HF transformers.**
Designed in `colab.md` §1–§7.
- **GPU: G4** (RTX PRO 6000 Blackwell Server Edition, 96 GB), one session at a time. Throughput
  comes from larger batches, not parallel sessions. What to do when no G4 can be had is decided
  with the numerics (ADR-010).
- **Control: the Colab CLI** (`google-colab-cli`, version pinned), with the web UI as a fallback
  that runs the same job file. Success is read from the outputs on Drive: release 0.8.0 exits 0
  even when the job raises.
- **Storage: the Drive API; Drive is never mounted.** Each output is confirmed by the checksum
  Drive reports before its local copy is deleted.
- **Engine: HF transformers from the Colab image; no vLLM.**
- **Unattended by default.** After the Drive sign-in at the start, a run needs nobody. The job
  releases the runtime itself, after a failure too, with no grace period; a reaper process on the
  VM and a backstop on the Mac release a hung or dead one.
- **One held session for the measurement and every bundle (2026-12-06, user).** One allocation
  and one sign-in serve every step; each step attaches to the held runtime, and a finished or
  failed step waits in its cell for the next one. When someone watches, a failed step keeps the
  runtime for a fix and a rerun in the same session (`colab.md` §6).

**Why:**
- **G4.** By projection from datasheet peaks and a third-party rate table (`colab.md` Appendix A),
  it costs about as much per token as L4 and the A100 in bf16, and in fp32 about 1.3× L4 and a
  quarter of the A100 or less. It is about four times faster than L4 or more, so a run fits in one
  session (ADR-020) in every dtype, and its 96 GB holds large batches. With ADR-010 then open
  between fp32, bf16 and fp16, G4 kept all three affordable. The measurement (`colab.md` §4)
  replaced these projections: about 21,800 tokens/s in fp32 and 100,000 in bf16 and fp16. The
  rate itself was 12.35 CU/h on 2026-12-05, 42 % above the table's (`colab.md` A38).
- **One held session.** Getting a G4 took from half an hour to hours on 2026-12-05 and 2026-12-06,
  and each allocation needs someone for the sign-in; a held runtime costs its idle minutes, which
  is less than another queue.
- **CLI.** It runs a versioned local file on the runtime's kernel and reads the compute-unit
  balance and rate; the browser is needed only to sign in. `colab auth` hangs in releases 0.8.0
  and 0.8.1, so launch signs the runtime in with a cell of its own (`colab.md` §6, A36).
- **Drive API.** The mount cannot confirm one file: only a flush of everything confirms, and the
  flush ends the mount. Inside `colab exec`, `drive.mount()` cannot get its consent answered.
- **HF, not vLLM.** The workload is prefill only, where vLLM's strengths (continuous batching, a
  paged KV cache, CUDA graphs for decoding) do not apply. Installing vLLM would replace the image's
  torch in every session, and the provisional bf16 default needs a frozen batch layout (ADR-010),
  which vLLM's scheduler does not give. vLLM can score label tokens directly, so this is about
  environment and numerics, not capability; it is reconsidered only if the measured cost exceeds
  the budget. The reason given above, "CUDA, which enables vLLM", no longer applies; ADR-001's
  choice of DatedGPT stands on its other reasons.
```

```markdown
## ADR-020: Scores compared in one contrast come from one Colab session

**Decided (2026-12-05, user):**
- A scoring run finishes within one Colab session. Before it starts, a preflight on the GPU shows
  that it fits in the session's remaining time and in the compute-unit balance, with a 1.2 margin.
- A run whose runtime is lost starts again from zero in a new session, in every dtype. The
  unfinished run never enters the study; it only measures the difference between sessions, an
  input to ADR-010.
- Every contrast (ADR-002, ADR-005) compares scores from one session, in every dtype, so a bundle
  holds every arm its contrasts compare. The context-arm bundle holds ctx_none, ctx_top5 and
  ctx_placebo and is scored in one session (ADR-005 amendments of 2026-12-05).

**Alternatives:**
- Resume a lost run in a new session. It saves up to one run, but vintages scored in different
  sessions, possibly on a changed Colab image, would carry that difference into the contrast.
- In fp32, compare against scores from an earlier session. It saves scoring an arm again, since
  batching did not move fp32 scores at all; but the contrast then joins two sessions, and cuBLAS
  does not promise bit-identical results across toolkit versions (`colab.md` A34).

**Why:** In bf16, and less in fp16, scores depend on the GPU type, the batch layout and possibly
library versions: batching alone moved label probabilities by up to 0.031 in bf16 and 0.006 in
fp16, and not at all in fp32 (`verified-facts.md` §4). The Colab image changes about weekly
(`colab.md` A11), so two sessions can differ in environment. Within one session the environment
is fixed and the batch layout frozen, so a difference between vintages comes from the vintages.
One rule for every dtype also keeps one run folder per contrast, which is what `collect_scores`
reads. The rule costs at most one more run when a runtime is lost: in fp16 (ADR-010), at the
measured speed and the G4 rate of 2026-12-05 (`colab.md` A38), about 11 CU for the main bundle and
22 CU for the context-arm bundle.
```

---

## Appendix A. Platform facts (checked 2026-12-01; A24–A30 on 2026-12-02; A31–A39 on 2026-12-05; A40–A41 on 2026-12-06)

Facts only, paraphrased from the sources listed at the end. Nothing here is a design choice.
Numbers stay fixed once cited, so a fact added later takes the next free number in its section.

### Colab service

- **A1. Limits are unpublished and change.** Idle timeouts, the maximum VM lifetime and the GPU
  types on offer all vary over time, and Colab does not publish them. [faq]
- **A2. Session length.** In general a notebook runs for at most 12 hours. Pro+ allows up to
  24 hours of continuous execution while compute units last, and its idle timeout applies only
  after code stops running. Running out of compute units terminates the backend, and the account
  falls back to free-tier policies. [faq]
- **A3. Compute-unit rates are not published by Google.** The notebook's Resources panel shows
  the live rate. A third-party table (checked 2026-03-10) gives, in units per hour: T4 1.19,
  L4 1.71, A100 40 GB 5.40, A100 80 GB 7.52, G4 8.71; the H100 was not measured. Its author notes
  that the rates fluctuate. 100 units cost $10. [mccormick]
- **A4. VM disk.** Buying Drive storage does not enlarge the VM disk; a Colab Pro subscription
  does. The disk size itself is not published. [faq]
- **A32. Each runtime is a private VM with a limited life.** Code runs in a virtual machine
  private to the account. Virtual machines are deleted when idle for a while, and the Colab
  service enforces a maximum lifetime. The FAQ does not say outright what happens to files on the
  VM disk. [faq]
- **A38. The live G4 rate.** On 2026-12-05, with one G4 runtime assigned, `colab usage` showed
  "Usage rate: 12.35/hr": 12.35 compute units per hour, 42 % above the third-party figure in A3.
  [colab-cli]

### Drive

- **A5. Mounting needs the browser.** `drive.mount()` asks the frontend for authorization before
  it starts DriveFS, so a tab must be connected when it runs. [drive.py]
- **A6. Large folders fail.** Folders with many items make mounting or reading time out, with
  errors such as `OSError: [Errno 5] Input/output error`. The FAQ's ceiling is about ten thousand
  items per folder, My Drive's root included. [faq]
- **A7. Drive is remote and rate-limited.** Drive data may sit in a distant region. The FAQ
  advises few reads and writes through the mount, and warns that an interrupted move between
  folders can lose the data in transit. Drive enforces per-user and per-file operation and
  bandwidth quotas, so the FAQ suggests copying an archive to the VM and unpacking it there instead
  of making many small reads. [faq]
- **A8. Flushing.** `drive.flush_and_unmount(timeout_ms=…)` (default 24 h) runs DriveFS in
  push-changes-and-quit mode and raises `ValueError` if that exits non-zero. [drive.py]
- **A25. Every mount asks for consent, and in the CLI only `colab drivemount` answers.**
  `drive.mount()` sends an authorization request to the frontend before it checks whether Drive
  is already mounted. In the CLI only `colab drivemount` answers that request: it runs Colab's
  credential propagation and opens the consent page if one is needed. `colab exec` does not
  answer it, so a `drive.mount()` inside a script run by `colab exec` waits until its timeout
  (120 s by default) and fails. Read from the source at v0.8.0 and on `main`; not run.
  [drive.py, colab-cli]
- **A26. Written files wait on the VM disk until DriveFS uploads them.** For Drive for desktop,
  Google documents that files are moved into the local content cache before they are uploaded,
  that clearing the cache before an upload completes loses the file, and that the cache-size
  limit does not apply to files being uploaded. That page covers Windows and macOS. Colab runs
  DriveFS on Linux: `drive.py` sets no cache location and no cache size, only DriveFS's config
  directory (`~/.config/Google/`, on the VM disk) and up to 10 parallel push tasks. Neither
  source gives a way to ask whether one file has been uploaded; `flush_and_unmount()` (A8) waits
  for all pending changes and ends the mount. [dfs-admin, drive.py]
- **A29. The Drive API reports checksums computed by Drive.** For files with binary content, a
  file's metadata carries `md5Checksum` and, when available, `sha256Checksum`. Uploads of up to
  5 MB can be simple or multipart; resumable uploads are for larger files and unreliable
  networks. A quota overrun returns HTTP 403 (user rate limit) or 429, to be retried with
  exponential backoff. `google-api-python-client` 2.202.0 is in the current GPU image.
  [drive-files, drive-uploads, drive-limits, backend-info]
- **A33. Trash and delete.** `files.update` with `trashed` set to true moves a file to the trash.
  A trashed file can be restored within 30 days, after which it is deleted automatically.
  `files.delete` deletes a user-owned file permanently, without the trash. The pages checked do
  not say whether names must be unique within a folder. [drive-delete]
- **A39. Resumable uploads need googleapiclient's own HTTP object.** Between the chunks of a resumable
  upload, Drive answers HTTP 308. A plain `httplib2.Http` counts 308 as a redirect and raises
  `RedirectMissingLocation`, as it did in the measurement session of 2026-12-05 on a 20 MB upload.
  `googleapiclient.http.build_http()` takes 308 out of httplib2's redirect codes; checked with
  google-api-python-client 2.203.0 and httplib2 0.32.1. Simple uploads, up to 5 MB, never meet it.
  [googleapiclient/http.py]
- **A30. Drive API credentials on Colab.** `auth.authenticate_user()` sets up Application Default
  Credentials, and returns at once when valid ones exist.
  - With `USE_AUTH_EPHEM=0` it runs `gcloud auth login --enable-gdrive-access`, which prints a URL
    and reads back a pasted code.
  - With `USE_AUTH_EPHEM=1` it asks the frontend instead.
  - `colab auth`, present in 0.8.0, runs the first form and relays the prompt to the local
    terminal, with a 10-minute limit; but the answer never reaches the runtime (A36).
  - In the first form, `_gcloud_login()` runs `gcloud auth login --enable-gdrive-access
    --no-launch-browser`, reads the code with `input()` and writes it to gcloud's stdin.

  [auth.py, colab-cli]

### Runtime control

- **A9. `google.colab.runtime.unassign()`** sends a POST to the runtime-management service at
  `$TBE_RUNTIME_ADDR/unassign` and raises `RuntimeManagementError` on a non-200 reply. It then asks
  the frontend to disconnect without waiting for an answer, so it does not depend on the browser
  replying. The request is a plain `httplib2` POST to `http://$TBE_RUNTIME_ADDR/unassign`, with no
  credentials or headers. Read from the source; not run. [runtime.py]

### Runtime image

- **A10. Current GPU image** (backend-info commit `0cadcd7`, 2026-11-20): Ubuntu 24.04.4,
  Python 3.13.16, torch 2.14.1+cu130, transformers 5.23.0, tokenizers 0.23.3, safetensors 0.8.0,
  huggingface_hub 1.33.0, hf-xet 1.8.0, accelerate 1.16.0, pyarrow 23.0.1, pandas 2.2.3,
  numpy 2.4.6, triton 3.8.0. The repository warns that its lists may lag production by a day or
  two. On 2026-12-02 (commit `abd32bf`) transformers moved to 5.24.0; the rest is unchanged.
  [backend-info]
- **A11. The image changes often.** It moved to Python 3.13 on 2026-08-19, to Ubuntu 24.04 on
  2026-09-04 and to CUDA 13 in late September; torch went from 2.11.0 to 2.14.1 on 2026-11-04.
  [backend-info history]
- **A12. Past runtime versions can be pinned** under Runtime → Change runtime type → Runtime
  version. Connecting takes 2–3 minutes longer, and a version stays available for one year. The
  FAQ's default advice is the latest runtime plus explicit installs. Versions offered now: 2026.10,
  2026.07, 2026.04, 2026.01. The 2026.10 GPU image has torch 2.11.0+cu130 and transformers 5.20.2
  (commit `aaf59a1`). [rt-faq, backend-info]

### GPUs

NVIDIA datasheet figures, dense (no sparsity):

| GPU | FP32 | TF32 tensor | BF16 / FP16 tensor | Memory, bandwidth |
|---|---|---|---|---|
| T4 | 8.1 TFLOPS | — | FP16 only: 65 TFLOPS | 16 GB; 320+ GB/s |
| L4 | 30.3 TFLOPS | 60 TFLOPS | 121 TFLOPS | 24 GB; 300 GB/s |
| A100 80 GB (PCIe / SXM) | 19.5 TFLOPS | 156 TFLOPS | 312 TFLOPS | 80 GB; 1,935 / 2,039 GB/s |
| G4 = RTX PRO 6000 Blackwell Server Edition | 120 TFLOPS | 234 TFLOPS (printed) | 1,000 TFLOPS (printed) | 96 GB; 1,597 GB/s |

- The L4 page prints its tensor figures with sparsity (120 and 242) and states that dense figures
  are half of those.
- The RTX PRO 6000 page does not say whether its tensor figures include sparsity.
- The T4 page lists no TF32 or BF16 mode.
- Google Cloud's G4 machine series uses the RTX PRO 6000 Blackwell Server Edition. The Colab UI
  says only "A100", while Google Cloud offers both A100 40 GB and A100 80 GB.

[nv-t4, nv-l4, nv-a100, nv-rtxpro, gce-gpus]

### CUDA libraries

- **A34. When cuBLAS results repeat bit for bit.** By design, every cuBLAS routine of one toolkit
  version gives bit-wise identical results on every run on GPUs with the same architecture and the
  same number of SMs. This is not guaranteed across toolkit versions, nor when several CUDA streams
  are active or fixed-point emulation is used. With several streams, a separate workspace per
  stream restores it, for example by setting `CUBLAS_WORKSPACE_CONFIG` to `:16:8` or `:4096:8`.
  Routines run with atomics (`cublasSetAtomicsMode`) are not bit-wise reproducible. [cublas]

### vLLM

- **A13. Install footprint.** vLLM 0.34.0 (2026-11-16) pins `torch==2.14.0` and
  `transformers>=5.16.1,<5.23.0`. Its default wheels are built for CUDA 12.9 (12.8 and 13.0
  variants are published), and its docs recommend a fresh environment because the compiled
  kernels are tied to one torch build. On the A10 image, installing it replaces torch and
  downgrades transformers. [pypi-vllm, vllm-install]
- **A14. Determinism.** vLLM does not guarantee reproducible results by default. Batch invariance
  (`VLLM_BATCH_INVARIANT=1`) is in beta, needs compute capability 8.0 or higher, has been validated
  on Llama 3 models but not on DatedGPT, and may cost throughput. Even with it, results reproduce
  only on the same hardware and the same vLLM version. [vllm-bi, vllm-repro]
- **A15. Scoring chosen tokens.** `SamplingParams(prompt_logprob_token_ids=…,
  prompt_logprob_start=…)` returns the log-probabilities of caller-chosen token IDs at prompt
  positions from one prefill. [vllm-tokenlp]
- **A31. Scoring the next token.** `SamplingParams(logprob_token_ids=[…])` returns the
  log-probabilities of up to 128 caller-chosen token IDs at each generated position, besides the
  sampled token; with `max_tokens=1` that is the next-token distribution after the prompt. By
  default these are raw log-probabilities, taken before any logit processor
  (`logprobs_mode="raw_logprobs"`). [vllm-sp, vllm-model]

### Hugging Face Hub

- **A16. Downloads.** `revision=` needs the full 40-character commit hash.
  `HF_HUB_ENABLE_HF_TRANSFER` is deprecated: every transfer now goes through hf-xet, whose fast
  mode is `HF_XET_HIGH_PERFORMANCE=1`. With `HF_HUB_OFFLINE=1`, no HTTP calls are made once files
  are cached. Download and metadata timeouts default to 10 s (`HF_HUB_DOWNLOAD_TIMEOUT`,
  `HF_HUB_ETAG_TIMEOUT`). [hf-env, hf-download]
- **A17. Rate limits** are counted over 5-minute windows. File-resolve requests: 3,000 for
  anonymous users (per IP), 5,000 for free accounts, 12,000 for PRO. Exceeding a limit returns
  HTTP 429. [hf-rate]
- **A28. Where downloads land.** The cache root is `HF_HOME` (default `~/.cache/huggingface`),
  with model files under `$HF_HOME/hub` and Xet data under `$HF_HOME/xet`. The Xet chunk cache
  is off by default (`HF_XET_CHUNK_CACHE_SIZE_BYTES=0`). Xet downloads are stored once in a
  shared blob store under the cache directory and symlinked into each repository's cache. With
  `local_dir=`, files are written into that folder, plus a small `.cache/huggingface/` metadata
  folder. [hf-env, hf-download]

### DatedGPT-instruct repositories

From the Hugging Face model API.

- **A18. One tokenizer for all vintages.** `tokenizer.json`, `tokenizer.model` and
  `chat_template.jinja` are byte-identical across all 12 vintages. `config.json`,
  `tokenizer_config.json`, `special_tokens_map.json` and `generation_config.json` are identical in
  the four vintages compared (2013, 2018, 2022, 2024).
- **A19. Revisions to pin.** Every `model.safetensors` is 2,690,871,976 bytes, and every repository
  was last modified on 2026-10-14. The 2013 hash matches `verified-facts.md` §4.

  | Vintage | Revision (`main` on 2026-12-01) | `model.safetensors` SHA256 |
  |---|---|---|
  | 2013 | `c4288c4680c3d82b0aa14ebe95c91d92c8a6668e` | `09bc26a68acefd3ee01cc89423996e750ce09c3679ab3a0101048880111f7ee7` |
  | 2014 | `b94000747ef97dd9ab71a66c7ef6f7e2d29e853c` | `37f407cc7b6e913ab94807ab75b18b29343893327e236b4dbcb4842675c6984a` |
  | 2015 | `09dcadf9e2c091ec5b9ab5edf58c284cd3250469` | `878785b86c00222caee9077cedda7ddcd3a02ef5da3eca065cdda4584dc4b560` |
  | 2016 | `8d66e16b20f44fa6c0fb6083f91789af1523a989` | `dd5770063bb783ae16f55700975f8929fe14a10277be5a1d5f1d17884663b59f` |
  | 2017 | `aa95ea00fca700811f3d14e9991ef59101182376` | `252f6be0db1887f4ca00fb5071d1962277d46feaab659060d80b448ecae001f3` |
  | 2018 | `05ad5bb33bb859ee5f979cca96812eb5a14384a7` | `9f94803ef83de951f889258a7a0fb8b101e42e5317e85c340c68eb095cc12c59` |
  | 2019 | `a1d6689fd350fff2b969860762b89f25df899f57` | `04a00f5b9d4cd4a8d7b28ded6050fa824fccecda354236b9e058e74ee2e9c84d` |
  | 2020 | `407cf0c746be710a268e0ed54c012d43d0453b6c` | `6e85582d5f8e83c2924dc6ddb928c8ab6c389676e3eb9441347626cfd9e668c3` |
  | 2021 | `ac1b847bf836e2168af1a468f487b1f39e8c75c5` | `9975ff7c7e7d190bbba4aba1c3a3ef61a951ab7c6ab141d24920c56fbe0a2512` |
  | 2022 | `3fde1bcb0e69c363a786c93320e76b32d34ea5cc` | `539d8c2e40fe7ff8e35ba310fcad8d55ce77d74df4221c2f872f92ce260eb211` |
  | 2023 | `7314fa3e58a921c9b0cd3e320cf3f44145b94e5c` | `a2791d552d8f5085bf4cd2ced80a5eff748c89841a57eae1cf2292185d6a3e1c` |
  | 2024 | `c69bde89c808adfa97d9ee5830e0b135c58450a1` | `9386ac1eba5a0eeb642e54a87ec41a1ba107301a6cb58f79d88b4bd8d16f4b6c` |

- **A20. The tokenizer is LLaMA's.** `tokenizer.model` is byte-identical to LLaMA 1's and
  Llama 2's (SHA256 `9e556afd…d347`); LLaMA was released in February 2023. [hf-api, llama]

### Colab CLI

- **A21. Google publishes an open-source Colab CLI.** It is `google-colab-cli` (Apache-2.0,
  repository `googlecolab/google-colab-cli`), for Linux and macOS. The first PyPI release came
  out in May 2026, and the latest is 0.8.0 (2026-11-10). It can:
  - allocate a runtime by accelerator: `colab new --gpu T4|L4|G4|A100|H100`;
  - list and stop runtimes: `colab sessions` lists all of the account's active runtimes, and
    `colab stop` releases one;
  - run local scripts or notebooks on the runtime's kernel: `colab exec`, and `colab run`, which
    allocates, runs and unassigns in a `finally` block;
  - open SSH shells or run one-shot commands over WebSocket: `colab ssh`;
  - move files through the Jupyter Contents API: `colab upload` / `colab download`;
  - mount Drive after a consent step in the browser: `colab drivemount`;
  - report the account's compute-unit balance and current hourly rate: `colab usage`.

  [colab-cli]
- **A22. Liveness follows the kernel.** The backend keeps a runtime alive while its kernel is
  executing or interacting; the CLI runs no keep-alive of its own. [colab-cli]
- **A23. Limits visible through the CLI:**
  - Allocation can fail with HTTP 412 (too many assignments).
  - Concurrent SSH connections per runtime are capped by plan (HTTP 429).
  - `--timeout` on `colab exec` and `colab run` is an idle-output limit: 30 s by default, 0 for
    none. A `colab run` that fails this way also unassigns.
  - The current source has no option to select a past runtime version.

  [colab-cli]
- **A24. File transfer goes through the Contents API.** `colab upload` and `colab download` move
  a whole file as one base64 JSON message, held in memory and written without a checksum; the
  CLI's own design notes flag possible limits for very large files. Neither returns cell output.
  [colab-cli]
- **A27. What `colab exec -f` runs.**
  - A `.py` file is sent as one cell; a `.ipynb` file runs as one execution per code cell.
  - Kernel state persists across `exec` calls in one session.
  - Output streams to the terminal and is recorded in a local history file
    (`~/.config/colab-cli/history/<session>.jsonl`).
  - `--env KEY=VALUE` becomes Python source that sets `os.environ` ahead of the code, and is
    recorded with the code in that history file.
  - In release 0.8.0, `colab exec` exits 0 even when the code raises (discussion 250). The fix
    (PR 278, merged 2026-11-25, with a follow-up in PR 293) is on `main` but not released as of
    2026-12-02.

  [colab-cli]
- **A35. What release 0.8.0 prints, read from its source.** Paths are under `src/colab_cli/` at
  tag `v0.8.0`.
  - `colab sessions` lists every runtime assigned to the account, not only those the CLI created
    (`GET /tun/m/assignments`). One line each: `[name] endpoint | Hardware: X | Shape: Y |
    Variant: Z`, with `?` as the name of a runtime the CLI has no record of. With none it prints
    "No active sessions found on server." It has no machine-readable option. [commands/session.py,
    common.py]
  - `colab usage` prints "Current balance: … compute units", "Usage rate: …/hr" and "Active
    assignments: …", and exits 1 if the figures cannot be fetched. [commands/usage.py,
    consumption.py]
  - `colab new -s NAME --gpu g4` prints "Session READY." on success and exits 1 when the
    allocation is refused (HTTP 412, too many assignments). It retries HTTP 502/503/504 three
    times before failing. [commands/session.py, client.py]
  - `colab auth` is a hidden command: it runs `auth.authenticate_user()` on the runtime, relays
    its prompt to the local terminal, and allows 600 s; the answer is never sent back (A36).
    [commands/automation.py, runtime.py]
  - `colab exec` has an idle-output limit of 30 s by default, 0 for none, and streams output
    live. [commands/execution.py]
  - `colab stop -s NAME` exits 0 even when the session does not exist; there is no `--all`.
    [commands/session.py]
  - The version comes from `colab version` ("Version: …"); there is no `--version` flag.
    [commands/utility.py]
  - Most commands may print an update notice to stdout first, unless `enable_update_check` is
    false in `~/.config/colab-cli/settings.json`. [auto_update.py, state.py]
- **A36. `colab auth` never completes in releases 0.8.0 and 0.8.1.**
  - The CLI's stdin hook passes the kernel's whole `input_request` message to `input()`, which is why
    the prompt appears as a printed message dict, and returns the answer.
  - `jupyter_kernel_client` ignores the hook's return value: it expects the hook to send the
    `input_reply` itself, as its default hook does.
  - So the pasted code never reaches the kernel, and the sign-in waits until the CLI's 600 s run out.
  - The bug is reported as issue 269, open since 2026-11-22. Its fix, PR 326, was still unmerged when
    0.8.1 was released on 2026-12-05.
  - Seen on 2026-12-05: ten minutes after the code was pasted, `colab status` still showed
    `BUSY (automation(auth))`, and `/content/.config` on the runtime held no credentials.

  [runtime.py and jupyter_kernel_client/wsclient.py of the installed 0.8.0; colab-269, colab-326]
- **A37. A slow allocation can outlive the CLI.**
  - `colab new` waits for Colab's answer only as long as the HTTP client's default read timeout,
    120 s, unless `COLAB_CLI_REQUEST_TIMEOUT` is set. The source says: "Slow allocations may
    outlive AuthorizedSession's default read timeout."
  - Seen twice on 2026-12-05: `colab new` failed with `ReadTimeout` after about 9 minutes of
    retries. The second time, Colab assigned the G4 a few minutes later anyway.
  - Such a runtime has no local record: `colab sessions` lists it as `?`, and `colab stop -s NAME`
    cannot name it. `client.unassign(endpoint)`, the call `colab stop` itself makes, released it.

  [client.py, commands/session.py of the installed 0.8.0]
- **A40. `colab restart-kernel` interrupts the running cell first.** On 2026-12-06 it was used to stop
  a measurement session without its release. The job received `KeyboardInterrupt`, took its failure
  path, and unassigned the runtime 2 s later. A restart is therefore no way to stop a job and keep
  the runtime. It is safe only while no job runs, as for the sign-in cell.

  [observed 2026-12-06]
- **A41. The steps of one session share the kernel's environment.** `colab exec --env` sets the
  variables it is given in the kernel's process, and the next `colab exec` on the same runtime
  still sees them. On 2026-12-06 the last step of the chain was sent no `KEEP_AFTER_MIN`, since it
  was 0, and its job took the earlier step's 60. After success it waited for a next step instead of
  running the reaper test. The chain was stopped before its backstop ran, and the step ran again
  with the value sent (§6). Its 71 units were already committed, so it verified them, passed the
  reaper test and released the runtime, 5 min after the first attempt ended.
  - After the reaper's release, the job's own `runtime.unassign()` failed three times with
    `RuntimeManagementError('Unable to request VM unassignment.')`, and `colab exec` lost its
    connection. The runtime was already gone from `colab sessions`, so the release had worked.
  - Model downloads warn that the `HF_TOKEN` secret cannot be read outside the Colab UI. The
    weights are public and download without it.

  [observed 2026-12-06]

### Sources

- [faq] Colab FAQ — https://research.google.com/colaboratory/faq.html
- [rt-faq] Colab past runtime versions FAQ — https://research.google.com/colaboratory/runtime-version-faq.html
- [drive.py] https://github.com/googlecolab/colabtools/blob/main/google/colab/drive.py
- [runtime.py] https://github.com/googlecolab/colabtools/blob/main/google/colab/runtime.py
- [backend-info] https://github.com/googlecolab/backend-info — README; `pip-freeze.gpu.txt` and
  `os-info-gpu.txt` at commits `0cadcd710a` and `aaf59a1929`; `pip-freeze.gpu.txt` at `abd32bf563`
  (2026-12-02); commit history.
- [mccormick] Chris McCormick, "Colab GPUs Features & Pricing", updated March 2026 (third party) —
  https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/
- [nv-a100] https://www.nvidia.com/en-us/data-center/a100/
- [nv-l4] https://www.nvidia.com/en-us/data-center/l4/
- [nv-t4] https://www.nvidia.com/en-us/data-center/tesla-t4/
- [nv-rtxpro] https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/
- [gce-gpus] Google Cloud GPU machine types — https://cloud.google.com/compute/docs/gpus
- [cublas] NVIDIA cuBLAS documentation, section "Results reproducibility" — https://docs.nvidia.com/cuda/cublas/index.html#results-reproducibility
- [colab-cli] https://github.com/googlecolab/google-colab-cli — README, CHANGELOG,
  `docs/01_session_management.md`, `docs/03_file_management.md`, `docs/04_automation_and_utility.md`,
  `docs/05_run_command.md`, `docs/06_ssh_access.md`; PyPI https://pypi.org/project/google-colab-cli/;
  `src/colab_cli/commands/execution.py`, `commands/automation.py`, `runtime.py` and `contents.py`
  at tag `v0.8.0` (commit `6045e34`) and on `main` (2026-12-02); for A35 also `commands/session.py`,
  `commands/usage.py`, `commands/utility.py`, `consumption.py`, `common.py`, `client.py`, `auto_update.py` and
  `state.py` at tag `v0.8.0` (2026-12-05); discussion
  https://github.com/googlecolab/google-colab-cli/discussions/250; PRs
  https://github.com/googlecolab/google-colab-cli/pull/278 and
  https://github.com/googlecolab/google-colab-cli/pull/293
- [colab-269] Colab CLI issue 269, "colab auth never completes" — https://github.com/googlecolab/google-colab-cli/issues/269
- [colab-326] Colab CLI PR 326, "answer the kernel's input_request on the stdin channel" — https://github.com/googlecolab/google-colab-cli/pull/326
- [dfs-admin] Google Workspace Admin Help, "Advanced Drive for desktop configuration", settings
  `ContentCachePath` and `ContentCacheMaxKbytes` — https://support.google.com/a/answer/7644837
- [auth.py] https://github.com/googlecolab/colabtools/blob/main/google/colab/auth.py
- [drive-files] Drive API v3, `files` resource — https://developers.google.com/workspace/drive/api/reference/rest/v3/files
- [drive-uploads] Drive API, "Upload file data" — https://developers.google.com/workspace/drive/api/guides/manage-uploads
- [drive-limits] Drive API, "Usage limits" — https://developers.google.com/workspace/drive/api/guides/limits
- [drive-delete] Drive API, "Trash or delete files and folders" — https://developers.google.com/workspace/drive/api/guides/delete
- [hf-api] Model API, `?blobs=true`, for `datedgpt/datedgpt-2013-instruct`, `huggyllama/llama-7b`,
  `meta-llama/Llama-2-7b-hf`, `hf-internal-testing/llama-tokenizer`
- [llama] Touvron et al., "LLaMA: Open and Efficient Foundation Language Models", arXiv:2302.13971
- [pypi-vllm] https://pypi.org/project/vllm/0.34.0/
- [vllm-install] https://github.com/vllm-project/vllm/blob/v0.34.0/docs/getting_started/installation/gpu.cuda.inc.md
- [vllm-bi] https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/batch_invariance.md
- [vllm-repro] https://github.com/vllm-project/vllm/blob/v0.34.0/docs/usage/reproducibility.md
- [vllm-tokenlp] https://github.com/vllm-project/vllm/blob/v0.34.0/docs/training/prompt_token_id_logprobs.md
- [vllm-sp] https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/sampling_params.py
- [vllm-model] https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/model.py
- [hf-env] https://github.com/huggingface/huggingface_hub/blob/v1.33.0/docs/source/en/package_reference/environment_variables.md
- [hf-download] https://github.com/huggingface/huggingface_hub/blob/v1.33.0/docs/source/en/guides/download.md
- [hf-rate] https://huggingface.co/docs/hub/rate-limits
- Model API, one call per vintage — `https://huggingface.co/api/models/datedgpt/datedgpt-YYYY-instruct?blobs=true`
