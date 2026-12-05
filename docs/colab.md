# Colab Runbook for LLM Scoring

How the DatedGPT scoring runs (ADR-001, ADR-003, ADR-013) execute on Google Colab without
spending compute units on bugs or losing results.

**Status:** draft. The design is agreed one part at a time, and a part is written here only once
it is agreed. The Requirements section lists what the parts must satisfy. Appendix A holds the
platform facts the design relies on; the parts cite them as A1, A2, … Proposed ADR entries are
collected in §8 for merging into `decisions.md`.

## Parts

1. Seams: what crosses between the Mac, Drive and Colab — *agreed 2026-12-01; control channel
   2026-12-02; Drive I/O 2026-12-05*
2. Packaging and pre-upload checklist — *not started*
3. Environment and inference engine — *not started*
4. Dry run and compute-unit projection — *not started*
5. Main run: work units, resume, flushing to Drive — *not started*
6. Verification and auto-shutdown — *not started*
7. Colab risks and mitigations — *not started*
8. Proposed ADR entries — *not started*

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
- **R8. The control channel must survive changes to the CLI.** These apply whenever the CLI is
  used; whether the CLI or the web UI is the primary channel is still open. [3, 6]
  - Pin the CLI version, and keep the web UI as a fallback that runs the same job file.
  - Judge success from the job's outputs, not from the CLI's exit status: release 0.8.0 exits 0
    even when the job raises (A27).
  - Run the job as a kernel execution, not as a detached process. The job verifies its outputs
    and calls `runtime.unassign()` itself, since the CLI's own teardown may never run (A9, A22).
  - Print progress within the CLI's idle-output limit, or start the job with `--timeout 0` (A23).
  - Authorize the Drive API before the job starts, with `colab auth` or a web cell (A30). The job
    never starts authorization itself: it checks that the credentials work and stops at once if
    they do not.
  - The CLI cannot pin a runtime version (A23), so `env_check` verifies library versions.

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
    # headlines(row_id, date, company, headline[, context])
    #   -> Requests(vintage, arm, prompt_key, input_ids, n_tokens), unique per (vintage, prompt_key)
    #   -> RowMap(row_id, arm, vintage, prompt_key)

def pack_bundle(requests: Requests, spec: PromptSpec, out: Path) -> Manifest:
    # Cut requests into work units and write them with a checksummed manifest.
    # -> units/<unit_id>.parquet (one vintage each, sorted by n_tokens)
    # -> manifest.json (per-unit sha256/rows/tokens, revisions and weight sha256, candidate token ids, code sha256)

# Colab: specified in Parts 3-6
def colab_job(bundle: Path, mode: Literal["dry", "main"]) -> RunDir:
    # -> runs/<run_id>/units/<unit_id>.parquet, one output per input unit
    # -> run.json (dtype, batch layout, GPU, library versions)

# Mac, downstream
def collect_scores(run: Path, manifest: Manifest, rows: RowMap) -> SignalTable:
    # Check every unit against the manifest, join back to rows, normalize over the label set.
    # -> signal_table(row_id, arm, vintage, p_good, p_bad, p_neutral, label_mass, score)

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
  unaffected, and in bf16 one prompt cannot receive two scores from two batch layouts.
- Scores form a cache keyed by `(prompt_key, vintage revision, numerics)`. If the ADR-011 rules
  change, only new keys need scoring.

**Outputs are raw.** For each prompt Colab stores the full-vocabulary log-softmax at the last
position for a candidate-token list, a superset of the labels (e.g. good/bad/neutral and
Good/Bad/Neutral), plus a small top-k. Normalizing, `label_mass` and the score are computed on the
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
  in bf16 the GPU type changes the scores.
- *Agreed 2026-12-05:* every Drive read and write goes through the Drive API, and Drive is never
  mounted. The job checks each file against the checksum Drive reports (A29). Authorization
  happens once per session, before the job: `colab auth`, or in the web UI a cell that sets
  `USE_AUTH_EPHEM=0` and calls `auth.authenticate_user()`, so both channels hold the same kind of
  credentials (A30). DriveFS, its disk cache (A26) and the mount's consent step (A25) drop out.

---

## Appendix A. Platform facts (checked 2026-12-01; A24–A30 on 2026-12-02)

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
- **A30. Drive API credentials on Colab.** `auth.authenticate_user()` sets up Application Default
  Credentials, and returns at once when valid ones exist.
  - With `USE_AUTH_EPHEM=0` it runs `gcloud auth login --enable-gdrive-access`, which prints a URL
    and reads back a pasted code.
  - With `USE_AUTH_EPHEM=1` it asks the frontend instead.
  - `colab auth`, present in 0.8.0, runs the first form and relays the prompt to the local
    terminal, with a 10-minute limit.

  [auth.py, colab-cli]

### Runtime control

- **A9. `google.colab.runtime.unassign()`** sends a POST to the runtime-management service at
  `$TBE_RUNTIME_ADDR/unassign` and raises `RuntimeManagementError` on a non-200 reply. It then asks
  the frontend to disconnect without waiting for an answer, so it does not depend on the browser
  replying. [runtime.py]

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
  - list and stop runtimes;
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
  - In release 0.8.0, `colab exec` exits 0 even when the code raises (discussion 250). The fix
    (PR 278, merged 2026-11-25, with a follow-up in PR 293) is on `main` but not released as of
    2026-12-02.

  [colab-cli]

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
- [colab-cli] https://github.com/googlecolab/google-colab-cli — README, CHANGELOG,
  `docs/01_session_management.md`, `docs/03_file_management.md`, `docs/04_automation_and_utility.md`,
  `docs/05_run_command.md`, `docs/06_ssh_access.md`; PyPI https://pypi.org/project/google-colab-cli/;
  `src/colab_cli/commands/execution.py`, `commands/automation.py`, `runtime.py` and `contents.py`
  at tag `v0.8.0` (commit `6045e34`) and on `main` (2026-12-02); discussion
  https://github.com/googlecolab/google-colab-cli/discussions/250; PRs
  https://github.com/googlecolab/google-colab-cli/pull/278 and
  https://github.com/googlecolab/google-colab-cli/pull/293
- [dfs-admin] Google Workspace Admin Help, "Advanced Drive for desktop configuration", settings
  `ContentCachePath` and `ContentCacheMaxKbytes` — https://support.google.com/a/answer/7644837
- [auth.py] https://github.com/googlecolab/colabtools/blob/main/google/colab/auth.py
- [drive-files] Drive API v3, `files` resource — https://developers.google.com/workspace/drive/api/reference/rest/v3/files
- [drive-uploads] Drive API, "Upload file data" — https://developers.google.com/workspace/drive/api/guides/manage-uploads
- [drive-limits] Drive API, "Usage limits" — https://developers.google.com/workspace/drive/api/guides/limits
- [hf-api] Model API, `?blobs=true`, for `datedgpt/datedgpt-2013-instruct`, `huggyllama/llama-7b`,
  `meta-llama/Llama-2-7b-hf`, `hf-internal-testing/llama-tokenizer`
- [llama] Touvron et al., "LLaMA: Open and Efficient Foundation Language Models", arXiv:2302.13971
- [pypi-vllm] https://pypi.org/project/vllm/0.34.0/
- [vllm-install] https://github.com/vllm-project/vllm/blob/v0.34.0/docs/getting_started/installation/gpu.cuda.inc.md
- [vllm-bi] https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/batch_invariance.md
- [vllm-repro] https://github.com/vllm-project/vllm/blob/v0.34.0/docs/usage/reproducibility.md
- [vllm-tokenlp] https://github.com/vllm-project/vllm/blob/v0.34.0/docs/training/prompt_token_id_logprobs.md
- [hf-env] https://github.com/huggingface/huggingface_hub/blob/v1.33.0/docs/source/en/package_reference/environment_variables.md
- [hf-download] https://github.com/huggingface/huggingface_hub/blob/v1.33.0/docs/source/en/guides/download.md
- [hf-rate] https://huggingface.co/docs/hub/rate-limits
- Model API, one call per vintage — `https://huggingface.co/api/models/datedgpt/datedgpt-YYYY-instruct?blobs=true`
