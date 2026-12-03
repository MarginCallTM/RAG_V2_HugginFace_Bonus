*This project has been created as part of the 42 curriculum by acombier.*

# RAG against the machine

## Description

This project implements a local Retrieval-Augmented Generation (RAG) pipeline
for answering questions about the provided vLLM 0.10.1 codebase. It indexes
Python, Markdown and text files, retrieves relevant passages with BM25, and
uses `Qwen/Qwen3-0.6B` to generate answers from those passages.

The pipeline preserves source paths and character ranges, validates exchanged
data with Pydantic, and exposes its commands through Python Fire. A local
FastAPI server also exposes retrieval and sourced generation. Retrieval quality
is measured independently from answer quality.

## Instructions

### Requirements and installation

- Python 3.12 (the project currently requires `>=3.12,<3.13`).
- [uv](https://docs.astral.sh/uv/).
- Enough disk space for the corpus, Python dependencies and model cache.
- Internet access for the initial dependency and model downloads.

From the repository root:

```bash
uv sync
# Equivalent Makefile entry point:
make install
```

The lockfile records dependency versions. On Linux and Windows, the current
configuration installs PyTorch from its CUDA 13.0 wheel index; macOS uses the
default package index.
The CLI selects CUDA automatically when PyTorch reports it available,
otherwise CPU. Use `--device cpu` or `--device cuda` with `answer_dataset`.
The HTTP server runs Qwen explicitly on CPU. GPU generation was tested on
an NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB of VRAM. A working NVIDIA driver
is required for CUDA execution; CPU generation is slower.

Place `vllm-0.10.1.zip` and `datasets_public.zip` at the repository root,
then extract them from that directory:

```bash
mkdir -p data/raw data/datasets
unzip vllm-0.10.1.zip -d data/raw
unzip datasets_public.zip -d data/datasets
mv data/datasets/datasets_public/public/AnsweredQuestions data/datasets/
mv data/datasets/datasets_public/public/UnansweredQuestions data/datasets/
```

The dataset archive contains the intermediate directories
`datasets_public/public/`. The two `mv` commands place the question directories
directly under `data/datasets/`, where the CLI examples expect them.
Run these extraction commands once when setting up a fresh clone.

The extracted corpus and question datasets must follow this layout:

```text
data/
├── raw/vllm-0.10.1/
├── datasets/
│   ├── UnansweredQuestions/
│   │   ├── dataset_docs_public.json
│   │   └── dataset_code_public.json
│   └── AnsweredQuestions/
│       ├── dataset_docs_public.json
│       └── dataset_code_public.json
├── processed/                         # Created by index
└── output/                            # Created by search and answer commands
```

Run commands from the project root. Corpus paths must retain the exact
`data/raw/vllm-0.10.1/` prefix used by the reference datasets. Large data files,
model weights and generated outputs are not project submission artifacts.
The model downloads on its first use and is subsequently loaded from the
Hugging Face cache.

### Example usage: complete pipeline

Build the index once:

```bash
uv run python -m src index --max_chunk_size 2000
```

Search the documentation dataset, keeping up to five sources per question:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Measure retrieval with the project's own evaluator:

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5
```

For the official retrieval measurement on Ubuntu, use the supplied
`moulinette.zip` archive. The examples below use the executable name
`moulinette`.

```bash
unzip -n moulinette.zip moulinette-ubuntu
cp moulinette-ubuntu moulinette
chmod +x moulinette
```

Then run the official retrieval evaluation from the repository root:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5 --max_context_length 2000 --threshold 0.80
```

The application never imports or invokes the moulinette. It evaluates source
retrieval, not the correctness of generated answer text.

Generate answers using the saved search results:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions \
  --device auto
```

For code questions, repeat these commands with `dataset_code_public.json` in
place of `dataset_docs_public.json`; use `--threshold 0.50` for the code
moulinette check. Keep the reference dataset under `AnsweredQuestions/`.

`answer_dataset` inherits `k` from its input JSON: it has no `--k` option.
To change the candidate count, rerun `search_dataset` with the desired `--k`.
The prompt may include fewer sources when the token budget is insufficient.
Only sources actually included in the prompt are saved with the answer.

Search and answer one question:

```bash
uv run python -m src search \
  "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" \
  --k 5

uv run python -m src answer \
  "What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?" \
  --k 5
```

The default single-answer output is
`data/output/search_results_and_answer/single_query.json`.

Input and output paths are configurable. For example, `index` accepts
`--raw_dir` and `--processed_dir`; search commands accept `--processed_dir`;
`answer` accepts `--output_path`; and `answer_dataset` accepts `--project_root`
for resolving saved source paths. Batch outputs reuse the input filename.
Separate `AnsweredQuestions` and `UnansweredQuestions` output directories to
avoid overwriting files with identical names. Repeated runs to the same output
path replace the previous result.

For the exact options of any command:

```bash
uv run python -m src answer_dataset --help
```

### Development commands

```bash
make run          # Display the Fire CLI
make debug        # Run the entry point under pdb
make lint         # flake8 and the subject's required mypy flags
make clean        # Remove Python and development caches
uv run python -m pytest -q
```

`make lint-strict` is available as an optional stricter type check; it is not
the mandatory lint target. Development tests cover chunking, source provenance,
retrieval, evaluation, prompt budgeting, answer orchestration and CLI errors.
Many generation-path tests use a fake generator so they do not download weights
or rely on variable language-model outputs. Actual model integration was also
checked with single questions and complete public datasets.

## System architecture

```text
vLLM files → ingestion → format-specific chunking → chunks.json
                                                      ↓
Question(s) → identifier-aware tokenization → BM25 → ranked source locations
                                                      ↓
                              reread passages → budgeted sourced prompt
                                                      ↓
                                  local Qwen → answers and sources JSON
```

| Module | Responsibility |
| --- | --- |
| `src/ingest.py` | Discover `.py`, `.md` and `.txt` files and read UTF-8 text. |
| `src/chunking.py` | Split text while preserving file paths and character offsets. |
| `src/indexer.py` | Build, validate, save and load the chunk index. |
| `src/tokenizer.py` | Extract lexical terms and identifier components. |
| `src/retriever.py` | Build BM25 statistics and rank passages. |
| `src/prompting.py` | Construct sourced messages and select a prefix within the token budget. |
| `src/generator.py` | Load Qwen, select a device and generate answer text. |
| `src/datasets.py` | Orchestrate dataset search and answer generation. |
| `src/evaluation.py` | Calculate recall against reference source ranges. |
| `src/models.py` | Define Pydantic exchange and internal data models. |
| `src/cli.py`, `src/__main__.py` | Expose Fire commands and present expected errors. |

Search outputs follow `StudentSearchResults`; generated outputs follow
`StudentSearchResultsAndAnswer`. Each answer preserves its `question_id`,
question text, included `retrieved_sources` and generated `answer`. Source
ranges use character offsets with an inclusive start and exclusive end.
## Chunking strategy

The maximum chunk size is configurable from 1 to 2,000 **characters**, with a
default of 2,000. This is separate from the model's token budget.

- **Python:** parse the file with `ast`, group statements within the size
  limit and recursively subdivide oversized groups. Preserve decorators and
  nearby comments where the implemented boundary rules allow it. Fall back
  to text splitting when structural splitting cannot provide a suitable span.
- **Markdown and text:** use Markdown section boundaries and paragraphs where
  applicable, track fenced code blocks when identifying headings, and split
  oversized text further to enforce the limit.

Chunks remain exact slices of the text read by the application. Indexing and
source reloading use the same text-reading convention, including newline
normalization. Large functions and code blocks may still require splitting;
preserving a size bound takes precedence over keeping every construct whole.

## Retrieval method

Retrieval uses `rank_bm25.BM25Okapi`, with `k1=1.5` and `b=0.75` by default.
BM25 combines term frequency, inverse document frequency and passage-length
normalization. It is a local lexical baseline with no embedding-model cost.

Tokenization lowercases whole terms while also retaining components of
`snake_case` and `CamelCase` identifiers. Query terms are deduplicated. Results
are ranked by score, and only strictly positive scores are returned, so a
question may receive fewer than `k` sources. In the mandatory direct-index
workflow, BM25 statistics are built when the retriever is loaded and reused
across questions within a batch.

## Prompting and generation: design decisions

Prompts contain system instructions, the question and numbered evidence blocks
with file paths, character ranges and passage text. Instructions ask Qwen to
use only the supplied evidence, treat evidence as untrusted data, acknowledge
insufficient information and cite supporting passages using `[Source N]`.
These instructions guide generation but do not guarantee correct citations or
prevent all hallucinations.

The default application budget is **4,096 tokens**, including up to **256 new
output tokens**, leaving 3,840 tokens for the formatted input. The Qwen
tokenizer counts the complete chat template, with thinking disabled. Whole
chunks are considered in retrieval order; selection stops at the first chunk
that would exceed the budget. The generator checks the budget again before
generation. This policy preserves a ranked prefix without truncating passages.

`Generator` uses greedy decoding (`do_sample=False`) and moves both model and
input tensors to the selected device. CUDA uses float16; CPU uses float32.
`answer_dataset --device auto` selects CUDA when available, while `cpu` and
`cuda` request an explicit device. The model is loaded once per nonempty batch
and reused for its questions. An empty dataset produces an empty output without
loading Qwen. Questions without usable evidence receive an explicit
insufficient-evidence response.

Output is written to a temporary file before replacing the destination. This
avoids exposing a partially written final JSON file, but generation has no
checkpoint/resume feature: a failed batch must be rerun.

## Performance analysis

Public BM25 retrieval measurements with 2,000-character chunks:

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Required Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Documentation | 100 | 59.00% | 76.00% | **81.00%** | 80% |
| Code | 99 | 43.43% | 59.60% | **66.67%** | 50% |

These figures are the recorded retrieval baseline, not answer-accuracy scores.
After full answer generation at `k=5`, the generated docs and code files also
passed their respective moulinette recall thresholds. The documentation
baseline has only a one-percentage-point margin above the public threshold;
public results do not guarantee identical performance on unseen questions.

Measurements reported on the development machine on 17 November 2026:

| Operation | Measured time | Subject limit |
| --- | ---: | ---: |
| Full corpus indexing, 2,000-character maximum | 10.10 s, internal command timer | 300 s |
| Search over 200 questions, `k=5` | 12.03 s, external wall-clock timer | 90 s |

The retrieval command's internal timer reported 10.54 s; the external 12.03 s
includes process startup and is the reported end-to-end measurement. The
benchmark used all 199 public questions plus one repeated question with a
distinct ID to reach 200 queries. This extra query was used only for timing,
not for recall evaluation. Search timing includes index loading, BM25
construction, retrieval and JSON output; it excludes Qwen generation.
The Lenovo CPU rerun on 3 December 2026 used the same chunk size and question
counts. The 200-query timing input again used all 199 public questions plus
one repeated question with a unique ID, kept out of recall evaluation.

| Lenovo CPU operation | Wall time | Peak RSS | Subject limit |
| --- | ---: | ---: | ---: |
| Index 1,969 files into 16,736 chunks | 8.95 s | 740 MiB | 300 s |
| BM25 search over 200 questions at `k=5` | 14.77 s | 825 MiB | 90 s |

These are individual benchmark runs. The subject specifies no numerical
answer-generation time limit.

A separate Lenovo run with `--max_chunk_size 1500` produced 21,909 chunks.
At `k=5`, BM25 reached 82.00% recall on docs and 68.69% on code, compared
with 81.00% and 66.67% at the 2,000-character default. The alternative was
tested on the same public datasets with the supplied moulinette.

### Answer quality and limitations

Manual inspection matched five code questions by `question_id` against the
reference answers and inspected the supplied passages. It revealed both
retrieval and generation limitations:

- Missing precise evidence can lead to an incorrect generalization or a useful
  abstention instead of the requested answer.
- Qwen can identify the correct configuration flag but invert its conditional
  behavior even when the relevant code is present.
- A correct value may be justified with a passage from the wrong function.
- An otherwise correct answer may omit details shown in the evidence.

This small consecutive sample is diagnostic, not an answer-accuracy estimate.
Exact text equality with the reference is not an appropriate correctness
metric: equivalent wording is acceptable, while a changed condition or API
name can make a similar-looking answer wrong. Retrieval recall, factual
correctness and grounding must be checked separately. Qwen's small size and
the 256-token output cap also limit reasoning and completeness.

## Challenges faced

- **Matching natural language to code identifiers:** retaining both complete
  identifiers and their components improves lexical matching without discarding
  exact API names.
- **Preserving source provenance:** keeping exact paths and character ranges
  makes retrieved evidence traceable and compatible with the reference grader.
- **Separating characters from tokens:** chunk limits are enforced in characters,
  while the complete model prompt is measured with Qwen's tokenizer.
- **Moving generation to GPU:** both model weights and input tensors must use
  the same device; moving only the inputs caused a device mismatch during
  development. Explicit placement and device-dependent dtype resolved it.
- **Checking answers beyond successful execution:** manual inspection exposed
  incorrect reasoning and weak citations that the retrieval moulinette does
  not evaluate.

## Bonus instructions

Optional CPU semantic and hybrid retrievers are also available alongside BM25. BM25
remains the default method and the validated mandatory retrieval baseline.

Run commands from the repository root after installing dependencies and
extracting the supplied corpus as described above. All bonus retrieval and
embedding operations run on CPU. MiniLM may download its weights on first use.
The paths below keep bonus artifacts separate from the mandatory index.

| Bonus | Current status |
| --- | --- |
| 1. Semantic embeddings | Implemented. |
| 2. Hybrid retrieval | Implemented. |
| 3. Incremental indexing | Measured on the full corpus, including unchanged, added, modified and deleted files. |
| 4. Caching | Persistent BM25 and query-result caches measured on the full corpus and all 199 public queries. |
| 5. Local HTTP API | Implemented and exercised with Qwen on the campus Lenovo CPU. |

### Bonus architecture

| Module | Responsibility |
| --- | --- |
| `src/embeddings.py` | Segment chunks by tokens and encode them with MiniLM on CPU. |
| `src/semantic_index.py` | Build, validate, save and load semantic index data and vectors. |
| `src/semantic_retriever.py` | Rank original chunks by their best segment similarity. |
| `src/retrieval.py` | Define the shared search Protocol and select BM25, semantic or hybrid retrieval. |
| `src/fusion.py` | Fuse rankings using weighted Reciprocal Rank Fusion. |
| `src/hybrid_retriever.py` | Retrieve lexical and semantic candidates, then return fused sources. |
| `src/index_cache.py`, `src/lexical_cache_service.py` | Persist, validate and restore BM25 statistics. |
| `src/query_cache.py`, `src/query_cache_service.py` | Identify searches and reuse validated ranked results across CLI processes. |
| `src/api.py`, `src/api_models.py`, `src/api_service.py` | Validate HTTP requests and reuse retrievers and Qwen within the server process. |

### Bonus 1: semantic embeddings

Build the chunk index, then encode its segments with MiniLM:

```bash
uv run python -m src index \
  --raw_dir data/raw/vllm-0.10.1 \
  --processed_dir data/output/bonus/processed \
  --max_chunk_size 2000

uv run python -m src index_semantic \
  --processed_dir data/output/bonus/processed \
  --output_path data/output/bonus/processed/semantic_index.pt \
  --batch_size 32
```

Search one question using cosine similarity:

```bash
uv run python -m src search \
  "Which environment variable sets the maximum allowed wheel size?" \
  --method semantic \
  --processed_dir data/output/bonus/processed \
  --semantic_index_path data/output/bonus/processed/semantic_index.pt \
  --output_path data/output/bonus/results/semantic.json \
  --k 5
```

Expected: ranked original source paths and character ranges with cosine scores.
Vectors are saved in `semantic_index.pt`; subsequent searches encode only the
question, without re-encoding the corpus. MiniLM is still loaded per CLI process.

#### Semantic implementation and additional commands

The semantic retriever uses `sentence-transformers/all-MiniLM-L6-v2`, pinned
to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It uses the existing
Transformers/PyTorch dependencies, without Sentence Transformers or FAISS.
The first use downloads model files if they are not already cached.

Each original chunk is segmented into token windows of at most 256 tokens,
including special tokens, without overlap. This avoids dropping the end of
chunks that exceed the encoder's selected token budget. MiniLM runs on CPU
in float32. Masked mean pooling and L2 normalization produce one 384-dimensional
vector per segment. Query vectors use the same encoder and preprocessing;
questions exceeding the configured token budget are rejected rather than
silently truncated.

Search computes exact dot products, equivalent to cosine similarities for
normalized vectors. Each chunk receives the maximum score of its segments,
so it appears only once in the results. The returned source is the original
chunk, with its exact path and character range. Ties use original chunk order.
There is no positive-score filter in the semantic method: negative similarities
can be returned among the best available results, unlike the BM25 policy.

Build the semantic index after the mandatory `index` command:

```bash
uv run python -m src index_semantic \
  --processed_dir data/processed \
  --output_path data/processed/semantic_index.pt \
  --batch_size 32
```

`--max_tokens` defaults to 256, and `--batch_size` controls the number of
segments encoded together. Semantic indexing is an additional operation; it
does not overwrite `chunks.json`. Index data, encoder settings and vectors
are saved together and validated on loading. Rebuild the semantic index after
changing the corpus or chunk configuration when using this legacy workflow.
For generation-based incremental updates, use `index_incremental` as shown
in the incremental indexing section below.

Search an individual question:

```bash
uv run python -m src search \
  "Which environment variable sets the maximum allowed wheel size?" \
  --method semantic \
  --semantic_index_path data/processed/semantic_index.pt \
  --output_path data/output/experiments/semantic/single_query.json \
  --k 5
```

Search a full dataset:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --method semantic \
  --semantic_index_path data/processed/semantic_index.pt \
  --save_directory data/output/experiments/semantic/full/UnansweredQuestions \
  --k 5
```

Replace `dataset_docs_public.json` with `dataset_code_public.json` for code
questions. Both search commands default to `--method bm25` when omitted.
The selected retriever is reused across questions in a batch. Semantic search
produces the same `StudentSearchResults` JSON contract as BM25; `answer_dataset`
can consume this file without changing its interface. Single-query `answer`
currently still retrieves with BM25. Full semantic answer generation has not
yet been evaluated.

Evaluate the semantic documentation results separately:

```bash
./moulinette evaluate_student_search_results \
  data/output/experiments/semantic/full/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5 --max_context_length 2000 --threshold 0.80
```

For code, replace both dataset filenames and use `--threshold 0.50`.

### Bonus 2: hybrid retrieval

Use the same indexes to combine BM25 and semantic rankings:

```bash
uv run python -m src search \
  "Which environment variable sets the maximum allowed wheel size?" \
  --method hybrid \
  --processed_dir data/output/bonus/processed \
  --semantic_index_path data/output/bonus/processed/semantic_index.pt \
  --output_path data/output/bonus/results/hybrid.json \
  --k 5
```

Expected: a single ranking produced by weighted Reciprocal Rank Fusion.
Hybrid scores are fusion scores, not cosine similarities. Compare source
rankings with semantic search; one question does not establish a recall gain.

For dataset evaluation, save bonus results separately:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --method hybrid \
  --processed_dir data/output/bonus/processed \
  --semantic_index_path data/output/bonus/processed/semantic_index.pt \
  --save_directory data/output/bonus/hybrid/UnansweredQuestions \
  --k 5

./moulinette evaluate_student_search_results \
  data/output/bonus/hybrid/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5 --max_context_length 2000 --threshold 0.80
```

For semantic evaluation, use `--method semantic`, save to a separate directory
and pass that output to the evaluator. For code questions, replace both dataset
filenames with `dataset_code_public.json` and use `--threshold 0.50`.
The supplied Ubuntu moulinette must first be installed as described above.

#### Hybrid implementation and additional commands

Hybrid retrieval combines BM25 and MiniLM rankings with weighted Reciprocal
Rank Fusion (RRF), rather than adding their original, differently scaled scores:

```text
RRF(source) = lexical_weight / (C + lexical_rank)
            + semantic_weight / (C + semantic_rank)
```

Ranks start at one. A method contributes zero when the source is absent from
its ranking. Sources are identified by file path and both character bounds;
duplicates within one method count once, at their first position. Ties use
source path and bounds for deterministic ordering.

The selected configuration in `src/retrieval.py` is:

- `candidate_k=20` per method, expanded to at least the requested final k;
- `rank_constant=0`;
- `lexical_weight=0.65`, `semantic_weight=0.35`.

The loader checks that lexical and semantic indexes contain the same original
chunks before combining them. The two retrievers are loaded once and reused
within a batch. Both run on CPU. These tuning settings are currently configured
in Python, not exposed as CLI flags. BM25 remains the CLI default.

With both indexes already built:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --method hybrid \
  --semantic_index_path data/processed/semantic_index.pt \
  --save_directory data/output/experiments/hybrid/weighted_65_35/UnansweredQuestions \
  --k 5

./moulinette evaluate_student_search_results \
  data/output/experiments/hybrid/weighted_65_35/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5 --max_context_length 2000 --threshold 0.80
```

For code questions, replace the dataset filename in both commands and use
`--threshold 0.50`. Always evaluate the directory written by the current run;
an older output file does not reflect new fusion settings.

Single-query `search` also accepts `--method hybrid`. Saved hybrid source
results use the existing JSON contract and can be passed to `answer_dataset`;
use `--device cpu` for a CPU-only generation demonstration. Generation with
hybrid sources remains to be checked; retrieval scores below do not establish
answer correctness.

### Bonus 3: incremental indexing

Build the first generation in a separate directory. This command creates both
chunk and semantic indexes; it does not require the preceding legacy indexes.

```bash
uv run python -m src index_incremental \
  --raw_dir data/raw/vllm-0.10.1 \
  --processed_dir data/output/bonus/incremental \
  --batch_size 32
```

Expected on the first run: `Building the first generation...`, chunking and
encoding progress, followed by an active generation identifier. Artifacts are
saved under `generations/<id>/`; `current.json` selects the published snapshot.

Run the same command again without changing files. Expected: all tracked files
are reported unchanged, with zero additions, modifications or deletions and
no segment encoding progress. The implementation still loads MiniLM, reads and
hashes source files, and publishes a new generation for an unchanged run.

For a selective-update demonstration, use your editor to make a small change
to one corpus file, keeping a copy of its original content. Run the same
indexing command again. Expected: one modified file; only that file's chunks
and embeddings are rebuilt. Unchanged vectors are retained. Added and deleted
supported files are also detected. Restore the original source afterward and
rerun indexing before evaluating against the supplied reference datasets.

Search the active generation:

```bash
uv run python -m src search \
  "Which environment variable sets the maximum allowed wheel size?" \
  --method hybrid \
  --processed_dir data/output/bonus/incremental \
  --output_path data/output/bonus/results/incremental_hybrid.json \
  --k 5
```

The loader selects matching chunk and semantic files from the active generation.
Search does not automatically scan the source corpus: run `index_incremental`
after source changes. To compare against a complete reconstruction:

```bash
uv run python -m src index_incremental \
  --raw_dir data/raw/vllm-0.10.1 \
  --processed_dir data/output/bonus/incremental \
  --batch_size 32 \
  --force_rebuild=True
```

Expected: `Forcing a full reconstruction...` and encoding of all segments.
Old generations remain on disk. Use `/usr/bin/time -v` for elapsed time
and peak RSS, and `du -sh` on the active generation directory for its size.

#### Full-corpus incremental benchmark on the campus Lenovo

The CPU benchmark used a separate output directory, cached MiniLM weights
and an encoding batch size of 32. The baseline tracked 1,969 files and
contained 16,736 chunks and 31,347 semantic segments. One complete generation
occupied roughly 106–107 MiB on disk.

| Operation | Wall time | Peak RSS | Encoded segments |
| --- | ---: | ---: | ---: |
| Build first complete generation | 383.75 s | 4,311 MiB | 31,347 |
| Update with no file changes | 12.58 s | 1,680 MiB | 0 |
| Add one synthetic text file | 12.35 s | 1,718 MiB | 1 |
| Modify that file | 12.45 s | 1,718 MiB | 1 |
| Remove that file | 12.35 s | 1,658 MiB | 0 |

After removal, the manifest, chunks, segment records and vectors exactly
matched the unchanged-update snapshot. Against an independent full semantic
build, chunk order differed. Matching segments by their source ranges and
segment numbers yielded identical input tokens and vectors across the corpus.
The restored generation also returned the same ordered top-five source ranges
as the standalone indexes for all 199 public questions with all three methods.

### Bonus 4: persistent index and query-result caches

After building the incremental generation, run this search command twice:

```bash
uv run python -m src search \
  "Which environment variable sets the maximum allowed wheel size?" \
  --method bm25 \
  --processed_dir data/output/bonus/incremental \
  --output_path data/output/bonus/results/cached_bm25.json \
  --k 5
```

If no compatible cache exists, the first run shows `Tokenizing` and saves
`data/output/bonus/incremental/cache/bm25/<generation_id>.json`.
The second restores BM25 statistics without corpus tokenization. Source rankings
and scores should be identical. `k` is an upper bound: BM25 returns only chunks
with positive scores. Hybrid search shares the same lexical cache when its
BM25 settings match.

The BM25 index cache stores document lengths, term frequencies, IDF weights and
metadata. On a query-result cache miss, the question still requires tokenization,
scoring and ranking. A different generation selects another cache; incompatible
settings trigger reconstruction. Legacy indexes without `current.json` do not
use these caches.

For recovery testing, locate the active identifier in `current.json`, back up
its cache JSON, then replace that cache's contents with invalid JSON in your
editor. Repeat the search: expect `BM25 cache unusable; rebuilding`, corpus
tokenization and unchanged results. The lexical cache is checked while loading
the retriever, before the query-result cache is consulted. Repeat once more:
the repaired cache should be reused without the warning or tokenization progress.
Modify only the derived cache, not the generation artifacts. Cache write failures
do not prevent searching with newly built statistics.

Query results are stored under
`data/output/bonus/incremental/cache/queries/<sha256>.json`. Each entry contains
the exact question, generation identifier, method, requested `k`, retrieval
settings and ordered scored chunks. Identical repeated searches reuse these
results. The three methods have distinct keys; changing BM25 parameters, the
semantic model metadata or hybrid fusion parameters changes the key as well.
The question is not lowercased or otherwise normalized for cache identity.

Loaded entries are checked for matching identity, finite ordered scores and
valid, nonduplicate source chunks belonging to the selected generation.
Missing, corrupt or incompatible entries trigger normal search and replacement.
Empty result lists are also cached. A cache hit avoids BM25 scoring, semantic
query encoding and/or hybrid fusion as applicable, but the current loader still
initializes the underlying retrievers and MiniLM before checking result entries.
No Qwen responses are cached. Cache capacity and LRU eviction are intentionally
deferred: the subject does not explicitly require them. Old files remain on disk.

For a result-cache corruption demonstration, back up an entry, replace its
contents with invalid JSON in your editor and repeat its exact search. Expect
`Search cache unusable`, recomputation and the same results. The next call should
reuse the repaired entry. Successful hit/miss messages use logging level INFO
and are not shown by default.

#### Full-corpus cache benchmark on the campus Lenovo

The BM25 benchmark used the 16,736 chunks from one active generation. Across
three repetitions with chunks already loaded, the median time was **1.783 s**
to build the BM25 statistics, **0.523 s** to validate and write them, and
**0.359 s** to read, validate and restore the saved statistics. The cache file
was 15.82 MiB. Fresh and restored BM25 produced identical ranked chunks and
scores for all 199 public questions. The operating system's filesystem cache
was left in its normal state.

The query-result benchmark used the same active generation, all 100 docs and
99 code questions, and `k=5`. For each method, the benchmark loaded and
warmed one retriever, measured an uncached pass, then populated an empty
result cache and read it back in a final pass.

| Method | Retriever load | Direct search (199) | Miss and save (199) | Cache hits (199) | Result cache size |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 5.434 s | 11.093 s | 11.487 s | 0.034 s | 1.49 MiB |
| MiniLM | 5.683 s | 5.319 s | 6.150 s | 0.013 s | 1.35 MiB |
| Hybrid | 6.290 s | 13.030 s | 12.779 s | 0.039 s | 1.50 MiB |

All three passes agreed exactly on the ranked chunks and scores for every
question within each method. The BM25 load includes building and writing its
statistics cache. The hybrid load reuses those statistics. The three
search columns exclude loading, warmup and equality checks. Each column
represents one pass, so timing variation affects individual values. A fresh
CLI process still pays the retriever startup cost.

### Bonus 5: local HTTP API

Start the server from the repository root after building the chunk index.
Set `RAG_PROCESSED_DIR` to the directory containing the index artifacts.
The semantic and hybrid methods require a semantic index in that directory.

```bash
RAG_PROCESSED_DIR=data/output/bonus/processed uv run uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Run the requests in another terminal.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/search -H 'Content-Type: application/json' -d '{"question":"What is PagedAttention?","method":"bm25","k":5}'
curl -fsS http://127.0.0.1:8000/answer -H 'Content-Type: application/json' -d '{"question":"What is PagedAttention?","method":"bm25","k":5}'
```

| Route | Successful response |
| --- | --- |
| `GET /health` | `{"status":"ok"}` after startup. |
| `POST /search` | `question`, `method` and ranked `results` with scores. |
| `POST /answer` | `question`, `method`, `answer` and the source ranges included in the prompt. |

Both POST routes accept a nonblank `question`, a `method` of `bm25`
(default), `semantic` or `hybrid`, and integer `k` (1–20, default 5).
Invalid input returns HTTP 422. Expected runtime or file errors during requests
return HTTP 503. The server requires a readable BM25 index at startup.

The server loads BM25 at startup and the other retrievers on first use.
Restart the server after rebuilding or publishing an index so all loaded
retrievers use the same artifacts. Qwen runs on CPU and loads when an answer
request first finds passages. That request can download model files if they
are missing from the local cache. The server reuses the loaded model and
processes one generation request at a time. The prompt has a 4,096-token
total budget, including 256 tokens reserved for generation. With no retrieved
passages, the server returns an insufficient-evidence response without loading
Qwen. It also reports insufficient evidence if no passage fits the prompt.
The default index directory is `data/processed`. When pointed at a directory
with an active generation, the server uses its generation-aware retrieval caches.

On the campus Lenovo, a BM25 request for “What is PagedAttention?” returned
generated text and five source ranges from the full vLLM corpus. The answer
focused on a ROCm backend, so this run verifies the HTTP generation path and
source format. It supplies one observed example of answer quality.

### Bonus retrieval measurements

#### Full public datasets on the campus Lenovo

The 3 December 2026 rerun used Ubuntu 22.04.5, an Intel Core Ultra 7 265,
Python 3.12.13 and the locked dependencies at commit `21f49a1`.
It used the full vLLM 0.10.1 corpus, 2,000-character chunks, MiniLM on CPU
and `k=5`.
`OMP_NUM_THREADS` and `MKL_NUM_THREADS` were both set to 8. Each dataset
was searched in a separate process with the standalone chunk and semantic
indexes. GNU time measured process startup, index loading, search and JSON
output. Recall was scored separately by the supplied Ubuntu moulinette.

| Method | Docs Recall@5 (100 questions) | Docs wall time / peak RSS | Code Recall@5 (99 questions) | Code wall time / peak RSS |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 81.00% | 8.12 s / 825 MiB | 66.67% | 9.16 s / 825 MiB |
| MiniLM | 66.00% | 7.10 s / 1,148 MiB | 41.41% | 6.99 s / 1,155 MiB |
| Weighted hybrid | 83.00% | 14.17 s / 1,349 MiB | 64.65% | 15.10 s / 1,353 MiB |

BM25 and hybrid clear the public mandatory recall thresholds of 80% for docs
and 50% for code. MiniLM alone falls below both thresholds. These are retrieval
scores. The hybrid parameters were selected using the same public datasets.

The Lenovo semantic build reported **394.32 s** for 16,736 chunks in 980
batches of up to 32 segments, including the first MiniLM download and about
6 min 23 s of encoding. The semantic artifact occupies 83.74 MiB.
The subject's five-minute indexing limit applies to the mandatory full-corpus
index. The CPU semantic bonus specifies a working vector index and gives no
separate numerical time limit.

Use GNU time and a separate output directory for each method when repeating
the dataset benchmark.

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 /usr/bin/time -v uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --method hybrid \
  --processed_dir data/output/bonus/processed \
  --semantic_index_path data/output/bonus/processed/semantic_index.pt \
  --save_directory data/output/benchmarks/hybrid \
  --k 5
```

#### Historical hybrid tuning results

Experiments used the same 20 candidates per method, k=5 and the official
moulinette on both public datasets. Candidate retrieval was reused so that
only fusion parameters changed between configurations.

| Rank constant C, equal weights | Docs Recall@5 | Code Recall@5 |
| --- | ---: | ---: |
| 0 | 83.00% | 62.63% |
| 10 | 80.00% | 62.63% |
| 30 | 80.00% | 60.61% |
| 60 | 80.00% | 60.61% |
| 100 | 80.00% | 60.61% |

Holding C=0 and candidate count fixed:

| BM25 / MiniLM weights | Docs Recall@5 | Code Recall@5 |
| --- | ---: | ---: |
| 50 / 50 | 83.00% | 62.63% |
| **65 / 35, selected** | **83.00%** | **64.65%** |
| 80 / 20 | 81.00% | 65.66% |
| BM25 alone, reference | 81.00% | 66.67% |

The selected hybrid configuration meets both mandatory recall thresholds.
Relative to BM25, it improves documentation recall by 2 percentage points but
reduces code recall by approximately 2.02 points. It improves code recall by
2.02 points relative to equal-weight RRF at C=0 while retaining 83% on docs.
BM25 remains the default: hybrid retrieval is not a universal improvement.
Parameters were chosen using public development datasets, without an
independent held-out evaluation; these gains may not generalize.

Experiment summaries and raw evaluation logs are generated under
`data/output/experiments/hybrid/rrf_sweep/` and
`data/output/experiments/hybrid/weight_sweep_c0/`, ignored by Git.
The sweep reused retrieved candidates. The fresh CLI wall times and memory
measurements are in the Lenovo table above.

### Bonus validation

```bash
uv run python -m pytest -q
make lint
```

The final API suite was included in a Lenovo run of 581 passing tests.
Flake8 and mypy also passed on the checkout. The tests emitted the Starlette
TestClient deprecation warning for its `httpx` fallback. Automated cases
use simulated encoders and generators where applicable. The CPU runs
above exercise the real models.

The Lenovo benchmark logs, timing files, scripts and generated results are
kept locally under `data/output/experiments/lenovo_full/`, which Git ignores.

## Resources

- [Python AST documentation](https://docs.python.org/3/library/ast.html): Python
  syntax-tree traversal for structural chunking.
- [Pydantic documentation](https://docs.pydantic.dev/latest/): validated data
  contracts and JSON serialization.
- [Python Fire](https://github.com/google/python-fire): CLI generation.
- [uv documentation](https://docs.astral.sh/uv/): environment and dependency management.
- [rank_bm25](https://github.com/dorianbrown/rank_bm25): BM25 implementation.
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B): model usage
  and thinking-mode configuration.
- [Transformers chat templates](https://huggingface.co/docs/transformers/chat_templating):
  formatting conversations and counting model input tokens.
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html):
  inference, tensors, dtypes and device placement.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401):
  the foundational RAG paper by Lewis et al.

### Use of AI

An AI coding assistant was used as a tutor for interpreting the subject,
explaining BM25, chunking, chat templates, token budgeting and local inference;
proposing code and deterministic tests; diagnosing Python, typing and
CPU/CUDA errors; reviewing generated answers against reference evidence; and
drafting this README. Assistance covered ingestion/chunking, retrieval,
evaluation, prompting, generation, dataset orchestration and CLI integration.
The student integrated code, ran tests and benchmarks, and inspected outputs.
The README was generated with AI assistance from the implemented code and
reported measurements. AI suggestions and model answers require review and
do not replace understanding of the submitted implementation.
