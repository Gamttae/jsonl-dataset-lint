# jsonl-dataset-lint

Lint the `.jsonl` file you are about to fine-tune on. One command tells you which rows are
malformed, which turns are empty, which samples are duplicated (exactly or nearly), whether
your validation split leaked into training, and how long your samples actually are — before
you spend GPU hours on them.

No dependencies, no API key, no network. Python 3.9+.

```console
$ jsonl-dataset-lint examples/train.jsonl --val examples/val.jsonl --check
jsonl-dataset-lint 0.1.1

Datasets
  dataset          records  valid  invalid  schemas
  train.jsonl      8        7      1        openai-messages 6, prompt-completion 1, instruction-output 1
  val.jsonl (val)  2        2      0        openai-messages 2

Length (chars; est. tokens = chars / 4)
  dataset      turns  p50  p95  max  est p50  est p95  est max
  train.jsonl  23     194  329  329  49       83       83
  val.jsonl    6      160  329  329  40       83       83

Issues (1 errors, 1 warnings)
  ERROR    train.jsonl:5 (record 4, turns[1]) empty-turn           assistant content at turns[1] is empty; shared training rows teach the model to answer nothing
  WARNING  train.jsonl:6 (record 5, turns[1]) role-alternation     turns[0] and turns[1] are both 'user'; strict chat templates reject consecutive identical roles

Duplicates
  train.jsonl  exact: 1 group(s) / 1 redundant record(s); near: 1 group(s) / 1 redundant record(s) at Jaccard >= 0.90
    exact records: train.jsonl:0, train.jsonl:2
    near records: train.jsonl:1, train.jsonl:3

Leakage
  val.jsonl <- train.jsonl  exact 1 pair(s), near 1 pair(s), 1 val record(s)
    val.jsonl:0 ~ train.jsonl:1  similarity 1.00 (exact)
    val.jsonl:0 ~ train.jsonl:3  similarity 0.91 (near)

Result: FAIL - 1 error(s), 1 exact duplicate group(s), 1 near-duplicate group(s), 1 val record(s) leaked into train
$ echo $?
1
```

## Install

```bash
pip install git+https://github.com/Gamttae/jsonl-dataset-lint.git
```

Or run it from a checkout without installing: `python -m jsonl_dataset_lint train.jsonl`.

## What it checks

| Check | Severity | Code |
| --- | --- | --- |
| Line is not valid JSON | error | `invalid-json` |
| Blank line in the file | warning | `blank-line` |
| Top-level value is not an object | error | `not-an-object` |
| Record matches no known schema | error | `unknown-schema` |
| `messages` is not a list / message is not an object | error | `messages-not-list`, `message-not-object` |
| Missing or non-string `role` | error | `missing-role`, `bad-role` |
| Role not valid for the schema (e.g. `system` inside Anthropic messages) | error | `unknown-role`, `system-in-messages` |
| Missing or non-text `content` / `system` | error | `missing-content`, `bad-content`, `bad-system` |
| Empty or whitespace-only turn | error | `empty-turn` |
| Two consecutive `user` or `assistant` turns | warning | `role-alternation` |
| `system` / `developer` turn after the conversation started | warning | `system-not-first` |
| Conversation starts with an assistant turn | warning | `role-order` |
| No assistant turn at all | warning | `no-assistant` |
| Ends on a user/tool turn (normal for eval prompts, truncated for SFT) | warning | `trailing-user` |
| Missing / empty `prompt`, `completion`, `instruction`, `output` fields | error | `missing-*`, `empty-*` |
| Exact duplicate record (after case/whitespace normalisation) | group | — |
| Near-duplicate record (MinHash + LSH, Jaccard threshold) | group | — |
| Validation record also present in train (exact or near) | leakage | — |

Every issue carries the file name, 1-based physical line number, 0-based record index and the
field path, so you can jump straight to the row.

## Supported layouts (auto-detected per record)

```jsonc
// OpenAI chat fine-tuning / chat completions
{"messages": [{"role": "system", "content": "..."},
              {"role": "user", "content": "..."},
              {"role": "assistant", "content": "..."}]}

// Anthropic messages (top-level system, user/assistant only)
{"system": "You are terse.", "messages": [{"role": "user", "content": [{"type": "text", "text": "..."}]}]}

// prompt / completion (either order of keys; "response" is accepted as an alias)
{"prompt": "Summarize: ...", "completion": "..."}

// instruction / output, optional input
{"instruction": "Translate to Korean", "input": "cat", "output": "고양이"}

// ShareGPT
{"conversations": [{"from": "human", "value": "..."}, {"from": "gpt", "value": "..."}]}
```

Mixed files are fine: each row is detected on its own and the schema mix is reported. Force a
single interpretation with `--schema openai-messages|anthropic-messages|prompt-completion|instruction-output|sharegpt`.

## CI gate

```bash
jsonl-dataset-lint data/train.jsonl --val data/val.jsonl --check
```

`--check` exits `1` when the dataset has any error, any exact or near duplicate group, or any
train/val leakage. Add it to a pre-training job before the tokenizer ever runs:

```yaml
- name: Lint training data
  run: |
    pip install git+https://github.com/Gamttae/jsonl-dataset-lint.git
    jsonl-dataset-lint data/train.jsonl --val data/val.jsonl --check
```

Use `--no-near-dup` if you only want exact duplicates, and `--near-dup-threshold 0.95` to make
near-duplicate detection stricter.

## Clean up a file

```bash
jsonl-dataset-lint train.jsonl --fix-out clean.jsonl --fix-merge-roles
```

`--fix-out` drops rows that have errors, rows that duplicate an earlier row, and rows that leak
between train and val (for the file being cleaned), then writes the survivors in the original
order. `--fix-merge-roles` merges consecutive same-role chat messages into one turn (the
repair most chat templates need) while keeping other top-level keys such as `meta`. `.gz`
output is supported. The report still describes the input file, so the exit code of `--check`
reflects what was read, not the cleaned copy.

## Large files: `--streaming`

For corpora too big to hold in memory, add `--streaming`:

```bash
jsonl-dataset-lint huge.jsonl.gz --streaming --check
jsonl-dataset-lint huge.jsonl --streaming --fix-out clean.jsonl --fix-merge-roles
```

Streaming mode makes one pass over the file, line by line. Each line is parsed, validated and
folded into counters, so the original record text never stays in memory:

| What is kept | Cost |
| --- | --- |
| Record counters, schema mix, issues | O(1) per record / O(issues) |
| Exact-duplicate index | one 20-byte SHA-1 per record |
| MinHash signatures (near-dup on) | `--num-perm` x 8 bytes per record (512 B at the default 64) |
| LSH band buckets | band keys plus the index lists built from them |
| Length statistics | one counter per distinct character length, so percentiles stay exact |

The report is the same as the in-memory mode (the test suite asserts the JSON output is
identical), including exact nearest-rank percentiles, duplicate groups and leakage pairs.
`--fix-out` adds a second streaming pass that re-reads the source and rewrites surviving lines
one at a time; the cleaned file is byte-identical to the in-memory path.

Limits specific to streaming:

- Near-duplicate detection still keeps one MinHash signature per record and the band buckets
  built from those signatures. Memory grows with the number of records (and with candidate
  pairs on pathological files where thousands of rows share a prefix), just not with the size
  of the records. `--no-near-dup` removes signatures and bands entirely.
- `--fix-out` reads the file twice (analyse, then rewrite); a file that changes between the
  two passes is not detected.
- Blank lines are counted but not indexed, exactly as in the in-memory mode.

## Output and exit codes

```bash
jsonl-dataset-lint train.jsonl                     # aligned table
jsonl-dataset-lint train.jsonl --format markdown   # or --markdown
jsonl-dataset-lint train.jsonl --format json       # or --json, full issue list
```

| Exit code | Meaning |
| --- | --- |
| 0 | Report produced; gate passed (or `--check` not used) |
| 1 | `--check` gate failed |
| 2 | Unreadable input or invalid arguments |

The JSON output has a stable shape: `files[]`, `val_files[]`, `totals`, `issues[]`,
`leakage[]`, `gate{checked,failed,reasons}`.

## How near-duplicates are found

Each record is normalised (lowercase, whitespace collapsed), split into word 3-grams, and
hashed into a 64-permutation MinHash signature. Signatures are bucketed with banded LSH, and
candidate pairs are confirmed at or above the Jaccard threshold (default `0.90`). Text with
four or fewer words falls back to character n-grams, which also covers unspaced Korean,
Chinese and Japanese. Word n-grams are used because a single inserted word would shift every
following character n-gram and hide an otherwise obvious duplicate.

## Caveats and limits

- **Token counts are estimates.** `chars / 4` is a rough English proxy. CJK and code are
  denser; use your tokenizer when the number has to be exact. The report labels the column
  `est.`.
- **Near-duplicates are lexical, not semantic.** Paraphrases with different wording are not
  caught. MinHash with 64 permutations has a few percent error; a pair at 0.89 may show up as
  0.91 on another run of the same data. Short rows (a few words) cannot be reliably
  distinguished from unrelated short rows.
- **Leakage is checked against the files you pass.** It compares normalised text and near
  duplicates across the named train and val files. It does not look inside tool payloads,
  images, or scores from an embedding model, and it does not know your split logic.
- **Role alternation is a heuristic.** Consecutive `tool` turns, function-call payloads and
  provider-specific roles are left alone. `empty-turn` is an error by design for SFT; eval
  files with intentionally empty answers should be excluded before linting.
- **Large corpora need `--streaming`.** Without it every record is kept in memory (fine for
  typical 10^5–10^6 short rows, not for multi-GB files). `--streaming` keeps counters,
  digests and MinHash signatures instead of text; see the table above. Near-duplicate
  candidate generation can still grow quadratically on pathological files where thousands of
  rows share the same prefix.
- **Record indices are 0-based**, physical line numbers are 1-based. Blank lines are counted
  but not indexed.
- **`--fix-merge-roles` rewrites messages from the parsed turns**, so provider-specific
  fields inside a message (for example `tool_calls`) are dropped for merged rows. Do not use
  it on files that need those fields.

## License

MIT
