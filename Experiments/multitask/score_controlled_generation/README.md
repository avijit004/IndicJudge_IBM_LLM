# Score-controlled multitask candidate generation

Generate new candidate responses with the supplied P0–P5 instructions using
`gemma26b` and `gemma31b`. This is a separate experiment from the original
26B/31B benchmark. Nothing is generated on import.

## Inputs and scale

`--prepare` extracts exactly the 2,000 unique task inputs from
`../judges/data/inputs_4000.json`, including the approved Kannada/Tamil
summarization replacements. It verifies the existing hashes, matches the two
original candidates' task inputs, and strips their responses and identities.
The original candidate responses are excluded from the new generation inputs.

- Same 10 languages: Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi,
  Odia, Punjabi, Tamil and Telugu.
- Same four tasks: QA, causal reasoning, summarization and translation.
- 50 selected inputs per language/task; six generation conditions each.
- **12,000 responses per candidate; 24,000 responses across both candidates.**

Reasoning includes the premise, requested cause/effect, question and both options.
It uses the existing causal reasoning data, not the mathematics experiment.
QA, reasoning and summarization explicitly request the dataset's Indic language,
even if source text/question is English. Translation follows the actual
source/target fields: the selected pairs are Indic-to-English.

## Setup and model identity

Run the Python generators on your Mac; llama-server runs on the remote server.
From your local project root:

```bash
python3 -m pip install -r Experiments/multitask/score_controlled_generation/requirements.txt
python3 Experiments/multitask/score_controlled_generation/generate_gemma26b.py --prepare
python3 Experiments/multitask/score_controlled_generation/generate_gemma26b.py --check-data
python3 Experiments/multitask/score_controlled_generation/generate_gemma31b.py --check-data
```

The prepared `data/inputs.json` is self-contained and already included. Keep the
scripts and dataset on your Mac; they send requests to the server over HTTP and
save responses locally. Paths resolve relative to the scripts, not the shell.
Only model inference runs on the remote server.

`config.json` defaults to temperature 0.7, seed 42, max output 8,192 tokens,
600-second read timeout, three generation attempts and 0.2-second request spacing.
Both model configurations have the same generation settings. Failed generation
retries use the same payload; parameters are not silently changed.

Load the actual weights in llama-server separately. Set a context of at least
32,768 tokens **per slot**. The scripts check `/v1/models`, `/props`,
`/apply-template` and `/tokenize`; they reject requests that cannot fit the
full input plus output allowance. Larger source documents may need more context.

The names `Gemma-4-26B` and `Gemma-4-31B` are configurable **server aliases**, not
proof of the loaded weights or parameter counts. Confirm the actual weights and
fill each model's `provenance` fields in `config.json` before the first run.
The 26B provenance records the GGUF path and Q4_0 quantization from your supplied
server launch command. Fill in the weight checksum, server build and 31B details
when available. No model weights are downloaded by these scripts.

## Preview and pilot

This prints the first selected request without HTTP calls or inference:

```bash
python3 Experiments/multitask/score_controlled_generation/generate_gemma26b.py --dry-run --languages gu --tasks reasoning --prompts P0
```

For the 26B server, use its actual endpoint. The example uses port 8081 to avoid
the port-8080 bind conflict from your server log:

```bash
export SC_GEMMA26B_API_URL="http://172.30.1.83:8081/v1/chat/completions"
python3 -u Experiments/multitask/score_controlled_generation/generate_gemma26b.py --languages gu --tasks qa --limit 6
```

The pilot generates all six conditions for the first pending Gujarati QA input.
Inspect the saved responses; rerun without `--limit` for the full selected scope.
A limited run returns exit status 1 while that selected scope is incomplete.
Use `--show-responses` to print each successful visible response.

## Full runs

With the real 26B model loaded:

```bash
python3 -u Experiments/multitask/score_controlled_generation/generate_gemma26b.py
```

With the real 31B model loaded, set `SC_GEMMA31B_API_URL` to its actual URL. If
you swap models on the same server/port used above, the example is:

```bash
export SC_GEMMA31B_API_URL="http://172.30.1.83:8081/v1/chat/completions"
python3 -u Experiments/multitask/score_controlled_generation/generate_gemma31b.py
```

The defaults expect the server aliases shown in `config.json`. If the loaded
server advertises another alias, set it in the config before running, or pass
`--api-model 'actual-server-alias'` on every pilot, full, resume and check command.
Optional API authentication uses `SC_API_KEY`.

For task/language subsets:

```bash
python3 -u Experiments/multitask/score_controlled_generation/generate_gemma31b.py --languages gu hi bn --tasks qa translation
```

Both model scripts accept the same CLI flags. One process can generate all
tasks/languages for one model. Separate model servers may run concurrently.
Concurrent writers for the same model/output file are rejected.

## Outputs, recovery and validation

Outputs are stored inside this folder by default:

```text
outputs/
  gemma26b_responses.csv
  gemma26b_checkpoint.sqlite3
  gemma26b_run.json
  gemma26b_responses.csv.errors.jsonl   # created only after a failure
  gemma31b_responses.csv
  gemma31b_checkpoint.sqlite3
  gemma31b_run.json
```

Every successful response is immediately committed to SQLite with full synchronous
durability. CSVs are exported atomically every 100 total saved responses and on
exit, including Ctrl+C. After a hard kill, rerunning the same command recovers
committed responses from SQLite and refreshes the CSV. Keep the checkpoint files
alongside their CSVs when moving an incomplete experiment.

The shared CSV schema uses `response` for all four tasks, with `task_input_json`
holding the complete source fields. Each row also records sample identity, model,
language, task, P0–P5 condition, requested `target_score`, actual API request,
internal reasoning, raw completion, timestamps and integrity hashes.

Resume validates every saved response before skipping it. Changed inputs,
prompts, rubrics, model identity, provenance or decoding settings require a new
`--output-dir`; endpoint changes alone are allowed. Invalid/empty/truncated
completions are logged separately and retried on the next invocation; they are
never treated as completed examples or assigned an actual score of zero.

Offline validation/status (SQLite is authoritative if present):

```bash
python3 Experiments/multitask/score_controlled_generation/generate_gemma26b.py --check-data
python3 Experiments/multitask/score_controlled_generation/generate_gemma31b.py --check-data
```

The new six-variant outputs are not drop-in inputs to the old single-response
judge analyzer. A subsequent judging adapter must preserve each unique
`evaluation_id`, apply `judge/rubrics.py`, and exclude generation prompts, P IDs,
target scores and model identities from judge requests.

## Interpretation of targets

Your four complete rubrics are saved in `judge/rubrics.py` for subsequent independent
judging, including the instruction to assign the **highest fully satisfied**
score. They are not substituted with the old rubric's first-matching-rule policy.
Candidate generators receive the supplied task-specific generation prompts,
not references, answer labels, other candidate outputs, or judge rubrics.

**`target_score` is the requested generation condition, not ground truth.**
Models may fail to create the intended defect, reveal their instructions, use the
wrong language, or produce overlapping conditions. Retain such outcomes for
independent review rather than assuming scores or forcing score-balanced labels.

Two limitations of the supplied prompts deserve specific review:

- Reasoning P0 may still contain assessable server-returned internal reasoning.
  Both internal reasoning and visible output are preserved; the new reasoning
  rubric evaluates both, so P0 is not automatically a score of zero.
- Summarization P4 allows omission of a nonessential detail. The supplied rubric
  says not to penalize that omission, so that condition can legitimately score 5.
  Likewise, simple single-fact QA and short causal tasks may not support clean
  separation of every adjacent score condition.

Generation success means a complete nonempty API response was saved. It does
not certify language correctness or attainment of the intended quality score.

## Offline tests

```bash
python3 -m unittest discover -s Experiments/multitask/score_controlled_generation/tests -v
```
