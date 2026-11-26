# IndicJudge

IndicJudge studies how consistently language models evaluate answers across **10 Indic languages**. Developed in collaboration with **IBM Research India**, the project covers question answering, causal reasoning, summarization, and translation. It includes two experiments that share the same 2,000 task inputs:

- **Reference-free evaluation.** Three judges independently scored 4,000 Gemma responses, producing **12,000 judgments**. Each judge received the task evidence and candidate response and returned a score from 0 to 5 with a justification. [Explore the benchmark results](Experiments/multitask/judges/analysis_4000/)
- **Score-controlled generation.** Gemma and Sarvam generated **33,909 saved responses** to prompts requesting different levels of quality. A label such as `P3` records the quality requested from the generator. The quality actually achieved requires an independent judgment. [Open the generation workflow](Experiments/multitask/score_controlled_generation/)

The benchmark covers Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, and Telugu. Each language contributes 50 inputs per task, or 200 across the four tasks.

## Architecture

The Python client runs on the workstation and sends inference requests to a GPU-hosted `llama-server`. Responses, checkpoints, and analysis stay on the machine running Python. The diagram follows the data from collection to the result files in this repository.

```mermaid
flowchart TD
    D["Dataset collection and per-language CSVs"] --> C["Gemma candidates on 2,000 matched inputs"]
    C --> F["Frozen benchmark snapshot with 4,000 responses"]
    F --> J["Reference-free judging: Sarvam, Qwen, Ministral"]
    J --> V["12,000 saved judgments"]
    V --> A["Agreement and candidate scores"]
    A --> UI["Streamlit dashboard"]

    F --> I["Extract 2,000 unique task inputs"]
    I --> P["Task prompt + requested quality + output language"]
    P --> G["Gemma-4-26B and 31B: P0 through P5"]
    P --> S["Sarvam-30B: P0 through P4"]
    G --> GC["Local Gemma checkpoints and CSVs"]
    S --> SC["Local Sarvam checkpoint and CSV"]
    GC -.-> R["Optional scoring of saved Gemma responses"]
```

For **current counts** in your checkout, use the offline checks below. The dashboard reads the saved benchmark analysis and lets you filter by language and task.

## Where to find the responses

| Score-controlled generator | Conditions | Saved / planned | Response export |
|---|---|---:|---|
| Gemma-4-26B | P0–P5 | 11,931 / 12,000 | [26B CSV](Experiments/multitask/score_controlled_generation/outputs/gemma26b_responses.csv) |
| Gemma-4-31B | P0–P5 | 11,978 / 12,000 | [31B CSV](Experiments/multitask/score_controlled_generation/outputs/gemma31b_responses.csv) |
| Sarvam-30B | P0–P4 | 10,000 / 10,000 | [Sarvam CSV](Experiments/multitask/score_controlled_generation/sarvam30b_p0_p4/results_capped/sarvam30b_responses.csv) |

Read the **`response`** column for the visible answer. Use `sample_id` and `prompt_id` together to compare generators on the same item and condition. All three share P0–P4. The completed Sarvam run requested a 1,024-token reasoning budget and used the same 8,192-token total output allowance as the Gemma runs. Each successful response is committed to SQLite, allowing generation to resume between CSV exports. [Generation prompts](Experiments/multitask/score_controlled_generation/prompts.py) · [Sarvam run settings](Experiments/multitask/score_controlled_generation/sarvam30b_p0_p4/results_capped/sarvam30b_run.json)

## Benchmark results

On the **original 4,000 candidate responses**, Sarvam-30B assigned the following mean scores out of 5. Each task compares the two Gemma models on 500 matched inputs across the ten languages. Reasoning here means choosing and explaining a plausible cause or effect. The repository also contains a separate mathematics experiment.

| Task | Gemma-4-26B | Gemma-4-31B |
|---|---:|---:|
| Question answering | 4.12 | 4.12 |
| Causal reasoning | 4.39 | 4.46 |
| Summarization | 3.93 | 3.89 |
| Translation | 4.25 | 4.30 |
| **Overall** | **4.17** | **4.19** |

Across Sarvam-30B, Qwen3-14B, and Ministral-3-8B-Reasoning, judge pairs gave the **same score on 50.7–58.0%** of responses and scored **within one point on 93.4–98.3%**. These figures measure consistency. Ranking judges by accuracy requires adjudicated human ratings, of which the saved benchmark currently has zero. [Candidate scores by language and task](Experiments/multitask/judges/analysis_4000/candidate_scores.csv) · [Pairwise agreement](Experiments/multitask/judges/analysis_4000/judge_agreement.csv) · [Coverage and limitations](Experiments/multitask/judges/analysis_4000/coverage.json)

## Folder guide

| Folder | Purpose |
|---|---|
| [Dataset/](Dataset/) | Broader collection covering 22 target languages. `config/` defines sources, `scripts/` collects and normalizes examples, `data/` preserves raw and combined records, and `dataset_csv/` contains per-task, per-language exports. `Kashmiri PDFs/` and `synthetic_pilot/` hold material for the separate Kashmiri pilot. |
| [Experiments/multitask/candidate/](Experiments/multitask/candidate/) | The original two 2,000-response candidate CSVs. Subfolders preserve the initial pilot, the 50-sample-per-cell generation runs, and the replacement-and-merge workflow. |
| [Experiments/multitask/judges/](Experiments/multitask/judges/) | The three-judge benchmark. `data/inputs_4000.json` fixes the evaluated records, `outputs/judges_4000/` holds the individual judgments, and `analysis_4000/` contains the summaries used by the dashboard. |
| [Experiments/multitask/score_controlled_generation/](Experiments/multitask/score_controlled_generation/) | Shared prompts, HTTP client, response validation, and resumable generation scripts. `data/inputs.json` holds the frozen inputs, `outputs/` stores Gemma results, and `tests/` exercises the workflow offline. |
| [score_controlled_generation/judge/](Experiments/multitask/score_controlled_generation/judge/) | Task rubrics and an optional runner that reads the two score-controlled Gemma checkpoints and saves a separate SQLite database per judge. |
| [score_controlled_generation/sarvam30b_p0_p4/](Experiments/multitask/score_controlled_generation/sarvam30b_p0_p4/) | Sarvam candidate generator and configuration. `results_capped/` contains the complete 10,000-response run. `results/` preserves the earlier uncapped run. |
| [Experiments/mathematics/](Experiments/mathematics/) | Language-specific GSM/MGSM experiments, controlled mathematical errors, and model-specific judging runs. Use this folder for arithmetic and mathematical reasoning studies. |
| [docs/](docs/) | Reference reading, including the JudgeBench paper. |

## Run locally

### 1. Set up a checkout

Run the following from the repository root in a macOS or Linux shell with Python and Git LFS installed. Git LFS retrieves the full CSVs and SQLite databases.

```bash
git lfs install
git lfs pull
python3 -m venv .venv
source .venv/bin/activate

JUDGES=Experiments/multitask/judges
GEN=Experiments/multitask/score_controlled_generation
python -m pip install -r "$JUDGES/requirements.txt" -r "$GEN/requirements.txt"
```

### 2. Verify saved work without a GPU

In the same shell, run the status command for the original benchmark or a generation check for the model of interest. These commands read the saved files without sending inference requests.

```bash
python "$JUDGES/status.py" --snapshot "$JUDGES/data/inputs_4000.json" \
  --output-dir "$JUDGES/outputs/judges_4000"

python "$GEN/generate_gemma26b.py" --check-data
python "$GEN/generate_gemma31b.py" --check-data
python "$GEN/sarvam30b_p0_p4/generate_sarvam.py" --cap-reasoning --check-data
```

### 3. Explore the benchmark dashboard

```bash
python -m pip install -r "$JUDGES/requirements-dashboard.txt"
RF_ANALYSIS_DIR="$JUDGES/analysis_4000" RF_SNAPSHOT="$JUDGES/data/inputs_4000.json" \
  python -m streamlit run "$JUDGES/dashboard.py"
```

Open the local URL printed by Streamlit. Select a language and task to see candidate scores and pairwise judge agreement for that subset.

### 4. Generate or resume responses

Start a compatible `llama-server` on the GPU host with the alias in the model configuration. The client checks the served alias and context capacity before sending a candidate request. For the capped Sarvam run, configure the alias `Sarvam-30B` and at least 32,768 context tokens per slot. Replace `HOST:PORT` with the address reachable from the workstation.

```bash
export SC_SARVAM30B_API_URL="http://HOST:PORT/v1/chat/completions"
python -u "$GEN/sarvam30b_p0_p4/generate_sarvam.py" --cap-reasoning
```

With the completed Sarvam checkpoint present, the runner skips all 10,000 saved items. The Gemma workflow uses its own endpoints and checkpoints. [Gemma generation guide](Experiments/multitask/score_controlled_generation/README.md) · [Dataset collection guide](Dataset/README.md) · [Human evaluation protocol](Experiments/multitask/judges/RESEARCH_PLAN.md)
