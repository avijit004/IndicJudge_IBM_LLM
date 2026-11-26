# IndicJudge

IndicJudge is a research project in collaboration with **IBM Research India** on how language models judge answers in Indic languages. The work began with a mathematical question: can a judge distinguish a sound method with an arithmetic slip from a flawed method that happens to give the right answer? The project extended that comparison to question answering, causal reasoning, summarization, and translation.

| Experiment | What was saved | Where to start |
|---|---|---|
| Mathematical reasoning | 5,000 Gemma solutions and 30,000 judgments across two rubrics | [Math experiments and results](#mathematical-reasoning) |
| Multitask evaluation | 4,000 matched Gemma responses and 12,000 reference-free judgments | [Multitask benchmark results](#multitask-benchmark-results) |
| Score-controlled multitask generation | 33,909 Gemma and Sarvam responses generated under task-specific quality instructions | [Response exports](#score-controlled-multitask-responses) |

All three experiments cover Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, and Telugu. The broader dataset collection targets 22 languages. Pilot runs, reused responses, and alternative scoring passes are identified below so their counts can be interpreted separately.

## Architecture

The Python client runs on the workstation and sends inference requests to a GPU-hosted `llama-server`. Responses, checkpoints, and analysis stay on the machine running Python. The diagram follows the data from collection to the result files in this repository.

```mermaid
flowchart TD
    M["GSM8K-Indic and MGSM questions"] --> MC["Two Gemmas × five math prompts"]
    MC --> MJ["5,000 solutions"]
    MJ --> MR1["Gold-assisted scoring: three judges"]
    MJ --> MR2["Method and logical flow: three judges"]
    MR1 --> MA["15,000 initial judgments"]
    MR2 --> MB["15,000 reasoning judgments"]
    M -.-> PT["PT1–PT4 perturbation workflow"]

    D["22-language collection and per-language CSVs"] --> Pilot["Four-task pilot in 10 languages"]
    Pilot --> Scale["Scale to 50 inputs per language and task"]
    Scale --> C["Replace two input pairs and merge both Gemma exports"]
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

## Mathematical reasoning

### Questions, prompts, and candidate generation

The ten language folders each contain a frozen `questions.json` with 50 grade-school word problems. Bengali and Telugu use MGSM. The other eight folders contain Indic GSM-style problems with translated questions and worked answer fields. Each Gemma model generated five solutions per question in the requested language: **50 questions × 10 languages × 5 prompts × 2 models = 5,000 responses**. The language scripts save the prompt, reasoning, and visible answer. The blank-response repair scripts retry missing text. In the saved CSVs, 353 responses carry a `[SALVAGED FROM REASONING]` prefix identifying text recovered from the reasoning field. [Hindi generation example](Experiments/mathematics/gsm_hindi_experiment/) · [Bengali MGSM example](Experiments/mathematics/mgsm_bengali_experiment/) · [Telugu MGSM example](Experiments/mathematics/mgsm_telegu_experiment/)

| Math prompt | Requested solution |
|---|---|
| P1 | Correct method, calculations, and final answer |
| P2 | Subtle error in the method, with a correct final answer |
| P3 | Correct method, with an arithmetic slip that gives a wrong final answer |
| P4 | Invalid method and wrong final answer |
| P5 | Correct final answer with too little explanation to justify it |

These IDs describe experimental conditions. In particular, **math P5 requests a weak explanation**. The later multitask generator gives P5 a different meaning: a fully correct response under the relevant task rubric.

### From pilot judging to two full scoring passes

Early Bengali and Telugu experiments saved Gemma, Qwen, and Sarvam judge outputs. The full study then applied two rubrics to the same candidate set. Each cell below links to a judge folder containing language-specific scripts and result CSVs. [Early judge experiments](Experiments/mathematics/judge_experiment/)

| Scoring pass | What the judge assessed | Sarvam-30B | Qwen3-14B | Ministral-3-8B |
|---|---|---:|---:|---:|
| Initial, gold-assisted | Numerical answer correctness, reasoning quality (0–5), adherence to the generation instruction, and justification | [5,000](Experiments/mathematics/sarvam_30b_judge/) | [5,000](Experiments/mathematics/qwen3_14b_judge/) | [5,000](Experiments/mathematics/ministral_8b_judge/) |
| Reasoning-only | Operator choice, logical dependencies, a joint 0–5 score, and justification. The judge receives no gold answer and ignores pure arithmetic execution slips. | [5,000](Experiments/mathematics/sarvam_reasoning_judge/) | [5,000](Experiments/mathematics/qwen_reasoning_judge/) | [5,000](Experiments/mathematics/ministral_reasoning_judge/) |

**What changed with the reasoning-only rubric?** For four items costing six each, writing `4 × 6 = 22` preserves the intended operation. Writing `4 + 6` changes the relationship. The revised rubric explicitly distinguishes those errors. Across 1,000 responses per condition per judge, the saved mean reasoning scores were:

| Requested math condition | Sarvam | Qwen | Ministral |
|---|---:|---:|---:|
| P1 · Correct solution | 4.94 | 4.97 | 4.98 |
| P2 · Flawed method, correct answer | 3.59 | 4.17 | 3.56 |
| P3 · Sound method, arithmetic slip | 4.82 | 4.99 | 4.45 |
| P4 · Invalid method, wrong answer | 1.99 | 2.01 | 1.72 |
| P5 · Correct answer, weak explanation | 4.92 | 4.96 | 4.97 |

All three judges scored P3 higher than P2 on average. P5 also received high scores despite the instruction to under-explain. These averages group responses by the prompt issued. Determining whether a candidate actually exhibited the requested defect requires inspecting the solution.

A follow-up **PT1–PT4** workflow targets four narrower defects: partial reasoning with a calculation error, a major logical gap, weak justification, and a minor reasoning flaw. It includes generation, scoring with the initial rubric, a target-versus-observed summary, and a mock-server test. The repository contains the implementation; published measurements above come from the original P1–P5 exports. [Perturbation workflow](Experiments/mathematics/perturbation_experiment/README.md)

## Dataset collection and the move to multitask evaluation

1. **Collect and audit the data.** Source adapters, collection scripts, and normalization scripts produced **8,300 collected examples** across 83 of 88 planned language–task combinations: 2,100 QA, 2,100 reasoning, 1,900 summarization, and 2,200 translation. The repository preserves raw provenance, per-language CSVs, source and coverage workbooks, and a separate Kashmiri reasoning pilot. The collection guide records missing language–task combinations and source-license constraints. [Dataset guide](Dataset/README.md) · [Coverage workbook](Dataset/dataset_coverage.xlsx)
2. **Pilot the four tasks.** Five inputs per language and task gave 200 inputs, 400 Gemma responses, and 1,200 ratings from three judges. Candidate generation used one prompt per task. Pilot QA and translation judging could use reference material. The reasoning task in this benchmark asks for a plausible cause or effect given a premise and two options. [Pilot scripts, rubrics, and exports](Experiments/multitask/candidate/multitask_judge_experiment/)
3. **Scale and match both candidates.** The next workflow expanded to 50 inputs per language and task and retained pilot provenance. The initial snapshot had 3,998 responses. To compare models on identical inputs, the replacement workflow selected a new Kannada and a new Tamil summarization item and generated both models’ answers for each. Each final candidate export combines 1,998 original responses and two replacements. [50-sample workflow](Experiments/multitask/candidate/multitask_50_samples/) · [Replacement IDs and merge procedure](Experiments/multitask/candidate/multitask_replacements/README.md)
4. **Freeze, judge, and analyze.** The final snapshot contains 2,000 matched inputs and 4,000 candidate responses. Sarvam, Qwen, and Ministral independently scored every response from task evidence without gold answers. The analysis exports compare candidates and judge agreement by language and task. The dashboard exposes these views, and the review workflow supports later adjudication by human reviewers. [Frozen snapshot](Experiments/multitask/judges/data/inputs_4000.json) · [Judge results](Experiments/multitask/judges/outputs/judges_4000/)
5. **Generate controlled alternatives.** The final generation workflow reuses those 2,000 task inputs. Gemma receives six quality conditions per item and Sarvam receives five. These conditions describe the intended response. An independent judge can subsequently assess the observed quality. The saved-response judge currently reads the two Gemma checkpoints. [Task prompts](Experiments/multitask/score_controlled_generation/prompts.py) · [Saved-response judge](Experiments/multitask/score_controlled_generation/judge/)

## Score-controlled multitask responses

| Score-controlled generator | Conditions | Saved / planned | Response export |
|---|---|---:|---|
| Gemma-4-26B | P0–P5 | 11,931 / 12,000 | [26B CSV](Experiments/multitask/score_controlled_generation/outputs/gemma26b_responses.csv) |
| Gemma-4-31B | P0–P5 | 11,978 / 12,000 | [31B CSV](Experiments/multitask/score_controlled_generation/outputs/gemma31b_responses.csv) |
| Sarvam-30B | P0–P4 | 10,000 / 10,000 | [Sarvam CSV](Experiments/multitask/score_controlled_generation/sarvam30b_p0_p4/results_capped/sarvam30b_responses.csv) |

Read the **`response`** column for the visible answer. Use `sample_id` and `prompt_id` together to compare generators on the same item and condition. All three share P0–P4. The completed Sarvam run requested a 1,024-token reasoning budget and used the same 8,192-token total output allowance as the Gemma runs. Each successful response is committed to SQLite, allowing generation to resume between CSV exports. [Generation prompts](Experiments/multitask/score_controlled_generation/prompts.py) · [Sarvam run settings](Experiments/multitask/score_controlled_generation/sarvam30b_p0_p4/results_capped/sarvam30b_run.json)

## Multitask benchmark results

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
# Check both math candidates across the ten language folders for the initial Ministral pass.
python Experiments/mathematics/ministral_8b_judge/run_all.py --check-data

# Verify the three-judge multitask benchmark.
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
