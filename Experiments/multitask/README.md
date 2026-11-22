# Multitask evaluation

- [score_controlled_generation/](score_controlled_generation/README.md): new Gemma 26B/31B P0–P5 generation using the same 2,000 selected inputs and the revised four-task rubrics.
- [candidate/](candidate/README.md): the two complete candidate CSVs, generation scripts and saved generation history.
- [judges/](judges/README.md): Sarvam, Qwen and Ministral judging, rubrics, results, analysis and dashboard.

Use `python3 run.py candidates`, `python3 run.py check` or `python3 run.py status` from the project root. The runner selects the complete 4,000-response experiment.
