# theory-lab

TheoryLab measures how supplying a theory in context changes accuracy and reasoning cost for a small language model. Both experiments use the same 30 held-out coin-pattern problems in dataset order. The solver sees the pattern and the selected reference theory. Expected answers are used only for grading, and the Python oracle is passed as text.

## Experiments

| | Experiment 001 | Experiment 002 |
| --- | --- | --- |
| Theory induction | Optional standalone run on ten curated examples | Reuses the frozen theory |
| Solver output | `ANSWER: <integer>` with the original case-sensitive regex | Full Pydantic JSON schema in the prompt, followed by strict validation |
| Batch sizes | 4 for baseline, induced and formula. 8 for prose and Python. | 4 for all conditions |
| Historical accuracy, baseline / induced / formula / prose / Python | 0% / 26.7% / 83.3% / 30% / 93.3% | 0% / 60% / 73.3% / 26.7% / 90% |

Experiment 002 uses prompt-based structured generation with post-generation validation. Both experiments score the final answer after the thinking delimiter. They use `Qwen/Qwen3-4B-MLX-4bit`, thinking mode, an 8192-token generation budget, a 32768-token context budget, temperature 0.6, top-p 0.95, top-k 20 and min-p 0.0. Generation is capped by the context remaining after tokenization.

The raw historical induction attempt is archived alongside Experiment 001. Both utility benchmarks use the manually compressed theory in [theories/coin_waiting_time.json](theories/coin_waiting_time.json), which retains its longest-overlap approximation.

## Run

`make setup` creates the Python 3.12 Conda environment and installs dependencies. With an active environment, use the CLI directly. Actual inference requires MLX and an accessible Apple Silicon Metal device. Tests and historical analysis run without MLX.

```sh
python -m pytest -q
python -m theory_lab.runner analysis experiments/exp002_structured.yaml --historical

python -m theory_lab.runner induction experiments/exp001_initial.yaml --run-id induction-01 --verbose
python -m theory_lab.runner evaluation experiments/exp002_structured.yaml --run-id smoke --condition baseline --limit 1
python -m theory_lab.runner analysis experiments/exp002_structured.yaml --run-id smoke
```

Repeat `--condition` to select multiple conditions. Omit `--condition` and `--limit` for a full evaluation. Repeat the original evaluation command with the same run ID and options to resume from the last complete batch. Give changed settings or a new induction attempt a fresh run ID. The Makefile exposes `induction`, `evaluation`, `analysis` and a one-example MLX `smoke` target. For example, run `make smoke CONFIG=experiments/exp002_structured.yaml RUN_ID=local`.

Generated runs are written to `results/raw/<experiment>/<run-id>/`. Each run records the resolved configuration, package versions, resolved model revision, and any inference results. Evaluation writes one JSONL file per condition and a consolidated `summary.csv`. Analysis can regenerate the CSV from saved records. Historical results live under `results/historical/` and can be inspected in the notebooks without inference.

## Metrics

Evaluation counts prompt IDs and re-encodes decoded response text for output token counts, as in the notebooks. Experiment 001 uses default tokenizer settings on its thinking and final segments. Experiment 002 counts those segments without special tokens after trimming the final text. Standalone induction retains the stream generator's reported token count.

Amortised latency is batch wall time divided by batch size and measures throughput. Experiment 001's different batch sizes limit direct runtime comparisons. Format failure is measured over all recorded examples and excludes incomplete thinking. Recovery ratio measures the induced improvement over baseline divided by the formula oracle's improvement over baseline. It is unavailable when the three conditions cover different examples or the formula oracle does not improve on the baseline. CSV fields are blank for unavailable values, including median thinking tokens when no answers are correct.
