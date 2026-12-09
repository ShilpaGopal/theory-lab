import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from theory_lab.datasets import expected_tosses, load_dataset, load_datasets
from theory_lab.evaluation import evaluate
from theory_lab.induction import induce
from theory_lab.metrics import aggregate_results, recovery_ratio
from theory_lab.parsing import parse_response
from theory_lab.prompts import SOLVER_PROMPTS, build_induction_prompt
from theory_lab.runner import run
from test_inference import FakeChunk, FakeTokenizer

ROOT = Path(__file__).resolve().parents[1]


def test_datasets_and_expected_waiting_times(tmp_path):
    train, test = load_datasets(ROOT / "data/train.json", ROOT / "data/test.json")
    observations = load_dataset(ROOT / "data/induction_prompt_train.json")
    assert (len(train), len(test), len(observations)) == (30, 30, 10)
    assert test[0]["pattern"] == "HTHHTHHTHTTH"
    assert all(row in train for row in observations)
    assert [expected_tosses(pattern) for pattern in ("H", "HT", "HHH", "HTHT")] == [2, 4, 14, 20]

    invalid = tmp_path / "invalid.json"
    for rows in ([train[0], train[0]], [{"pattern": "H", "answer": 4}],
                 [{"pattern": "H", "answer": 2.0}]):
        invalid.write_text(json.dumps(rows))
        with pytest.raises(ValueError):
            load_dataset(invalid)
    with pytest.raises(ValueError, match="overlap"):
        load_datasets(ROOT / "data/train.json", ROOT / "data/induction_prompt_train.json")


@pytest.mark.parametrize(("version", "baseline", "python_oracle"), [
    ("regex_v1", "4f1f6f79d214e5301987cbf58f1582cc6075a3a63b8016e7c35bd0072a7b1b4d",
     "6b127156d69ef16004b6b3480a72b40f868163d8c15307baa827775e32c0ae12"),
    ("json_v2", "2fda30aa0f59ec75fcf1b88573357b33b2d5cc0ba12845eacbf3d006dbb3c285",
     "dbc7a95b64884f014c0e546ac1e4863f4d5e1492322d66b1988d5dbabed20b5a"),
])
def test_solver_prompts_match_original_notebook_bytes(version, baseline, python_oracle):
    theories = json.loads((ROOT / "theories/coin_waiting_time.json").read_text())
    for theory, digest in ((None, baseline), (theories["oracle_python"], python_oracle)):
        prompt = SOLVER_PROMPTS[version]("HTH", theory)
        assert hashlib.sha256(prompt.encode()).hexdigest() == digest


def test_induction_prompt_matches_original_notebook_bytes():
    prompt = build_induction_prompt(load_dataset(ROOT / "data/induction_prompt_train.json"))
    assert hashlib.sha256(prompt.encode()).hexdigest() == (
        "2f878d566181b8957fbab5302852cf939dd46d796baa0def19b349b7f2ccf0d8"
    )


def test_original_regex_uses_last_final_answer_only():
    response = parse_response("ANSWER: 3</think>ANSWER: 4\nANSWER: 1,024", version="regex_v1")
    assert response["answer"] == 1024
    assert parse_response("ANSWER: 4", version="regex_v1")["parse_status"] == "incomplete_thinking"
    assert parse_response("ANSWER: 4</think>answer: 4", version="regex_v1")["answer"] is None


@pytest.mark.parametrize("value", ['"4"', "true", "4.0", "null", "-1", "[]"])
def test_json_rejects_invalid_answer_values(value):
    result = parse_response('</think>{"answer":' + value + '}')
    assert result["parse_status"] == "invalid_format"


def test_zero_correct_metrics():
    rows = [{"correct": False, "thinking_tokens": 10, "thinking_completed": True,
             "parse_status": "invalid_format"}]
    summary = aggregate_results(rows)
    assert summary["accuracy"] == 0
    assert summary["median_correct_thinking_tokens"] is None
    assert summary["format_failure_rate"] == 1
    assert summary["schema_compliance_rate"] is None
    assert recovery_ratio(0, 0, 0.5) == 0
    assert recovery_ratio(0, 0.5, 0) is None


def test_resume_failed_batch_and_reject_incompatible_checkpoint(tmp_path):
    rows = [{"pattern": "H", "answer": 2}, {"pattern": "HH", "answer": 6}]
    seen = []

    def generate(model, tokenizer, prompts, **kwargs):
        seen.extend(prompts)
        assert "expected_answer" not in prompts[0]
        if len(seen) == 2:
            raise RuntimeError("simulated interruption")
        return SimpleNamespace(texts=['</think>{"answer":2}'])

    settings = dict(batch_size=1, results_dir=tmp_path, batch_generate_fn=generate,
                    show_progress=False)
    backend = (object(), FakeTokenizer(), object())
    with pytest.raises(RuntimeError, match="interruption"):
        evaluate(rows, *backend, **settings)
    with pytest.raises(ValueError, match="Incompatible"):
        evaluate(rows, *backend, max_tokens=128, **settings)
    results = evaluate(rows, *backend, **settings)
    assert len(seen) == 3
    assert seen[1] == seen[2]
    assert results["accuracy"] == 0.5
    assert [row["correct"] for row in results["results"]] == [True, False]

    result_file = tmp_path / "baseline.jsonl"
    first_line = result_file.read_text().splitlines()[0]
    result_file.write_text((first_line + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(rows, *backend, **settings)


def test_induction_saves_incomplete_stream(tmp_path):
    def generate(*args, **kwargs):
        assert kwargs["max_tokens"] == 8192
        yield FakeChunk("reasoning")
        raise RuntimeError("simulated inference error")

    dest = tmp_path / "induction.json"
    result = induce(load_dataset(ROOT / "data/induction_prompt_train.json"),
                    (object(), FakeTokenizer(), object()), dest,
                    max_tokens=8192, context_window=32768, stream_generate_fn=generate)
    assert result["status"] == "generation_error"
    assert result["response"] == "reasoning"
    assert result["theory"] is None
    assert json.loads(dest.read_text()) == result


def test_runner_smoke_and_model_free_analysis(tmp_path, monkeypatch):
    def generate(model, tokenizer, prompts, **kwargs):
        assert kwargs["max_tokens"] == 8192
        assert len(prompts) == 1
        return SimpleNamespace(texts=['</think>{"answer":4098}'])

    monkeypatch.setattr("theory_lab.inference._batch_generator", lambda: generate)
    loaded = []

    def backend(settings, revision):
        loaded.append(revision)
        return (object(), FakeTokenizer(), object()), "mock_snapshot"

    config = ROOT / "experiments/exp002_structured.yaml"
    settings = dict(results_root=tmp_path, conditions=["baseline"], limit=1,
                    backend_loader=backend)
    result = run(config, "evaluation", "smoke", **settings)
    assert result[0]["accuracy"] == 1
    assert run(config, "evaluation", "smoke", **settings) == result
    assert run(config, "analysis", "smoke", results_root=tmp_path, backend_loader=backend) == result
    assert loaded == [None]
    assert (tmp_path / "exp002_structured/smoke/summary.csv").is_file()
    with pytest.raises(ValueError, match="Incompatible"):
        run(config, "evaluation", "smoke", **(settings | {"limit": 2}))
