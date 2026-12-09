"""Aggregate historical or generated solver records."""

from statistics import mean, median


def aggregate_results(rows):
    def aggregate(key, selected=rows, reducer=mean):
        values = [row[key] for row in selected if row.get(key) is not None]
        return reducer(values) if values else None

    return {
        "num_examples": len(rows),
        "accuracy": aggregate("correct"),
        "avg_input_tokens": aggregate("input_tokens"),
        "avg_output_tokens": aggregate("tokens"),
        "avg_thinking_tokens": aggregate("thinking_tokens"),
        "median_correct_thinking_tokens": aggregate(
            "thinking_tokens", [row for row in rows if row["correct"]], median
        ),
        "avg_amortized_latency": aggregate("amortized_latency"),
        "thinking_completion_rate": aggregate("thinking_completed"),
        "schema_compliance_rate": aggregate("schema_valid"),
        "format_failure_rate": aggregate(
            "failure",
            [{"failure": row["parse_status"] == "invalid_format"}
             for row in rows if row.get("parse_status") is not None],
        ),
    }


def recovery_ratio(baseline, induced, formula_oracle):
    if None in (baseline, induced, formula_oracle) or formula_oracle <= baseline:
        return None
    return (induced - baseline) / (formula_oracle - baseline)
