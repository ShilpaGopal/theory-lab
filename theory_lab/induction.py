"""Run a single theory induction attempt and preserve its response."""

from .inference import inference
from .parsing import split_thinking
from .persistence import write_json
from .prompts import build_induction_prompt


def induce(examples, backend, output_path, *, max_tokens, context_window,
           enable_thinking=True, verbose=False, stream_generate_fn=None):
    if output_path.exists():
        raise FileExistsError(output_path)
    prompt = build_induction_prompt(examples)
    result = inference(
        prompt, *backend, max_tokens=max_tokens, context_window=context_window,
        enable_thinking=enable_thinking, verbose=verbose, stream_generate_fn=stream_generate_fn,
        preserve_partial=True,
    )
    _, final, completed = split_thinking(result["response"], enable_thinking)
    theory = final.strip() or None
    if result["generation_error"]:
        status = "generation_error"
    elif not completed:
        status = "incomplete_thinking"
    elif result["finish_reason"] == "length":
        status = "truncated_final"
    else:
        status = "complete" if theory else "empty_final"
    result.update(theory=theory, status=status, thinking_completed=completed)
    write_json(output_path, result)
    return result
