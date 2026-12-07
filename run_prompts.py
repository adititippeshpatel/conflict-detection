import json
import os
from pathlib import Path
from google import genai
from google.genai import types

ALLOWED_CONFLICT_TYPES = [
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]

ZERO_SHOT_PROMPT = """Compare Paper A and Paper B and identify any scientific conflict between them.
Return ONLY valid JSON with these exact keys:
- "conflicting_claim": string (the main claim on which the papers disagree)
- "conflict_type": string (one of: contradictory_results, methodological_disagreement, replication_failure, definition_scope_mismatch, effect_size_disagreement, outdated_information)
- "explanation": string (two to four sentences explaining the disagreement)

Paper A:
{paper_a}

Paper B:
{paper_b}
"""

STRUCTURED_PROMPT = """You are evaluating two scientific papers for substantive disagreement.
First internally compare:
1) What claim each paper makes about the same research question,
2) What methods, metrics, baselines, or conditions each paper uses, and
3) Whether the conflict stems from opposing findings, methodology/metrics, definitions/scope, replication, effect size, or newer evidence.

Allowed conflict_type values:
- contradictory_results: opposing findings for the same question
- methodological_disagreement: differences in methods, data, metrics, or experimental setups lead to different conclusions
- replication_failure: a later study cannot reproduce an earlier result
- definition_scope_mismatch: different definitions, populations, or conditions cause apparent conflict
- effect_size_disagreement: same direction, very different magnitudes
- outdated_information: an earlier claim is challenged by newer evidence

Return ONLY valid JSON with these exact keys:
- "conflicting_claim": string
- "conflict_type": string (must be one of the allowed values above)
- "explanation": string (two to four sentences explaining the disagreement and why it arises)

Paper A:
{paper_a}

Paper B:
{paper_b}
"""


def call_model(client: genai.Client, prompt: str) -> dict:
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,
        ),
    )
    return json.loads(response.text)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    input_path = base_dir / "data" / "pairs_input.json"
    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    # Expects GEMINI_API_KEY in your environment variables
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    strategies = {
        "zero_shot": ZERO_SHOT_PROMPT,
        "structured_comparison": STRUCTURED_PROMPT,
    }

    all_outputs = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        for strategy_name, template in strategies.items():
            prompt = template.format(
                paper_a=pair["paper_a_text"],
                paper_b=pair["paper_b_text"],
            )
            parsed = call_model(client, prompt)
            record = {
                "pair_id": pair_id,
                "strategy": strategy_name,
                "output": parsed,
            }
            all_outputs.append(record)
            out_file = results_dir / f"{pair_id}__{strategy_name}.json"
            with open(out_file, "w", encoding="utf-8") as out_f:
                json.dump(parsed, out_f, indent=2, ensure_ascii=False)

    with open(results_dir / "all_runs.json", "w", encoding="utf-8") as f:
        json.dump(all_outputs, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(all_outputs)} outputs to {results_dir}")


if __name__ == "__main__":
    main()