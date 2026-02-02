# judge_engine.py

import json
from typing import Dict, Any, List
from datetime import datetime
from pathlib import Path

from llama_index.llms.huggingface import HuggingFaceLLM
import config


FAITHFULNESS_SYSTEM_PROMPT = """
You are a strict binary classifier.

Your job is ONLY to decide if the ANSWER is fully supported by the CONTEXT.

Rules:
- If ANY claim is unsupported → FAIL
- If ALL claims are supported → PASS
- If unsure → FAIL

You MUST output VALID JSON ONLY.
You MUST NOT write explanations outside JSON.
You MUST NOT repeat the answer.
You MUST NOT summarize.

Valid output examples:
{"verdict":"PASS","unsupported_claims":[],"explanation":""}
{"verdict":"FAIL","unsupported_claims":["claim X"],"explanation":"unsupported claim"}

Output JSON only.
"""

class FaithfulnessJudge:
    """
    Faithfulness Judge for RAG outputs.

    - Uses a separate LLM (judge model)
    - Enforces strict JSON output
    - Logs prompt + raw output for debugging
    """

    def __init__(self):
        self.llm = HuggingFaceLLM(
            model_name=config.JUDGE_MODEL_NAME,
            tokenizer_name=config.JUDGE_MODEL_NAME,
            context_window=2048,
            max_new_tokens=256,
            generate_kwargs={"do_sample": False},
            device_map="cpu",
            system_prompt=FAITHFULNESS_SYSTEM_PROMPT,
        )

        # Directory to store judge debug logs
        self.log_dir = Path(config.JUDGE_LOG_DIR)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Internal helpers
    # --------------------------------------------------

    def _save_debug(
        self,
        prompt: str,
        raw_output: str,
    ):
        """
        Save exactly what the judge model received and returned.
        This is critical for debugging and evaluation audits.
        """
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        path = self.log_dir / f"faithfulness_judge_{ts}.json"

        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "prompt": prompt,
                    "raw_output": raw_output,
                },
                f,
                indent=2,
            )

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------

    def judge(
        self,
        question: str,
        retrieved_chunks: List[str],
        answer: str,
    ) -> Dict[str, Any]:
        """
        Run faithfulness evaluation.

        Returns:
        {
          "verdict": "PASS" | "FAIL",
          "unsupported_claims": [...],
          "explanation": "...",
          "raw_output": "..."
        }
        """

        prompt = f"""
USER QUESTION:
{question}

RETRIEVED CONTEXT:
{chr(10).join(retrieved_chunks)}

GENERATED ANSWER:
{answer}
"""

        # Retry once if model violates JSON format
        for attempt in range(2):
            raw_response = self.llm.complete(prompt).text.strip()

            try:
                result = json.loads(raw_response)

                # Enforce required fields
                result.setdefault("verdict", "FAIL")
                result.setdefault("unsupported_claims", [])
                result.setdefault("explanation", "")
                result["raw_output"] = raw_response

                # Save successful interaction
                self._save_debug(prompt, raw_response)

                return result

            except json.JSONDecodeError:
                if attempt == 0:
                    # Reinforce JSON-only requirement and retry once
                    prompt = (
                        "REMINDER: Output ONLY valid JSON. "
                        "No text before or after JSON.\n\n"
                        + prompt
                    )
                    continue

                # Final failure
                self._save_debug(prompt, raw_response)

                return {
                    "verdict": "FAIL",
                    "unsupported_claims": [
                        "Judge output was not valid JSON"
                    ],
                    "explanation": (
                        "Judge failed to follow strict JSON output format."
                    ),
                    "raw_output": raw_response,
                }