import json
from scripts.utils import extract_json
from scripts.chat_builder import build_prompt_template


class DistractorRanker:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.tokenizer = pipeline.tokenizer
        self.template = build_prompt_template(self.tokenizer, "rank_distractors")

    def rank(self, question, correct_answer, distractors):
        formatted_distractors_str = "\n".join(
            [f"{i}. {d}" for i, d in enumerate(distractors)]
        )

        prompt = self.template.format(
            question=question,
            answer=correct_answer,
            distractors=formatted_distractors_str
        )

        out = self.pipeline(prompt)[0]["generated_text"]
        parsed = extract_json(out)

        selected_distractors = []

        if parsed and isinstance(parsed, dict) and "best_indices" in parsed:
            indices = parsed["best_indices"]

            valid_indices = []
            for idx in indices:
                if isinstance(idx, int) and 0 <= idx < len(distractors):
                    valid_indices.append(idx)

            selected_distractors = [distractors[i] for i in valid_indices]

        if len(selected_distractors) < 3:
            remaining = [d for d in distractors if d not in selected_distractors]
            needed = 3 - len(selected_distractors)
            selected_distractors.extend(remaining[:needed])

        # Último recurso si la lista original era muy corta
        while len(selected_distractors) < 3:
            selected_distractors.append("Fallback distractor")

        return selected_distractors[:3]
