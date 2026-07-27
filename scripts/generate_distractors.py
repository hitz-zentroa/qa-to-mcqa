import json
import traceback
from scripts.utils import extract_json
from scripts.prompts import PROMPTS
from scripts.setup_logging import setup_logger

logger = setup_logger()


class DistractorGenerator:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.tokenizer = pipeline.tokenizer
        self.cfg = PROMPTS["generate_distractors"]

    def build_prompt(self, question, correct_answer):
        chat = [
            {"role": "system", "content": self.cfg["system"]},
            {
                "role": "user",
                "content": self.cfg["user"].format(
                    question=question,
                    answer=correct_answer,
                ),
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            chat,
            tokenize=False,
            add_generation_prompt=True,
        )

        return prompt

    def generate(self, question, correct_answer):

        prompt = self.build_prompt(question, correct_answer)

        try:
            out = self.pipeline(prompt)[0]["generated_text"]
        except Exception as e:
            logger.error("!! MODEL RAISED AN EXCEPTION !!")
            logger.error(str(e))
            logger.error(traceback.format_exc())
            return []

        # Attempt extraction
        try:
            result = extract_json(out)
        except Exception as e:
            logger.error("!! extract_json() FAILED !!")
            logger.error(str(e))
            logger.error(traceback.format_exc())
            result = None

        distractors = []
        if isinstance(result, list):
            for d in result:
                if isinstance(d, str) and d.strip():
                    distractors.append(d.strip())
                else:
                    logger.warning(f"[WARN] Invalid distractor element: {d}")

        if len(distractors) < 10:
            logger.warning(
                f"[WARN] Parsed only {len(distractors)} distractors. Using fallback."
            )

        # fallback robusto
        while len(distractors) < 10:
            distractors.append("Fallback distractor")

        return distractors[:10]
