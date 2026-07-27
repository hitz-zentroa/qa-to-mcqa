import json
import random
import difflib
import numpy as np
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, set_seed
from scripts.mcq_builder import MCQBuilder
from scripts.setup_logging import setup_logger
from scripts.utils import extract_json
from scripts.chat_builder import build_prompt_template

logger = setup_logger()

TEMP_EXP_DIST = "data/miriad/tmp/expanded_distractors.json"
OUTPUT_MCQ = "data/miriad/mcqa/imbalanced_mcqa.json"
MODEL = "meta-llama/Llama-3.3-70B-Instruct"


def are_too_similar(s1, s2, char_threshold=0.85, word_diff_threshold=1):
    # Check character-level similarity between both strings
    char_sim = difflib.SequenceMatcher(None, s1, s2).ratio()
    if char_sim <= char_threshold:
        return False  # Strings are different enough, no need to check further

    # If character similarity is high, check how many words actually differ
    words1 = set(s1.split())
    words2 = set(s2.split())
    diff_words = words1.symmetric_difference(words2)

    # If they differ in more than word_diff_threshold words, consider them valid distinct candidates
    return len(diff_words) <= word_diff_threshold


def clean_candidates(candidates, correct_answer):
    unique_candidates = []
    seen = set()
    norm_ans = correct_answer.lower().strip()

    for cand in candidates:
        if not isinstance(cand, str) or len(cand.strip()) < 3:
            continue

        clean_cand = " ".join(cand.split())
        norm_cand = clean_cand.lower()

        if norm_cand in seen:
            continue

        if are_too_similar(norm_ans, norm_cand):
            continue

        seen.add(norm_cand)
        unique_candidates.append(clean_cand)

    return unique_candidates


class DistractorRanker:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.tokenizer = pipeline.tokenizer
        self.template = build_prompt_template(self.tokenizer, "rank_distractors")

    def rank(self, question, correct_answer, distractors):
        if len(distractors) <= 3:
            return self._ensure_three(distractors)

        formatted_list_str = "\n".join([f"{i}. {d}" for i, d in enumerate(distractors)])

        prompt = self.template.format(
            question=question,
            answer=correct_answer,
            distractors=formatted_list_str
        )

        try:
            outputs = self.pipeline(prompt)
            out_text = outputs[0]["generated_text"]
            if out_text.startswith(prompt):
                out_text = out_text[len(prompt):]

            parsed = extract_json(out_text)
        except Exception as e:
            logger.error(f"Error ranking distractors: {e}")
            parsed = None

        selected_distractors = []

        if parsed and isinstance(parsed, dict) and "best_indices" in parsed:
            indices = parsed["best_indices"]
            valid_indices = [
                idx for idx in indices
                if isinstance(idx, int) and 0 <= idx < len(distractors)
            ]
            selected_distractors = [distractors[i] for i in valid_indices]

        return self._ensure_three(selected_distractors, source_pool=distractors)

    def _ensure_three(self, current_selection, source_pool=None):
        result = list(current_selection)

        if source_pool and len(result) < 3:
            remaining = [d for d in source_pool if d not in result]
            needed = 3 - len(result)
            result.extend(remaining[:needed])

        while len(result) < 3:
            result.append("Fallback incorrect option")

        return result[:3]


def apply_seeds():
    set_seed(42)
    random.seed(42)
    np.random.seed(42)


def load_ranker_pipeline():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="auto", dtype="auto"
    )

    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        max_new_tokens=200,
        return_full_text=False,
        eos_token_id=tok.eos_token_id,
    )


def main():
    logger.info("=== STEP 3: Ranking distractors (Index Based) ===")

    apply_seeds()

    try:
        with open(TEMP_EXP_DIST) as f:
            data = json.load(f)
    except FileNotFoundError:
        logger.error(f"File not found: {TEMP_EXP_DIST}")
        return

    pipe = load_ranker_pipeline()
    ranker = DistractorRanker(pipe)
    builder = MCQBuilder()

    results = []

    for item in tqdm(data):
        q = item["question"]
        ans = item["reference_answer"]
        expanded = item.get("expanded_distractors", [])
        raw = item.get("raw_distractors", [])

        clean_dist = clean_candidates(expanded, ans)

        if len(clean_dist) < 3:
            logger.warning(
                f"Expanded insufficient ({len(clean_dist)}) for Q: {q[:30]}... Falling back to raw distractors.")
            combined = clean_dist + raw
            clean_dist = clean_candidates(combined, ans)

        if len(clean_dist) < 3:
            logger.warning(f"Still low candidates after fallback for Q: {q[:30]}... ({len(clean_dist)} valid)")

        best = ranker.rank(q, ans, clean_dist)

        mcq = builder.build(q, ans, best)
        results.append(mcq)

    with open(OUTPUT_MCQ, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Saved {len(results)} MCQs → {OUTPUT_MCQ}")


if __name__ == "__main__":
    main()