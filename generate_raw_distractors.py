import json
import random
import numpy as np
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, set_seed
from scripts.generate_distractors import DistractorGenerator
from scripts.setup_logging import setup_logger


logger = setup_logger()

INPUT_PATH = "data/miriad/qa/qa_simplified.json"
TEMP_RAW_DIST = "data/miriad/tmp/raw_distractors.json"

MODEL = "meta-llama/Llama-3.3-70B-Instruct"


def apply_seeds():
    set_seed(42)
    random.seed(42)
    np.random.seed(42)


def load_generator():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, device_map="auto", dtype="auto"
    )

    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=1000,
        return_full_text=False,
        eos_token_id=tok.eos_token_id,
    )


def main():
    logger.info("=== STEP 1: Generating distractors ===")

    apply_seeds()

    logger.info(f"Loading dataset from {INPUT_PATH}")
    with open(INPUT_PATH) as f:
        dataset = json.load(f)
    logger.info(f"Loaded {len(dataset)} items")

    logger.info(f"Loading model: {MODEL}")
    pipe = load_generator()
    logger.info("Model loaded.")

    generator = DistractorGenerator(pipe)
    output = []

    for idx, item in enumerate(tqdm(dataset), 1):
        q = item["question"]
        ans = item["reference_answer"]

        logger.info(f"[{idx}/{len(dataset)}] Processing question: {q[:80]}")

        raw = generator.generate(q, ans)

        if not raw:
            logger.error(f"[ERROR] No distractors parsed for Q: {q[:80]}...")

        output.append({
            "question": q,
            "reference_answer": ans,
            "raw_distractors": raw
        })

    with open(TEMP_RAW_DIST, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Saved raw distractors → {TEMP_RAW_DIST}")


if __name__ == "__main__":
    main()
