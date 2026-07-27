import json
import re
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch
from scripts.prompts import PROMPTS

# Paths configuration
INPUT_PATH = "data/miriad/tmp/raw_distractors.json"
OUTPUT_PATH = "data/miriad/tmp/expanded_distractors.json"
MODEL = "meta-llama/Llama-3.3-70B-Instruct"


def load_expander():
    """
    Loads the model and tokenizer with the specific parameters requested.
    Updated parameters to encourage creativity (higher temp) and longer outputs.
    """
    print(f"Loading model: {MODEL}...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        device_map="auto",
        dtype="auto"
    )

    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tok,
        do_sample=True,
        temperature=0.7,
        top_p=0.95,
        max_new_tokens=400,
        return_full_text=False,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.eos_token_id
    )


def clean_direct_output(text):
    """
    Cleans the output in case the model includes conversational filler
    or surrounding quotes.
    """
    text = text.strip()

    # 1. Remove surrounding quotes if present
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]

    # 2. Remove common chat prefixes (e.g., "Sure...", "Output:")
    patterns = [
        r"^Sure, here is.*?:",
        r"^Here is the rewritten.*?:",
        r"^Rewritten distractor:",
        r"^### Rewritten Distractor:",
        r"^Output:",
        r"^The rewritten option:",
    ]

    for pat in patterns:
        text = re.sub(pat, "", text, flags=re.IGNORECASE).strip()

    return text


def expand_one(pipe, question, answer, distractor):
    """
    Generates a single expanded distractor based on the correct answer's style.
    Now requires 'question' context to generate plausible filler.
    """
    # 1. Load prompt configuration
    p_conf = PROMPTS["expand_distractor"]

    # 2. Construct messages using Llama 3 native roles (System + User)
    # This separation is more effective than concatenation for instruction following.
    messages = [
        {
            "role": "system",
            "content": p_conf["system"]
        },
        {
            "role": "user",
            "content": p_conf["user"].format(
                question=question,
                answer=answer,
                distractor=distractor
            )
        }
    ]

    try:
        # Run inference
        out = pipe(messages)
        raw_output = out[0]["generated_text"]

        # 3. Clean the output
        final_text = clean_direct_output(raw_output)

        # Safety check: if output is empty, return original
        if not final_text:
            return distractor

        return final_text

    except Exception as e:
        print(f"Error expanding: {e}")
        return distractor


def main():
    print(f"Loading raw distractors from {INPUT_PATH}...")
    try:
        with open(INPUT_PATH) as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Input file not found.")
        return

    pipe = load_expander()

    output = []

    # Iterate through the dataset
    for item in tqdm(data, desc="Expanding distractors"):
        q = item["question"]
        ans = item["reference_answer"]  # Ensure this key matches your JSON source
        raw = item.get("raw_distractors", [])  # Ensure this key matches your JSON source

        # Handle empty raw distractors
        if not raw:
            raw = []

        expanded = []
        for d in raw:
            # Basic validation
            if not isinstance(d, str) or len(d.strip()) < 2:
                continue

            # Skip if the distractor is accidentally the correct answer
            if d == ans:
                continue

            # Generate new distractor passing the QUESTION as context
            new_d = expand_one(pipe, q, ans, d)
            expanded.append(new_d)

        output.append({
            "question": q,
            "reference_answer": ans,
            "raw_distractors": raw,
            "expanded_distractors": expanded
        })

    print(f"Saving expanded distractors → {OUTPUT_PATH}")
    with open(OUTPUT_PATH, "w", encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print("Done.")


if __name__ == "__main__":
    main()