PROMPTS = {
    "generate_distractors": {
        "system": """You are an expert medical educator who generates plausible but incorrect multiple-choice distractors.

Rules:
- Distractors must be medically plausible but clearly incorrect.
- They must not overlap with or imply the correct answer.
- They must be SIMILAR IN LENGTH to the correct answer.
- They must be diverse and non-redundant.
- You MUST output ONLY a valid JSON array of exactly 10 strings.
- Do NOT output explanations or commentary.
- Do NOT output anything before or after the JSON.""",

        "user": """Question:
{question}

Correct answer:
{answer}

TASK:
Generate exactly 10 high-quality incorrect distractors that follow all rules.

OUTPUT FORMAT (strict):
[
  "distractor one",
  "distractor two",
  "..."
]
Return ONLY the JSON array.""",

        "variables": ["question", "answer"],
    },

    "rank_distractors": {
        "system": """You are an expert evaluator of medical MCQ distractors.
You will be provided with a Question, the Correct Answer, and a numbered list of Candidate Distractors.

Your task is to identify the INDICES (numbers) of the 3 best distractors.

Criteria for best distractors:
1. Medically plausible but incorrect.
2. Not redundant with each other.
3. Not a rephrasing of the correct answer.

OUTPUT FORMAT:
Return ONLY a JSON object with the list of indices (0-based integers).
Example: {{"best_indices": [0, 4, 7]}}
""",

        "user": """
Question:
{question}

Correct Answer:
{answer}

Candidate Distractors:
{distractors}

TASK:
Return the JSON object with the indices of the 3 best distractors.
""",

        "variables": ["question", "answer", "distractors"],
    },


    "expand_distractor": {
        "system": "You are a medical psychometrician specialized in eliminating 'length cue' bias in board-style exams. Your goal is to make the Distractor indistinguishable from the Reference Answer by mirroring its syntactic structure, technical density, and visual footprint. You prioritize structural symmetry over creative expansion.",

        "user": "### CONTEXT\nThe current distractor creates length bias. You must recalibrate it to match the Reference Answer's profile.\n\n### INPUT DATA\n**Question:** \"{question}\"\n**Reference Answer (The Pattern):** \"{answer}\"\n**Draft Distractor (The Concept):** \"{distractor}\"\n\n### INSTRUCTIONS\n1. SYNTACTIC MIRRORING: Identify the grammatical structure of the Reference Answer (e.g., [Mechanism] leading to [Effect]). Rewrite the Distractor using this exact same template.\n\n2. LENGTH CALIBRATION: The output must be within +/- 3 words of the Reference Answer. Do not exceed this range.\n\n3. TECHNICAL DENSITY: Match the number of specific medical entities (enzymes, receptors, anatomical sites) used in the Reference Answer. Use high-level terminology to reach the target length rather than simple adjectives.\n\n4. FACTUALITY: Ensure the final text remains medically incorrect for the given question.\n\n5. OUTPUT RULE: Provide ONLY the final rewritten text. No quotes, no preamble, no explanations.\n\n### REWRITTEN DISTRACTOR:",

        "variables": ["question", "answer", "distractor"]
    }
}
