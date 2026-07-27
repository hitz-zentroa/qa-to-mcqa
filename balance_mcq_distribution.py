import json
import random
import re

# --- Configuration ---
INPUT_FILE = 'data/miriad/mcqa/imbalanced_mcqa.json'  # Your source file
OUTPUT_FILE = 'data/miriad/mcqa/mcqa.json'  # The resulting file with balanced answers


def clean_option_text(text):
    """
    Removes the "A. ", "B. ", etc., prefix from the option text
    to allow for reordering.
    """
    return re.sub(r'^[A-D]\.\s*', '', text)


def balance_dataset():
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: File {INPUT_FILE} not found. Please create it with your JSON data.")
        return

    total_questions = len(data)
    print(f"Total questions loaded: {total_questions}")

    # 1. Define the target distribution
    # For a perfect balance, we split the total by 4.
    # Example: 40 questions = 10 As, 10 Bs, 10 Cs, 10 Ds.
    target_count = total_questions // 4
    remainder = total_questions % 4

    # Create the pool of target answers
    target_answers = ['A'] * target_count + \
                     ['B'] * target_count + \
                     ['C'] * target_count + \
                     ['D'] * target_count

    # Handle remainders (if total is not divisible by 4) by adding random keys
    if remainder > 0:
        extras = ['A', 'B', 'C', 'D'][:remainder]
        target_answers.extend(extras)

    # 2. Shuffle the target answers pool randomly
    random.shuffle(target_answers)

    # 3. Process each question to match the new key
    for i, item in enumerate(data):
        original_choices = item['choices']
        original_answer_key = item['answer']  # e.g., "B"

        # Convert letter key to index (A=0, B=1, etc.)
        correct_index = ord(original_answer_key) - 65

        # Extract the text of the CORRECT answer
        correct_text = clean_option_text(original_choices[correct_index])

        # Extract the text of the INCORRECT answers (distractors)
        distractors = []
        for idx, opt in enumerate(original_choices):
            if idx != correct_index:
                distractors.append(clean_option_text(opt))

        # Shuffle distractors to ensure variety in their placement
        random.shuffle(distractors)

        # Get the NEW assigned answer key from our shuffled pool
        new_answer_key = target_answers[i]
        new_correct_index = ord(new_answer_key) - 65

        # Reconstruct the choices list
        new_choices_text = [None] * 4

        # Place the correct answer text in the new correct slot
        new_choices_text[new_correct_index] = correct_text

        # Fill the remaining slots with distractors
        distractor_counter = 0
        for idx in range(4):
            if new_choices_text[idx] is None:
                new_choices_text[idx] = distractors[distractor_counter]
                distractor_counter += 1

        # 4. Add the letter prefixes (A., B., etc.) back to the strings
        final_choices = []
        prefixes = ['A. ', 'B. ', 'C. ', 'D. ']
        for idx, text in enumerate(new_choices_text):
            final_choices.append(f"{prefixes[idx]}{text}")

        # Update the JSON object
        item['choices'] = final_choices
        item['answer'] = new_answer_key

    # Save the result
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Success! Balanced data saved to {OUTPUT_FILE}")

    # Final verification of the distribution
    counts = {'A': 0, 'B': 0, 'C': 0, 'D': 0}
    for item in data:
        counts[item['answer']] += 1
    print("New distribution stats:", counts)


if __name__ == "__main__":
    balance_dataset()