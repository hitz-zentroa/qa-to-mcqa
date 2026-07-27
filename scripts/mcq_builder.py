import random


class MCQBuilder:
    def normalize(self, s):
        return " ".join(s.lower().strip().split())

    def filter_distractors(self, correct_answer, distractors):
        norm_correct = self.normalize(correct_answer)
        filtered = []

        for d in distractors:
            if not isinstance(d, str):
                continue
            if self.normalize(d) != norm_correct:
                filtered.append(d.strip())

        return filtered[:3]

    def build(self, question, correct_answer, distractors):
        distractors = self.filter_distractors(correct_answer, distractors)

        # fallback
        while len(distractors) < 3:
            distractors.append("Incorrect fallback option")

        choices = distractors + [correct_answer]
        random.shuffle(choices)

        labels = ["A", "B", "C", "D"]
        labeled = dict(zip(labels, choices))

        norm_correct = self.normalize(correct_answer)
        correct_letter = "D"
        for k, v in labeled.items():
            if self.normalize(v) == norm_correct:
                correct_letter = k
                break

        return {
            "question": question,
            "choices": [f"{k}. {v}" for k, v in labeled.items()],
            "answer": correct_letter
        }
