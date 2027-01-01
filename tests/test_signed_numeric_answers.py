"""Regression for signed answers in the numeric generation scorers."""

import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_functions(path, *names):
    # Execute the actual scorer bodies without importing the GPU model stack.
    source = ast.parse((ROOT / path).read_text(encoding="utf-8"), str(path))
    selected = [
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in selected} == set(names)
    env = {"re": re}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), env)
    return env


def numeric_scorers():
    shared = load_functions("utils/eval_utils.py", "test_answer", "find_answer")
    for path in ("ATV_evaluate.py", "ATV_training.py"):
        env = load_functions(path, "test_answer")
        env["find_answer"] = shared["find_answer"]
        yield path, env["test_answer"], True
    yield "utils/eval_utils.py", shared["test_answer"], False


class SignedNumericAnswerTest(unittest.TestCase):
    def assert_answer(self, response, gold, expected):
        for path, scorer, uses_template in numeric_scorers():
            with self.subTest(source=path):
                if uses_template:
                    parsed, score = scorer(response, gold, "Q: {input}")
                    self.assertEqual((parsed, score), (expected, int(expected is not None)))
                else:
                    parsed, error = scorer(response, gold)
                    self.assertEqual(error, int(expected is None))
                    if expected is not None:
                        self.assertEqual(parsed, expected)

    def test_negative_integer_remains_negative(self):
        self.assert_answer("Two less three gives -1.", "The answer is -1.", "-1")

    def test_negative_cannot_match_positive_gold(self):
        self.assert_answer("Prediction: -5", "The answer is 5.", None)

    def test_positive_cannot_match_negative_gold(self):
        self.assert_answer("Prediction: 5", "The answer is -5.", None)

    def test_negative_grouped_number(self):
        self.assert_answer("Answer: -1,200.5", r"\boxed{-1,200.5}", "-1,200.5")

    def test_negative_fraction(self):
        self.assert_answer("Final result -3/4.", r"\boxed{-3/4}", "-3/4")

    def test_existing_positive_format_and_prompt_cutoff(self):
        self.assert_answer("Work: 5+3. Final: 8.\nQ: 77?", "The answer is 8.", "8")

    def test_compact_subtraction_does_not_reinterpret_the_last_token(self):
        # Existing lexical scoring reads 5 here; it does not evaluate 12-5.
        self.assert_answer("Work: 12-5", "The answer is 5.", "5")
        self.assert_answer("Work: (12)-5", "The answer is 5.", "5")

    def test_existing_no_number_result(self):
        self.assert_answer("I do not know.", "The answer is 8.", None)


if __name__ == "__main__":
    unittest.main()
