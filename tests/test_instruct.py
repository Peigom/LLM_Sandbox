import unittest

from llm.preprocessing.prepare_instruct import encode_pair, select
from llm.tokenization.tokenizer import Tokenizer


class InstructTest(unittest.TestCase):
    def test_shifted_targets(self):
        tokenizer = Tokenizer()
        ids, start = encode_pair(tokenizer, " Mitä? ", " Öljyä. ")
        self.assertEqual(ids[0], tokenizer.BOS)
        self.assertEqual(tokenizer.decode(ids[:start]), "Käyttäjä: Mitä?\nAvustaja:\n")
        targets = ids[1:]
        self.assertEqual(targets[start - 1:], tokenizer.encode("Öljyä.", eos=True))

    def test_selection(self):
        def row(question, answer):
            return dict(id=question, domain="Chat", messages=[
                dict(role="user", content=question), dict(role="assistant", content=answer)])

        rows = [row("A", " "), row("A", "1"), row(" a ", "2"),
                row("B", "x" * 512), row("C", "3")]
        result = select(rows, Tokenizer(), 2)
        self.assertEqual([r["answer"] for r in result], ["1", "3"])
