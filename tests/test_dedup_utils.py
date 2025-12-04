import unittest

from validation.validators.dedup_validator import canonical_hash, canonical_text


class TestDedupUtils(unittest.TestCase):
    def test_canonical_text(self) -> None:
        ex = {"input": {"prompt": " Hello "}, "output": {"primary": " World "}}
        text = canonical_text(ex)
        self.assertEqual(text, "Hello\nWorld")

    def test_canonical_hash_stable(self) -> None:
        text = "hello\nworld"
        h1 = canonical_hash(text)
        h2 = canonical_hash(text)
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)


if __name__ == "__main__":
    unittest.main()
