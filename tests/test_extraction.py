"""Extraction helpers that do not need the trained model."""
import random

import layout_parser as lp


def test_line_item_parser_matches_ground_truth_on_synthetic_invoices():
    rng = random.Random(5)
    for _ in range(10):
        _, words, expected = lp.make_invoice(rng, lp.TEST_VENDORS)
        found = [{k: v for k, v in item.items() if k != "arithmetic_ok"}
                 for item in lp.parse_line_items(words, lp.WIDTH)]
        assert found == expected["line_items"]


def test_boxes_are_scaled_to_0_1000():
    assert lp.normalize_box([0, 0, 1654, 2339], 1654, 2339) == [0, 0, 1000, 1000]
    assert lp.normalize_box([-5, 0, 5000, 10], 1654, 2339)[0] == 0


class StubTokenizer:
    cls_token_id, sep_token_id, unk_token = 101, 102, "[UNK]"

    def tokenize(self, word):
        return [word[i:i + 3] for i in range(0, len(word), 3)]

    def convert_tokens_to_ids(self, tokens):
        return [5] * len(tokens)


def test_long_pages_are_split_without_losing_words():
    _, words, _ = lp.make_invoice(random.Random(1), lp.TRAIN_VENDORS)
    chunks = lp.encode_page(words, lp.WIDTH, lp.HEIGHT, StubTokenizer(), max_length=40)
    assert len(chunks) > 1
    assert all(len(c["input_ids"]) == len(c["bbox"]) <= 40 for c in chunks)
    indexes = [i for c in chunks for i in c["word_index"] if i is not None]
    assert indexes == list(range(len(words)))
