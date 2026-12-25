from osgpt.tokenizer import Tokenizer

TEXT = "the cat sat on the mat. the cat ate the rat.\n" * 20


def test_roundtrip_including_unseen_text():
    tok = Tokenizer.train(TEXT, 300)
    for s in (TEXT, "unseen words, ünïcödé, 日本語, emoji 🚗\n\n  tabs\tand spaces  ", ""):
        assert tok.decode(tok.encode(s)) == s


def test_merges_compress_and_ids_in_range():
    tok = Tokenizer.train(TEXT, 300)
    ids = tok.encode(TEXT)
    assert len(ids) < len(TEXT.encode()) / 2
    assert all(0 <= i < tok.vocab_size for i in ids)
    assert tok.eot_id == tok.vocab_size - 1


def test_save_load(tmp_path):
    tok = Tokenizer.train(TEXT, 280)
    tok.save(tmp_path / "t.json")
    again = Tokenizer.load(tmp_path / "t.json")
    assert again.encode(TEXT) == tok.encode(TEXT)


def test_training_is_deterministic():
    assert Tokenizer.train(TEXT, 290).merges == Tokenizer.train(TEXT, 290).merges
