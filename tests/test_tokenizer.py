from osgpt.tokenizer import EOT, USER, BPETokenizer

TEXT = "the quick brown fox jumps over the lazy dog. " * 50 + "नमस्ते दुनिया 🚗 ECU\n\ttabs"


def test_roundtrip_and_compression():
    tok = BPETokenizer.train(TEXT, 300)
    ids = tok.encode(TEXT)
    assert tok.decode(ids) == TEXT
    assert len(ids) < len(TEXT.encode("utf-8"))
    assert max(ids) < tok.vocab_size


def test_unseen_text_roundtrips():
    tok = BPETokenizer.train(TEXT, 300)
    s = "Zebra ünïcödé 你好 — never seen"
    assert tok.decode(tok.encode(s)) == s


def test_specials_are_single_tokens():
    tok = BPETokenizer.train(TEXT, 300)
    ids = tok.encode(f"{USER}hi{EOT}")
    assert ids[0] == tok.special_ids[USER]
    assert ids[-1] == tok.eot_id
    assert tok.decode(ids) == f"{USER}hi{EOT}"


def test_save_load(tmp_path):
    tok = BPETokenizer.train(TEXT, 300)
    tok.save(tmp_path / "tok.json")
    again = BPETokenizer.load(tmp_path / "tok.json")
    assert again.encode(TEXT) == tok.encode(TEXT)
    assert again.vocab_size == tok.vocab_size
