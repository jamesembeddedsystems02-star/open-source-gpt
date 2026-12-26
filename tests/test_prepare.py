import numpy as np

from osgpt import prepare
from osgpt.tokenizer import Tokenizer


def test_separator_splits_documents(tmp_path):
    src = tmp_path / "stories.txt"
    src.write_text("the cat sat.\n<|endoftext|>\nthe dog ran.\n<|endoftext|>\nthe end.\n<|endoftext|>\n" * 5, encoding="utf-8")
    out = tmp_path / "data"
    prepare.main(["--input", str(src), "--out", str(out), "--vocab-size", "270",
                  "--separator", "<|endoftext|>", "--val-fraction", "0.2"])

    tok = Tokenizer.load(out / "tokenizer.json")
    train = np.fromfile(out / "train.bin", dtype=np.uint16)
    val = np.fromfile(out / "val.bin", dtype=np.uint16)
    ids = np.concatenate([train, val])
    assert (ids == tok.eot_id).sum() == 15  # one end-of-text per document
    assert ids.max() < tok.vocab_size
    assert "<|endoftext|>" not in tok.decode(ids.tolist())
    assert tok.decode(ids[: list(ids).index(tok.eot_id)].tolist()) == "the cat sat."
