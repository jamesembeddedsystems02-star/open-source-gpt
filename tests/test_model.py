import pytest

torch = pytest.importorskip("torch")

from osgpt.model import GPT, PRESETS, GPTConfig  # noqa: E402
from osgpt.sample import generate  # noqa: E402
from osgpt.train import main as train_main  # noqa: E402


def tiny(**kw):
    return GPT(GPTConfig(vocab_size=100, **{**PRESETS["tiny"], **kw}))


def test_forward_shapes_and_initial_loss():
    torch.manual_seed(0)
    model = tiny()
    x = torch.randint(0, 100, (4, 32))
    y = torch.randint(0, 100, (4, 32))
    logits, loss = model(x, y)
    assert logits.shape == (4, 32, 100)
    # An untrained model should be close to uniform: loss ~ ln(100) = 4.6
    assert 4.0 < loss.item() < 5.2


def test_causality():
    """Changing a later token must not change earlier predictions."""
    torch.manual_seed(0)
    model = tiny().eval()
    a = torch.randint(0, 100, (1, 16))
    b = a.clone()
    b[0, -1] = (b[0, -1] + 1) % 100
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :-1], lb[0, :-1], atol=1e-5)
    assert not torch.allclose(la[0, -1], lb[0, -1], atol=1e-5)


def test_overfits_one_batch():
    torch.manual_seed(0)
    model = tiny()
    x = torch.randint(0, 100, (4, 32))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        _, loss = model(x, y)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_generate_length_and_block_limit():
    model = tiny().eval()
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), 80)  # longer than block_size
    assert out.shape == (1, 81)
    with pytest.raises(ValueError):
        model(torch.zeros((1, 65), dtype=torch.long))


def test_train_and_sample_end_to_end(tmp_path):
    data = tmp_path / "input.txt"
    data.write_text("abc abd abe abf. the cat sat on the mat. " * 400, encoding="utf-8")
    out = tmp_path / "out"
    args = ["--data", str(data), "--out", str(out), "--preset", "tiny", "--vocab-size", "300",
            "--steps", "150", "--batch-size", "16", "--eval-every", "50", "--lr", "3e-3",
            "--warmup", "10", "--device", "cpu"]
    best = train_main(args)
    assert best < 2.0  # far below the ~5.7 of a uniform guess over 300 tokens
    text = generate(out, "the cat", max_new_tokens=20)
    assert text.startswith("the cat")
