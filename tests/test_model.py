import math

import pytest

torch = pytest.importorskip("torch")

from osgpt.model import GPT, GPTConfig  # noqa: E402


def tiny():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=100, block_size=16, n_layer=2, n_head=2, n_embd=32))


def test_forward_shapes_and_initial_loss():
    model = tiny()
    x = torch.randint(0, 100, (4, 16))
    logits, loss = model(x, x)
    assert logits.shape == (4, 16, 100)
    assert abs(loss.item() - math.log(100)) < 1.0  # untrained model is roughly uniform


def test_grouped_query_attention():
    model = GPT(GPTConfig(vocab_size=100, block_size=16, n_layer=1, n_head=4, n_kv_head=2, n_embd=32))
    x = torch.randint(0, 100, (2, 16))
    assert model(x)[0].shape == (2, 16, 100)
    full = GPT(GPTConfig(vocab_size=100, block_size=16, n_layer=1, n_head=4, n_embd=32))
    assert model.num_params() < full.num_params()


def test_causal_future_tokens_do_not_affect_past():
    model = tiny().eval()
    a = torch.randint(0, 100, (1, 16))
    b = a.clone()
    b[0, -1] = (b[0, -1] + 1) % 100
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, :-1], lb[0, :-1], atol=1e-5)


def test_overfits_one_batch():
    model = tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, 100, (2, 16))
    y = torch.roll(x, -1, dims=1)
    for _ in range(200):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2


def test_generate_handles_context_longer_than_block():
    model = tiny().eval()
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=40)
    assert out.shape == (1, 41)


def test_rejects_too_long_input():
    with pytest.raises(ValueError):
        tiny()(torch.zeros((1, 17), dtype=torch.long))
