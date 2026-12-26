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


@pytest.mark.parametrize("n_kv_head", [0, 1])
def test_cache_matches_full_recompute(n_kv_head):
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=100, block_size=16, n_layer=2, n_head=2,
                          n_kv_head=n_kv_head, n_embd=32)).eval()
    prompt = torch.randint(0, 100, (2, 5))
    fast = model.generate(prompt, 11, temperature=0, use_cache=True)
    slow = model.generate(prompt, 11, temperature=0, use_cache=False)
    assert torch.equal(fast, slow)  # 5 + 11 = 16 tokens, still inside the context window

    # logits must agree too, not only the argmax
    full, _ = model(fast)
    cache = [{} for _ in model.blocks]
    first, _ = model(fast[:, :7], cache=cache, pos=0)
    rest = [model(fast[:, t : t + 1], cache=cache, pos=t)[0] for t in range(7, 16)]
    assert torch.allclose(torch.cat([first, *rest], dim=1), full, atol=1e-4)


def test_cache_slides_past_context_window():
    model = tiny().eval()
    out = model.generate(torch.zeros((1, 3), dtype=torch.long), 60, use_cache=True)
    assert out.shape == (1, 63)

    cache = [{} for _ in model.blocks]
    for t in range(40):  # feed more tokens than the 16-token window holds
        model(torch.zeros((1, 1), dtype=torch.long), cache=cache, pos=t)
    assert all(c["k"].size(2) == 16 and c["v"].size(2) == 16 for c in cache)


def test_top_p_limits_choices():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    torch.manual_seed(0)
    picks = {GPT._sample(logits, 1.0, None, 0.7).item() for _ in range(200)}
    assert picks == {0, 1}  # 0.5 + 0.3 reaches 0.7, the tail is cut
    assert GPT._sample(logits, 1.0, None, 0.1).item() == 0  # always keeps the top token


def test_rejects_too_long_input():
    with pytest.raises(ValueError):
        tiny()(torch.zeros((1, 17), dtype=torch.long))
