import pytest
import torch

from mnemogenomics.model import GPT, GPTConfig, KVCache, RMSNorm


def tiny(**kwargs) -> GPTConfig:
    base = dict(
        block_size=64,
        vocab_size=48,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
        logit_cap=None,
    )
    base.update(kwargs)
    return GPTConfig(**base)


def test_rmsnorm_normalises():
    norm = RMSNorm(16)
    x = torch.randn(4, 16) * 7 + 3
    y = norm(x)
    assert torch.allclose(y.pow(2).mean(-1).sqrt(), torch.ones(4), atol=1e-4)


def test_config_rejects_bad_shapes():
    with pytest.raises(ValueError, match="divisible"):
        tiny(n_embd=30, n_head=4)
    with pytest.raises(ValueError, match="divisible"):
        tiny(n_head=4, n_kv_head=3)


def test_ffn_hidden_defaults_to_multiple_of_64():
    assert tiny(n_embd=256).ffn_hidden % 64 == 0


def test_forward_shapes_and_loss():
    model = GPT(tiny())
    idx = torch.randint(0, 48, (3, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (3, 16, 48)
    assert loss.ndim == 0 and torch.isfinite(loss)
    logits, none = model(idx)
    assert logits.shape == (3, 1, 48) and none is None


def test_loss_mask_selects_only_target_positions():
    torch.manual_seed(0)
    model = GPT(tiny())
    idx = torch.randint(0, 48, (2, 16))
    mask = torch.zeros(2, 16)
    mask[:, 8:] = 1.0
    _, masked = model(idx, idx, loss_mask=mask)
    _, per_token = model(idx, idx, loss_mask=mask, reduction="none")
    assert torch.allclose(masked, per_token.sum() / mask.sum(), atol=1e-5)
    # Positions outside the mask contribute nothing.
    assert torch.allclose(per_token[:, :8], torch.zeros(2, 8))


def test_tied_embeddings_share_storage():
    model = GPT(tiny(tie_embeddings=True))
    assert model.lm_head.weight.data_ptr() == model.embed.weight.data_ptr()
    untied = GPT(tiny(tie_embeddings=False))
    assert untied.lm_head.weight.data_ptr() != untied.embed.weight.data_ptr()


def test_causality_future_tokens_cannot_influence_the_past():
    torch.manual_seed(0)
    model = GPT(tiny()).eval()
    idx = torch.randint(0, 48, (1, 12))
    with torch.no_grad():
        full, _ = model(idx, idx)
        prefix, _ = model(idx[:, :6], idx[:, :6])
    assert torch.allclose(full[:, :6], prefix, atol=1e-5)


def test_block_diagonal_attention_isolates_documents():
    torch.manual_seed(0)
    model = GPT(tiny(block_diagonal_attention=True)).eval()
    a = torch.randint(0, 48, (1, 6))
    b = torch.randint(0, 48, (1, 6))
    packed = torch.cat([a, b], dim=1)
    doc_ids = torch.tensor([[1] * 6 + [2] * 6])
    with torch.no_grad():
        joint, _ = model(packed, packed, doc_ids=doc_ids)
        alone_a, _ = model(a, a)
        alone_b, _ = model(b, b)
    # Each document's logits match what it would get on its own.
    assert torch.allclose(joint[:, :6], alone_a, atol=1e-5)
    assert torch.allclose(joint[:, 6:], alone_b, atol=1e-5)


def test_padding_rows_do_not_produce_nans():
    model = GPT(tiny()).eval()
    idx = torch.randint(0, 48, (1, 12))
    doc_ids = torch.tensor([[1] * 6 + [0] * 6])  # second half is padding
    with torch.no_grad():
        logits, loss = model(idx, idx, doc_ids=doc_ids)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(tiny()).eval()
    idx = torch.randint(0, 48, (2, 20))
    with torch.no_grad():
        reference, _ = model(idx, idx)
        cache = KVCache.allocate(model.config, 2, 20, torch.device("cpu"), torch.float32)
        # Prefill the first 12, then step one token at a time.
        step, _ = model(idx[:, :12], cache=cache, cache_offset=0)
        assert torch.allclose(step[:, -1], reference[:, 11], atol=1e-4)
        for position in range(12, 20):
            step, _ = model(idx[:, position : position + 1], cache=cache, cache_offset=position)
            assert torch.allclose(step[:, -1], reference[:, position], atol=1e-4)
        assert cache.length == 20


def test_forward_with_past_matches_full_forward():
    torch.manual_seed(0)
    model = GPT(tiny()).eval()
    idx = torch.randint(0, 48, (1, 10))
    with torch.no_grad():
        reference, _ = model(idx, idx)
        past = None
        for position in range(10):
            logits, past = model.forward_with_past(idx[:, position : position + 1], past)
            assert torch.allclose(logits[:, -1], reference[:, position], atol=1e-4)
        assert past[0][0].shape[2] == 10


def test_grouped_query_attention_runs_and_shrinks_the_cache():
    model = GPT(tiny(n_head=4, n_kv_head=1)).eval()
    idx = torch.randint(0, 48, (1, 8))
    with torch.no_grad():
        logits, _ = model(idx, idx)
    assert logits.shape == (1, 8, 48)
    cache = KVCache.allocate(model.config, 1, 8, torch.device("cpu"), torch.float32)
    assert cache.key[0].shape[1] == 1


def test_logit_cap_bounds_outputs():
    model = GPT(tiny(logit_cap=5.0)).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(1000.0)
        logits, _ = model(torch.randint(0, 48, (1, 4)), torch.randint(0, 48, (1, 4)))
    assert logits.abs().max() <= 5.0 + 1e-4


def test_optimizer_groups_exclude_norms_and_embeddings():
    model = GPT(tiny())
    optimizer = model.configure_optimizers(0.1, 1e-3, (0.9, 0.95), "cpu")
    decay, no_decay = optimizer.param_groups
    assert decay["weight_decay"] == 0.1
    assert no_decay["weight_decay"] == 0.0
    decay_ptrs = {p.data_ptr() for p in decay["params"]}
    assert model.embed.weight.data_ptr() not in decay_ptrs
    assert model.blocks[0].attn_norm.weight.data_ptr() not in decay_ptrs
    assert model.blocks[0].ffn.down.weight.data_ptr() in decay_ptrs


def test_block_size_guard():
    model = GPT(tiny(block_size=16))
    with pytest.raises(ValueError, match="exceeds block_size"):
        model(torch.randint(0, 48, (1, 17)))


def test_a_few_steps_of_training_reduce_the_loss():
    torch.manual_seed(0)
    model = GPT(tiny(n_layer=2, n_embd=64))
    optimizer = model.configure_optimizers(0.0, 3e-3, (0.9, 0.95), "cpu")
    # A memorisable batch: the loss must fall.
    idx = torch.randint(0, 48, (4, 32))
    losses = []
    for _ in range(40):
        _, loss = model(idx, idx)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.5 * losses[0]
