"""Direct tests for the training-memory formulas in lfslab.estimator.

Expected values are worked out by hand from the formulas, not by calling the
code under test.
"""

from __future__ import annotations

from lfslab.estimator import (
    ModelSpec,
    RuntimeSpec,
    activation_bytes,
    param_count,
    total_train_memory_bytes,
)


def _tiny_model(**overrides) -> ModelSpec:
    kwargs = dict(
        d_model=16,
        d_ff=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=4,
        vocab_size=100,
    )
    kwargs.update(overrides)
    return ModelSpec(**kwargs)


def test_activation_bytes_hand_computed():
    # 2 * act_coeff * B * T * d_model * n_layers = 2 * 7 * 3 * 5 * 16 * 2
    r = RuntimeSpec(batch_size=3, seq_len=5)
    assert activation_bytes(_tiny_model(), r) == 6720


def test_activation_bytes_scales_with_act_coeff():
    m = _tiny_model()
    save_all = activation_bytes(m, RuntimeSpec(batch_size=2, seq_len=8, act_coeff=20))
    remat = activation_bytes(m, RuntimeSpec(batch_size=2, seq_len=8, act_coeff=1))
    assert save_all == 20 * remat


def test_total_train_memory_is_state_plus_activations():
    m = _tiny_model()
    r = RuntimeSpec(batch_size=3, seq_len=5)
    p = param_count(m)
    # defaults: 2 B/param + 2 B/grad + 2 optimizer states * 4 B = 12 B per param
    assert total_train_memory_bytes(m, r) == 12 * p + 6720


def test_total_train_memory_respects_runtime_byte_widths():
    m = _tiny_model()
    r = RuntimeSpec(
        batch_size=1,
        seq_len=1,
        bytes_param=4,
        bytes_grad=4,
        bytes_opt_state=4,
        num_opt_states=1,
        act_coeff=1,
    )
    p = param_count(m)
    assert total_train_memory_bytes(m, r) == 12 * p + activation_bytes(m, r)


def test_total_train_memory_grows_with_batch_only_through_activations():
    m = _tiny_model()
    small = total_train_memory_bytes(m, RuntimeSpec(batch_size=1, seq_len=4))
    large = total_train_memory_bytes(m, RuntimeSpec(batch_size=4, seq_len=4))
    act_small = activation_bytes(m, RuntimeSpec(batch_size=1, seq_len=4))
    assert large - small == 3 * act_small


def test_tied_embeddings_reduce_total_memory():
    r = RuntimeSpec(batch_size=2, seq_len=4)
    untied = total_train_memory_bytes(_tiny_model(), r)
    tied = total_train_memory_bytes(_tiny_model(tied_embeddings=True), r)
    # Tying removes one d_model x vocab matrix: 16 * 100 params at 12 B each.
    assert untied - tied == 12 * 16 * 100
