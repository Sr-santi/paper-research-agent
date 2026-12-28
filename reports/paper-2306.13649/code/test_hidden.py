import numpy as np
import pytest


def _softmax_last(x):
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def test_softmax_basic_uniform_and_shape():
    from method import softmax
    out = softmax(np.array([0.0, 0.0]), 1.0)
    assert out.shape == (2,)
    assert out.dtype == np.float64
    assert np.allclose(out, [0.5, 0.5], atol=1e-12)

    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    out2 = softmax(logits)
    assert out2.shape == (2, 3)
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    exp = exp / exp.sum(axis=-1, keepdims=True)
    assert np.allclose(out2, exp, atol=1e-12)
    assert np.allclose(out2.sum(axis=-1), np.ones(2), atol=1e-12)


def test_softmax_temperature_changes_result():
    from method import softmax
    logits = np.array([0.0, 1.0])
    t1 = softmax(logits, 1.0)
    t2 = softmax(logits, 2.0)
    # scaled = [0, 0.5]
    e = np.exp(np.array([0.0, 0.5]) - 0.5)
    expected = e / e.sum()
    assert np.allclose(t1, np.array([1.0, np.e]) / (1.0 + np.e), atol=1e-12)
    assert np.allclose(t2, expected, atol=1e-12)
    assert not np.allclose(t1, t2, atol=1e-6)


def test_softmax_temperature_zero_or_negative_raises_even_for_empty():
    from method import softmax
    logits = np.array([1.0, 2.0])
    for t in (0.0, -0.5):
        with pytest.raises(ValueError):
            softmax(logits, temperature=t)
    empty = np.empty((2, 0))
    with pytest.raises(ValueError):
        softmax(empty, temperature=0.0)
    with pytest.raises(ValueError):
        softmax(empty, temperature=-1.0)


def test_softmax_empty_last_axis_returns_empty_float():
    from method import softmax
    empty = np.empty((3, 0))
    out = softmax(empty, 1.0)
    assert out.shape == (3, 0)
    assert np.issubdtype(out.dtype, np.floating)
    assert out.size == 0


def test_softmax_stability_with_large_values_and_shift_invariance():
    from method import softmax
    logits = np.array([1000.0, 1000.0])
    out = softmax(logits, 1.0)
    assert np.allclose(out, [0.5, 0.5], atol=1e-12)
    base = np.array([0.3, 1.7, -2.0])
    shifted = base + 50.0
    assert np.allclose(softmax(base, 0.7), softmax(shifted, 0.7), atol=1e-12)


def test_generalized_jsd_example_value_and_type():
    from method import generalized_jsd
    teacher = np.array([1.0, 0.0])
    student = np.array([0.5, 0.5])
    val = generalized_jsd(teacher, student, 0.5)
    assert isinstance(val, float)
    # hand: mix=[0.75,0.25]; KL(t||mix)=1*log(1/0.75); KL(s||mix)=0.5*log(0.5/0.75)+0.5*log(0.5/0.25)
    kl_t = np.log(1.0 / 0.75)
    kl_s = 0.5 * np.log(0.5 / 0.75) + 0.5 * np.log(0.5 / 0.25)
    expected = 0.5 * kl_t + 0.5 * kl_s
    assert val == pytest.approx(expected, abs=1e-9)
    assert val == pytest.approx(0.21576155, abs=1e-6)


def test_generalized_jsd_beta_endpoints_return_zero_exactly():
    from method import generalized_jsd
    teacher = np.array([1.0, 0.0])
    student = np.array([0.0, 1.0])
    assert generalized_jsd(teacher, student, 0.0) == 0.0
    assert generalized_jsd(teacher, student, 1.0) == 0.0


def test_generalized_jsd_beta_out_of_range_and_shape_validation():
    from method import generalized_jsd
    a = np.array([0.5, 0.5])
    b = np.array([0.5, 0.5])
    for beta in (-0.1, 1.1):
        with pytest.raises(ValueError):
            generalized_jsd(a, b, beta)
    with pytest.raises(ValueError):
        generalized_jsd(np.array([0.5, 0.5]), np.array([0.5, 0.5, 0.0]), 0.5)
    with pytest.raises(ValueError):
        generalized_jsd(np.array(0.5), np.array(0.5), 0.5)


def test_generalized_jsd_ndim_and_zero_length_dimensions():
    from method import generalized_jsd
    # 1-D -> scalar
    v = generalized_jsd(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.5)
    assert isinstance(v, float)
    # same distributions -> 0
    assert generalized_jsd(np.array([0.4, 0.6]), np.array([0.4, 0.6]), 0.3) == pytest.approx(0.0, abs=1e-12)
    # leading shape averages: two identical 1-D rows -> same as one row
    t = np.array([[1.0, 0.0], [1.0, 0.0]])
    s = np.array([[0.0, 1.0], [0.0, 1.0]])
    v2 = generalized_jsd(t, s, 0.5)
    assert v2 == pytest.approx(v, abs=1e-12)
    # zero-length last axis -> 0.0
    assert generalized_jsd(np.empty((2, 0)), np.empty((2, 0)), 0.5) == 0.0
    # zero leading positions -> 0.0
    assert generalized_jsd(np.empty((0, 2)), np.empty((0, 2)), 0.5) == 0.0


def test_sample_sequence_shape_dtype_and_zero_length():
    from method import sample_sequence
    vocab = 2
    logits = np.zeros((2, vocab + 1, vocab))
    rng = np.random.default_rng(0)
    out = sample_sequence(0, logits, 4, rng)
    assert out.shape == (4,)
    assert out.dtype == np.int64
    assert np.all((out >= 0) & (out < vocab))
    empty = sample_sequence(1, logits, 0, rng)
    assert empty.shape == (0,)
    assert empty.dtype == np.int64


def test_sample_sequence_deterministic_same_seed_and_only_given_context():
    from method import sample_sequence
    vocab = 3
    logits = np.zeros((2, vocab + 1, vocab))
    # make context 1 produce token 2 always, context 0 produce token 0 always
    logits[1, :, 2] = 50.0
    logits[0, :, 0] = 50.0
    a = sample_sequence(1, logits, 5, np.random.default_rng(42))
    b = sample_sequence(1, logits, 5, np.random.default_rng(42))
    assert np.array_equal(a, b)
    assert np.all(a == 2)
    c = sample_sequence(0, logits, 5, np.random.default_rng(42))
    assert np.all(c == 0)


def test_sample_sequence_validation_errors():
    from method import sample_sequence
    vocab = 2
    good = np.zeros((2, vocab + 1, vocab))
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_sequence(0, good, 1, rng, temperature=0.0)
    with pytest.raises(ValueError):
        sample_sequence(0, good, -1, rng)
    with pytest.raises(ValueError):
        sample_sequence(-1, good, 1, rng)
    with pytest.raises(ValueError):
        sample_sequence(2, good, 1, rng)
    with pytest.raises(ValueError):
        sample_sequence(0, np.zeros((2, 3, 2)), 1, rng)  # second axis wrong
    with pytest.raises(ValueError):
        sample_sequence(0, np.zeros((2, 1, 0)), 1, rng)  # vocab_size 0, length > 0


def test_sequence_discrepancy_identical_returns_zero_and_empty_returns_zero():
    from method import sequence_discrepancy
    vocab = 2
    logits = np.array([[[0.3, -0.2], [1.0, 0.0], [0.0, 1.0]],
                       [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]])
    tokens = np.array([0, 1, 0], dtype=np.int64)
    val = sequence_discrepancy(0, tokens, logits, logits.copy(), 0.5)
    assert isinstance(val, float)
    assert val == pytest.approx(0.0, abs=1e-9)
    empty = np.empty(0, dtype=np.int64)
    val0 = sequence_discrepancy(0, empty, logits, logits, 0.5)
    assert isinstance(val0, float)
    assert val0 == 0.0


def test_sequence_discrepancy_validation_and_token_range():
    from method import sequence_discrepancy
    vocab = 2
    logits = np.zeros((2, vocab + 1, vocab))
    with pytest.raises(ValueError):
        sequence_discrepancy(0, np.zeros((2, 2), dtype=np.int64), logits, logits, 0.5)
    with pytest.raises(ValueError):
        sequence_discrepancy(0, np.array([0.0, 1.0]), logits, logits, 0.5)
    with pytest.raises(ValueError):
        sequence_discrepancy(0, np.array([-1], dtype=np.int64), logits, logits, 0.5)
    with pytest.raises(ValueError):
        sequence_discrepancy(0, np.array([vocab], dtype=np.int64), logits, logits, 0.5)
    with pytest.raises(ValueError):
        sequence_discrepancy(0, np.array([0], dtype=np.int64), logits, logits, 1.5)
    with pytest.raises(ValueError):
        sequence_discrepancy(0, np.array([0], dtype=np.int64), logits, logits, 0.5, teacher_temperature=0.0)
    with pytest.raises(ValueError):
        sequence_discrepancy(0, np.array([0], dtype=np.int64), logits, np.zeros((2, 3, 3)), 0.5)


def test_sequence_discrepancy_mean_over_positions():
    from method import sequence_discrepancy
    vocab = 2
    # Position 0 uses previous=vocab_size (index 2); position 1 uses previous=tokens[0].
    t_logits = np.zeros((1, vocab + 1, vocab))
    s_logits = np.zeros((1, vocab + 1, vocab))
    t_logits[0, 2, :] = [10.0, -10.0]  # at pos0, teacher ~ token0
    t_logits[0, 0, :] = [-10.0, 10.0]  # at pos1 (prev=tokens[0]), teacher ~ token1
    # student uniform at both visited slices
    tokens = np.array([0], dtype=np.int64)  # L=1 -> only pos0 uses previous=vocab_size
    val = sequence_discrepancy(0, tokens, t_logits, s_logits, 0.5)
    # hand: teacher_probs=[1,0], student_probs=[0.5,0.5] -> JSD 0.5
    assert val == pytest.approx(0.21576155, abs=1e-5)
    assert val == pytest.approx(0.21576155, abs=1e-6)


def test_sgd_update_zero_gradient_when_logits_equal_and_shape_cases():
    from method import sgd_update
    vocab = 2
    logits = np.array([[[0.3, -0.2], [1.0, 0.0], [0.0, 1.0]],
                       [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]])
    contexts = np.array([0, 1], dtype=np.int64)
    tokens = np.array([[0, 1], [1, 0]], dtype=np.int64)
    out = sgd_update(logits, contexts, tokens, logits.copy(), 0.5, 0.1)
    assert isinstance(out, np.ndarray)
    assert out.shape == logits.shape
    assert np.allclose(out, logits, atol=1e-9)
    out[0, 0, 0] += 5.0
    assert not np.allclose(out, logits, atol=1e-9)  # it is a copy

    # empty batch / empty sequence -> unchanged copy after validation
    empty_ctx = np.empty(0, dtype=np.int64)
    empty_tok = np.empty((0, 2), dtype=np.int64)
    out_empty = sgd_update(logits, empty_ctx, empty_tok, logits.copy(), 0.5, 0.1)
    assert np.allclose(out_empty, logits, atol=1e-12)
    ctx = np.array([0], dtype=np.int64)
    tok_empty = np.empty((1, 0), dtype=np.int64)
    out_l0 = sgd_update(logits, ctx, tok_empty, logits.copy(), 0.5, 0.1)
    assert np.allclose(out_l0, logits, atol=1e-12)
