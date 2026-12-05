import numpy as np

from embedding_service.parity import cosine_per_row, has_parity


def test_identical_vectors_have_cosine_one():
    vectors = np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    assert np.allclose(cosine_per_row(vectors, vectors), [1.0, 1.0])


def test_cosine_ignores_vector_length():
    left = np.array([[1.0, 0.0]], dtype=np.float32)
    right = np.array([[5.0, 0.0]], dtype=np.float32)
    assert np.allclose(cosine_per_row(left, right), [1.0])


def test_float_noise_still_counts_as_parity():
    assert has_parity(np.array([1.0, 0.9999999, 1.0000001]))


def test_one_different_product_breaks_parity():
    # 0.98 is what a changed separator in the text template gave on average.
    assert not has_parity(np.array([1.0, 1.0, 0.98]))
