import numpy as np

from app.mmr import mmr_select


def test_first_pick_is_most_relevant():
    query = np.array([1.0, 0.5])
    candidates = np.array([[0.2, 1.0], [1.0, 0.5], [0.0, 1.0]])
    assert mmr_select(query, candidates, k=1)[0] == 1


def test_mmr_skips_near_duplicate_when_diversity_matters():
    query = np.array([1.0, 0.5])
    candidates = np.array([[1.0, 0.5], [1.0, 0.45], [0.0, 1.0]])
    picked = mmr_select(query, candidates, k=2, lambda_mult=0.3)
    assert picked[0] == 0
    assert picked[1] == 2
