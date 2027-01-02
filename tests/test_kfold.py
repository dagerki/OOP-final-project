from inspect import isgenerator

import numpy as np
import pytest

from mini_ml.model_selection.kfold import KFold


def test_split_returns_generator() -> None:
    folds = KFold(2).split([1, 2, 3, 4])
    assert isgenerator(folds)
    _, first_val = next(folds)
    _, second_val = next(folds)
    np.testing.assert_array_equal(first_val, [0, 1])
    np.testing.assert_array_equal(second_val, [2, 3])
    with pytest.raises(StopIteration):
        next(folds)


def test_changing_one_fold_does_not_affect_the_next() -> None:
    folds = KFold(2).split([1, 2, 3, 4])
    _, first_val = next(folds)
    first_val[0] = 99
    second_train, _ = next(folds)
    np.testing.assert_array_equal(second_train, [0, 1])


def test_split_remainder() -> None:
    kfold = KFold(n_splits=3)
    splits = kfold.split(np.arange(11))
    assert iter(splits) is splits
    folds = list(splits)
    assert len(folds) == kfold.get_n_splits() == 3
    np.testing.assert_array_equal(folds[0][1], [0, 1, 2, 3])
    np.testing.assert_array_equal(folds[1][1], [4, 5, 6, 7])
    np.testing.assert_array_equal(folds[2][1], [8, 9, 10])
    np.testing.assert_array_equal(folds[1][0], [0, 1, 2, 3, 8, 9, 10])


@pytest.mark.parametrize("k", [2, 3, 12])
@pytest.mark.parametrize("shuffle", [False, True])
def test_split_indices(k: int, shuffle: bool) -> None:
    X = np.arange(24).reshape(12, 2)
    y = np.arange(12)
    kfold = KFold(k, shuffle=shuffle, random_state=42)
    validation = []
    for train_idx, val_idx in kfold.split(X, y):
        assert len(val_idx) == 12 // k
        combined = np.concatenate((train_idx, val_idx))
        np.testing.assert_array_equal(np.sort(combined), np.arange(12))
        validation.append(val_idx)
    np.testing.assert_array_equal(
        np.sort(np.concatenate(validation)),
        np.arange(12)
    )


def test_shuffle_reproducible() -> None:
    X = np.arange(20).reshape(10, 2)
    original = X.copy()
    kfold = KFold(shuffle=True, random_state=42)
    first = np.concatenate([val for _, val in kfold.split(X)])
    second = np.concatenate([val for _, val in kfold.split(X)])
    assert kfold.get_n_splits() == 5
    assert not np.array_equal(first, np.arange(10))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(X, original)


@pytest.mark.parametrize("k", [-1, 0, 1, 2.5, True])
def test_invalid_n_splits(k: int) -> None:
    with pytest.raises(ValueError):
        KFold(k)


def test_invalid_shuffle() -> None:
    with pytest.raises(TypeError):
        KFold(shuffle=1)


def test_invalid_random_state() -> None:
    with pytest.raises(ValueError):
        KFold(shuffle=True, random_state=-1)


def test_too_many_folds() -> None:
    with pytest.raises(ValueError):
        KFold(4).split([1, 2, 3])


def test_inconsistent_samples() -> None:
    with pytest.raises(ValueError):
        KFold(2).split([[1], [2], [3]], [0, 1])
