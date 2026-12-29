"""Kiểm tra KMeans qua giao diện người dùng và Pipeline."""

import numpy as np
import pytest

from mini_ml.models.kmeans import KMeans, _init_centers, _run_once
from mini_ml.pipeline import Pipeline
from mini_ml.preprocessing.standard_scaler import StandardScaler


@pytest.fixture
def X():
    return np.array([[0.], [2.], [10.], [12.]])


def test_fit_predict_and_new_data(X):
    model = KMeans(2, random_state=42)
    labels = model.fit_predict(X)
    assert labels.dtype == np.intp
    np.testing.assert_array_equal(model.predict(X), labels)
    np.testing.assert_allclose(np.sort(model.cluster_centers_[:, 0]), [1., 11.])
    assert model.inertia_ == pytest.approx(4.)
    # Tên hai cụm có thể hoán đổi khi chọn tâm ban đầu.
    np.testing.assert_array_equal(model.predict([[1.], [11.]]), labels[[0, 2]])


def test_refit_same_seed_and_defensive_copies(X):
    model = KMeans(2, random_state=8, n_init=1)
    original = X.copy()
    assert model.fit(X) is model
    labels = model.labels_
    centers = model.cluster_centers_
    model.cluster_centers_[:] = -100
    model.labels_[:] = -1
    np.testing.assert_array_equal(model.cluster_centers_, centers)
    np.testing.assert_array_equal(model.labels_, labels)
    model.fit(X)
    np.testing.assert_array_equal(model.labels_, labels)
    np.testing.assert_array_equal(X, original)


def test_best_of_multiple_starts():
    data = np.array([[0.], [1.], [2.], [6.], [7.], [13.], [15.]])
    rng = np.random.default_rng(42)
    results = [
        _run_once(data, _init_centers(data, 2, rng), 1, 0.) for _ in range(12)
    ]
    best = min(results, key=lambda result: result[2])
    model = KMeans(2, max_iter=1, n_init=12, random_state=42, tol=0.).fit(data)
    np.testing.assert_allclose(model.cluster_centers_, best[0])
    np.testing.assert_array_equal(model.labels_, best[1])
    assert model.inertia_ == pytest.approx(best[2])


def test_parameters(X):
    model = KMeans(2, random_state=0)
    assert model.set_params(n_clusters=1) is model
    assert model.get_params()["n_clusters"] == 1
    np.testing.assert_array_equal(model.fit_predict(X), [0, 0, 0, 0])
    np.testing.assert_allclose(model.cluster_centers_, [[6.]])
    assert "n_clusters=1" in repr(model)


@pytest.mark.parametrize("name,value", [
    ("n_clusters", 0), ("n_clusters", 5), ("n_clusters", 1.5),
    ("max_iter", 0), ("n_init", 0), ("n_init", True),
    ("tol", -1.), ("tol", np.nan), ("tol", np.inf), ("random_state", -1),
])
def test_bad_parameters(X, name, value):
    model = KMeans(2)
    with pytest.raises(ValueError):
        model.set_params(**{name: value}).fit(X)


@pytest.mark.parametrize("attr", ["labels_", "cluster_centers_", "inertia_"])
def test_before_fit(attr):
    with pytest.raises(ValueError):
        getattr(KMeans(2), attr)


def test_predict_checks_and_failed_refit(X):
    model = KMeans(2, random_state=1)
    with pytest.raises(ValueError):
        model.predict(X)
    labels = model.fit_predict(X)
    with pytest.raises(ValueError):
        model.predict([[1., 2.]])
    with pytest.raises(ValueError):
        model.fit([[1.], [1.]])
    with pytest.raises(ValueError):
        model.fit([[np.nan], [2.]])
    np.testing.assert_array_equal(model.predict(X), labels)


def test_pipeline(X):
    pipeline = Pipeline([("scale", StandardScaler()), ("km", KMeans(2, random_state=7))])
    pipeline.fit(X)
    labels = pipeline.predict(X)
    assert labels[0] == labels[1] and labels[2] == labels[3]
    assert labels[0] != labels[2]
    assert pipeline.get_params()["km__n_clusters"] == 2
