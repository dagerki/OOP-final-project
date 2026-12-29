import numpy as np

from mini_ml.models.linear_regression import LinearRegression

def test_predict_linear_regression() -> None:
    X_train = np.array([[1.0], [2.0], [3.0]])
    y_train = np.array([3.0, 5.0, 7.0])
    model = LinearRegression()

    model.fit(X_train, y_train)
    prediction = model.predict(np.array([[4.0]]))

    np.testing.assert_allclose(prediction, np.array([9.0]))
