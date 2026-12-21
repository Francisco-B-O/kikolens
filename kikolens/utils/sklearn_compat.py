"""Regresión logística con la misma intención en scikit-learn 1.4 y en 1.10, que quitó `penalty` y cambió `C` por `alpha`."""
import inspect

from sklearn.linear_model import LogisticRegression


def logistic_regression(penalty: str | None = "l2", C: float = 1.0, **kwargs) -> LogisticRegression:
    """`penalty` es "l1", "l2" o None (sin regularizar); `C` es la inversa de la fuerza, como en las versiones clásicas."""
    if penalty not in ("l1", "l2", None):
        raise ValueError("penalty must be 'l1', 'l2' or None.")
    if "penalty" in inspect.signature(LogisticRegression.__init__).parameters:
        return LogisticRegression(penalty=penalty, C=C, **kwargs)
    alpha = 0.0 if penalty is None else 1.0 / C
    return LogisticRegression(alpha=alpha, l1_ratio=1.0 if penalty == "l1" else 0.0, **kwargs)
