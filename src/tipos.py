"""Tipos que comparten los scripts de la fase 2: matrices de NumPy y clasificadores de scikit-learn.

scikit-learn no publica anotaciones; :class:`Clasificador` describe lo que estos scripts usan de
sus modelos, de modo que ``ty`` comprueba las llamadas a ``fit``, ``predict`` y ``predict_proba``.
"""

from typing import Any, Protocol, Self

from numpy.typing import NDArray

#: Matriz n x p (moléculas x variables): bits 0/1 del fingerprint, cuentas o descriptores.
type Matriz = NDArray[Any]
#: Vector de n valores: clases 0/1, puntuaciones, máscaras booleanas o índices.
type Vector = NDArray[Any]
#: Las particiones de una validación cruzada: (índices de entrenamiento, índices de validación).
type Folds = list[tuple[Vector, Vector]]


class Clasificador(Protocol):
    """Un clasificador de scikit-learn tal como lo usan los scripts.

    ``predict_proba`` falta en los modelos que no estiman probabilidades (SVC sin
    ``probability=True``): :func:`fase2_clasificacion.puntuacion` lo comprueba antes de usarlo.
    """

    def fit(self, X: Matriz, y: Vector) -> Self: ...

    def predict(self, X: Matriz) -> Vector: ...

    def predict_proba(self, X: Matriz) -> Matriz: ...

    def get_params(self, deep: bool = True) -> dict[str, Any]: ...
