# backend/interp.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Literal, Optional
import numpy as np

from scipy.interpolate import PchipInterpolator, CubicSpline, interp1d

InterpMethod = Literal["linear", "pchip", "cubic"]
XTransform = Literal["none", "log10"]


@dataclass
class PreparedPoints:
    x: np.ndarray
    y: np.ndarray
    warnings: List[str]


def prepare_points(xs: List[float], ys: List[float]) -> PreparedPoints:
    warnings: List[str] = []

    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)

    if x.size < 2:
        raise ValueError("Нужно минимум 2 точки.")

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    if np.any(np.diff(x) == 0):
        raise ValueError("Найдены одинаковые значения X. X должны быть уникальны.")

    if x.size == 2:
        warnings.append("Всего 2 точки: кривая будет прямой (независимо от метода).")

    return PreparedPoints(x=x, y=y, warnings=warnings)


def build_interpolator(x: np.ndarray, y: np.ndarray, method: InterpMethod):
    if method == "linear":
        return interp1d(x, y, kind="linear", fill_value="extrapolate", assume_sorted=True)
    if method == "pchip":
        return PchipInterpolator(x, y, extrapolate=True)
    if method == "cubic":
        return CubicSpline(x, y, extrapolate=True)
    raise ValueError(f"Неизвестный метод интерполяции: {method}")


def compute_curve(
    xs: List[float],
    ys: List[float],
    method: InterpMethod = "pchip",
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    n: int = 400,
    x_transform: XTransform = "none",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    prepared = prepare_points(xs, ys)
    x = prepared.x
    y = prepared.y

    x0 = float(x.min()) if x_min is None else float(x_min)
    x1 = float(x.max()) if x_max is None else float(x_max)
    if x1 <= x0:
        raise ValueError("x_max должен быть больше x_min.")

    n = int(n)
    if n < 50:
        raise ValueError("n слишком маленькое (минимум 50).")

    # Правильная сетка X для log10: равномерно в log-пространстве
    if x_transform == "log10":
        if x0 <= 0 or x1 <= 0 or np.any(x <= 0):
            raise ValueError("Для логарифмической оси X все значения должны быть > 0.")
        x_t = np.log10(x)
        x_grid_t = np.linspace(np.log10(x0), np.log10(x1), n, dtype=float)
        x_grid = np.power(10.0, x_grid_t)
    else:
        x_t = x
        x_grid = np.linspace(x0, x1, n, dtype=float)
        x_grid_t = x_grid

    f = build_interpolator(x_t, y, method)
    y_curve = np.asarray(f(x_grid_t), dtype=float)

    return x_grid, y_curve, prepared.warnings