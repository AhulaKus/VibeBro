from typing import Literal, Optional, List
from pydantic import BaseModel, Field, ConfigDict


class Point(BaseModel):
    # U = x, I = y
    x: float = Field(..., description="Voltage U")
    y: float = Field(..., description="Current I")
    dx: Optional[float] = Field(None, description="Uncertainty in U")
    dy: Optional[float] = Field(None, description="Uncertainty in I")


InterpMethod = Literal["linear", "pchip", "cubic"]


class CurveComputeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    points: List[Point]
    method: InterpMethod = "pchip"

    # сетка по U
    x_min: Optional[float] = None
    x_max: Optional[float] = None
    n: int = Field(400, ge=50, le=5000, description="Number of samples on the curve")


class CurveComputeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x_grid: List[float]
    y_curve: List[float]
    warnings: List[str] = []
