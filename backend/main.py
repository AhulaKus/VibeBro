from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from schemas import CurveComputeRequest, CurveComputeResponse
from interp import compute_curve


app = FastAPI(title="VAH Interpolator")

# фронтенд будет на другом порту, поэтому CORS разрешим
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/curve/compute", response_model=CurveComputeResponse)
def curve_compute(req: CurveComputeRequest):
    try:
        xs = [p.x for p in req.points]
        ys = [p.y for p in req.points]

        x_grid, y_curve, warnings = compute_curve(
            xs, ys,
            method=req.method,
            x_min=req.x_min,
            x_max=req.x_max,
            n=req.n
        )

        return CurveComputeResponse(
            x_grid=x_grid.tolist(),
            y_curve=y_curve.tolist(),
            warnings=warnings,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    