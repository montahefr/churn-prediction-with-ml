from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

import joblib
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a customer will churn",
    version="1.0"
)


# =========================================================
# TEMPLATES
# =========================================================

templates = Jinja2Templates(directory=BASE_DIR / "templates")


# =========================================================
# STATIC FILES
# =========================================================

app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)

# =========================================================
# LOAD MODEL AND SCALER
# =========================================================
scaler = joblib.load(BASE_DIR / "scaler.pkl")
model = joblib.load(BASE_DIR / "model.pkl")

# =========================================================
# HOME PAGE
# =========================================================

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": None,
            "prediction_class": None
        }
    )


# =========================================================
# PREDICTION
# =========================================================

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    age: float = Form(...),
    tenure: float = Form(...),
    monthlycharge: float = Form(...),
    gender: str = Form(...)
):

    # -----------------------------------------------------
    # Convert gender to numerical value
    # -----------------------------------------------------

    gender_selected = 1 if gender == "Female" else 0


    # -----------------------------------------------------
    # Feature order
    # -----------------------------------------------------

    X = [
        age,
        gender_selected,
        tenure,
        monthlycharge
    ]


    # -----------------------------------------------------
    # Convert to NumPy array
    # -----------------------------------------------------

    X_array = np.array(X).reshape(1, -1)


    # -----------------------------------------------------
    # Scale input
    # -----------------------------------------------------

    X_scaled = scaler.transform(X_array)


    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------

    result = model.predict(X_scaled)[0]


    # -----------------------------------------------------
    # Interpret result
    # -----------------------------------------------------

    if result == 1:

        prediction = "Churn"
        prediction_class = "churn-yes"

    else:

        prediction = "Not Churn"
        prediction_class = "churn-no"


    # -----------------------------------------------------
    # Return HTML
    # -----------------------------------------------------

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": prediction,
            "prediction_class": prediction_class
        }
    )


# =========================================================
# RUN SERVER
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )