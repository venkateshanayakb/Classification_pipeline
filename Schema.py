# schemas.py (classification version)

from typing import Literal, Dict
from pydantic import BaseModel, Field, ConfigDict


# Input schema
class PatientFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")  # reject extra fields

    age: int = Field(..., ge=0, le=120, description="Age in years")
    bmi: float = Field(..., ge=10, le=60, description="Body Mass Index")
    bp: int = Field(..., ge=70, le=220, description="Blood Pressure (systolic)")

    smoker: Literal["yes", "no"] = Field(..., description="Whether the person smokes")
    activity: Literal["low", "medium", "high"] = Field(
        ..., description="Daily activity level"
    )


# -----------------------------
# Output schema
# -----------------------------
class PredictionResponse(BaseModel):
    predicted_class: str = Field(..., description="Predicted category label")
    probabilities: Dict[str, float] = Field(
        ..., description="Probability for each class"
    )
