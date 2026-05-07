from pydantic import BaseModel, Field, validator
from typing import Optional
import logging

logger = logging.getLogger("Sevenwings_Production")

class ChemicalSensorData(BaseModel):
    # Field is now named 'ph' to match the ML model
    ph: float = Field(..., ge=0, le=14, description="Acidity/Alkalinity")
    Hardness: float = Field(..., gt=0)
    Solids: float = Field(..., gt=0)
    Chloramines: float = Field(..., ge=0)
    Sulfate: Optional[float] = Field(None, ge=0) # Note: Changed to Optional with default None
    Conductivity: float = Field(..., gt=0)
    Organic_carbon: float = Field(..., ge=0)
    Trihalomethanes: float = Field(..., ge=0)
    Turbidity: float = Field(..., ge=0)
    
    # FIX: Change 'ph_level' to 'ph' here
    @validator('ph')
    def check_industrial_safety_range(cls, v):
        if v is not None and not (6.5 <= v <= 8.5):
        # Most "Safe" effluent falls within 6.5 to 8.5[cite: 202, 240].
            logger.warning(f"Chemical Variance Detected: ph {v} is outside typical safe limits.")
        return v

        