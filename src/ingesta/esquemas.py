"""Contrato del registro óptico de UCI."""
from pydantic import BaseModel, Field, field_validator

class Muestra(BaseModel):
    """Etiqueta y 64 densidades de tinta en orden de lectura."""
    etiqueta: int = Field(ge=0, le=9, strict=True)
    pixeles: list[int] = Field(min_length=64, max_length=64)

    @field_validator("pixeles")
    @classmethod
    def rango(cls, valores: list[int]) -> list[int]:
        """Rechaza densidades fuera de la escala original de 0 a 16."""
        if any(not 0 <= v <= 16 for v in valores):
            raise ValueError("Densidad fuera de rango")
        return valores
