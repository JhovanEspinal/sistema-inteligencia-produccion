from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from app.domain.analytics import rating_statistics, review_sentiment
from app.graph.state import RatingStats, ResearchReport, SentimentSummary


class ProductoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    producto_id: int = Field(gt=0, description="ID de un producto de la lista investigada.")


class StatsResult(BaseModel):
    estado: Literal["encontrado", "sin_resultados"] = Field(description="Si el producto está en la investigación.")
    producto_id: int = Field(description="ID consultado.")
    estadisticas: RatingStats | None = Field(default=None, description="Estadísticas calculadas.")
    productos_disponibles: list[int] = Field(default_factory=list, description="IDs válidos si no se encontró.")


class SentimentResult(BaseModel):
    estado: Literal["encontrado", "sin_resultados"] = Field(description="Si el producto está en la investigación.")
    producto_id: int = Field(description="ID consultado.")
    sentimiento: SentimentSummary | None = Field(default=None, description="Sentimiento calculado.")
    productos_disponibles: list[int] = Field(default_factory=list, description="IDs válidos si no se encontró.")


def build_analyst_tools(research: ResearchReport) -> list[BaseTool]:
    products = {product.producto_id: product for product in research.productos}
    available = sorted(products)

    @tool(args_schema=ProductoInput)
    async def estadisticas_calificaciones(producto_id: int) -> dict[str, Any]:
        """Calcula las estadísticas de las calificaciones de un producto investigado: cantidad,
        promedio, mediana, desviación estándar, porcentaje de reseñas con 4 o 5 estrellas y
        distribución por estrellas.

        Úsala una vez por cada producto de la lista. Los datos salen de la investigación vigente,
        así que solo necesitas el producto_id.
        """
        product = products.get(producto_id)
        if product is None:
            return StatsResult(estado="sin_resultados", producto_id=producto_id, productos_disponibles=available).model_dump()
        stats = rating_statistics([review.calificacion for review in product.resenas])
        return StatsResult(estado="encontrado", producto_id=producto_id, estadisticas=stats).model_dump()

    @tool(args_schema=ProductoInput)
    async def sentimiento_resenas(producto_id: int) -> dict[str, Any]:
        """Clasifica el sentimiento de las reseñas de un producto investigado como positivas,
        neutras o negativas, y devuelve el puntaje medio de polaridad entre -1 y 1.

        Usa un léxico de palabras positivas y negativas, no un modelo de lenguaje. Úsala una vez
        por cada producto de la lista; solo necesitas el producto_id.
        """
        product = products.get(producto_id)
        if product is None:
            return SentimentResult(estado="sin_resultados", producto_id=producto_id, productos_disponibles=available).model_dump()
        sentiment = review_sentiment([review.texto for review in product.resenas])
        return SentimentResult(estado="encontrado", producto_id=producto_id, sentimiento=sentiment).model_dump()

    return [estadisticas_calificaciones, sentimiento_resenas]
