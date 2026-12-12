import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

from app.agents.react import (
    SPECIALIST_FAILURES,
    build_react_agent,
    failed_run,
    final_text,
    run_react_agent,
    successful_tool_results,
)
from app.graph.state import (
    AnalysisReport,
    OrchestratorState,
    ProductAnalysis,
    RatingStats,
    ResearchReport,
    SentimentSummary,
    contribution,
    run_key,
)
from app.tools.analysis import build_analyst_tools

log = logging.getLogger("sistema")

ANALYST_PROMPT = (
    "Eres el agente de análisis. Procesas los datos que ya reunió el investigador: para cada "
    "producto de la lista llama a estadisticas_calificaciones y a sentimiento_resenas. No "
    "busques productos nuevos ni inventes números: usa solo lo que devuelven tus herramientas. "
    "Termina con un resumen breve que compare los productos con esos números."
)


def analyst_task(instruction: str, research: ResearchReport) -> str:
    products = "\n".join(
        f"- producto_id {product.producto_id}: {product.nombre} ({len(product.resenas)} reseñas)"
        for product in research.productos
    )
    return (
        f"Instrucción del supervisor: {instruction}\n\n"
        f"Productos investigados (investigación v{research.version}):\n{products}"
    )


def make_analyst_node(model: BaseChatModel) -> Callable[[OrchestratorState], Awaitable[dict[str, Any]]]:
    async def analyze(state: OrchestratorState) -> dict[str, Any]:
        research = state.get("research")
        if research is None or not research.productos:
            return {
                "specialist_runs": {run_key(state, "analyst"): 1},
                "contributions": [contribution(state, "analyst", "Sin productos que analizar")],
            }
        agent = build_react_agent(model, build_analyst_tools(research), ANALYST_PROMPT)
        task = analyst_task(state.get("instruction") or "Analiza todos los productos.", research)
        try:
            messages = await run_react_agent(agent, task)
        except SPECIALIST_FAILURES as error:
            log.warning("El analista falló: %s", type(error).__name__)
            return failed_run(state, "analyst", error)

        stats = {
            result["producto_id"]: RatingStats.model_validate(result["estadisticas"])
            for result in successful_tool_results(messages, "estadisticas_calificaciones")
        }
        sentiment = {
            result["producto_id"]: SentimentSummary.model_validate(result["sentimiento"])
            for result in successful_tool_results(messages, "sentimiento_resenas")
        }
        previous = state.get("analysis")
        report = AnalysisReport(
            version=(previous.version if previous else 0) + 1,
            version_investigacion=research.version,
            productos=[
                ProductAnalysis(
                    producto_id=product.producto_id,
                    nombre=product.nombre,
                    estadisticas=stats.get(product.producto_id),
                    sentimiento=sentiment.get(product.producto_id),
                )
                for product in research.productos
            ],
            resumen=final_text(messages),
        )
        covered = ", ".join(
            f"{item.nombre} (promedio {item.estadisticas.promedio})"
            for item in report.productos
            if item.estadisticas is not None
        )
        detail = f"Análisis v{report.version} sobre investigación v{research.version}: {covered or 'sin estadísticas'}"
        return {
            "analysis": report,
            "specialist_runs": {run_key(state, "analyst"): 1},
            "contributions": [contribution(state, "analyst", detail)],
            "messages": [AIMessage(content=report.resumen, name="analyst")],
        }

    return analyze
