import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from app.agents.react import MAX_MODEL_ATTEMPTS, TRANSIENT_MODEL_ERRORS
from app.graph.state import (
    OrchestratorState,
    SupervisorDecision,
    contribution,
    conversation_turns,
    request_text,
    runs_of,
    turn_contributions,
)

log = logging.getLogger("sistema")

MAX_SUPERVISOR_STEPS = 8
MAX_RUNS_PER_SPECIALIST = 3
PREVIOUS_TURNS_SHOWN = 3
PREVIOUS_ANSWER_CHARS = 300
BACKOFF_PARAMS = {"initial": 1.0, "max": 10.0, "jitter": 1.0}
SUPERVISOR_FAILURES = (OutputParserException, ValidationError, *TRANSIENT_MODEL_ERRORS)

SUPERVISOR_PROMPT = (
    "Eres el supervisor de un equipo que atiende consultas sobre productos. No buscas datos ni "
    "calculas: decides quién actúa ahora.\n"
    "- researcher: consulta el catálogo (productos y reseñas de clientes) y la base documental "
    "(manuales, garantía, devoluciones y soporte).\n"
    "- analyst: calcula estadísticas y sentimiento de las reseñas que ya reunió el researcher.\n"
    "- finish: pasa los resultados a validación y redacción final.\n\n"
    "Rúbrica para elegir finish (deben cumplirse todas):\n"
    "1. La investigación cubre lo que pide la solicitud actual: los productos mencionados y, si "
    "pregunta por garantía, devoluciones, uso o fallas, fragmentos de documentación sobre eso.\n"
    "2. Si la solicitud pide opiniones o comparaciones de clientes, hay un análisis hecho sobre la "
    "versión vigente de la investigación.\n"
    "3. No quedan problemas de validación sin resolver.\n"
    "Si algo falta, delega con una instrucción concreta y breve. Aprovecha lo que ya se investigó "
    "en turnos anteriores de la conversación. El analista no puede trabajar sin productos "
    "investigados. No repitas una tarea que ya está bien hecha."
)


def describe_research(state: OrchestratorState) -> str:
    research = state.get("research")
    if research is None:
        return "Investigación: todavía no hay."
    products = "; ".join(
        f"{product.nombre} (id {product.producto_id}, {len(product.resenas)} reseñas)"
        for product in research.productos
    )
    documents = "; ".join(
        sorted({f"{fragment.fuente} › {fragment.seccion}" for fragment in research.documentos})
    )
    return (
        f"Investigación v{research.version}. Productos: {products or 'ninguno'}. "
        f"Documentación: {documents or 'ninguna'}."
    )


def describe_analysis(state: OrchestratorState) -> str:
    analysis = state.get("analysis")
    if analysis is None:
        return "Análisis: todavía no hay."
    complete = [item.nombre for item in analysis.productos if item.estadisticas and item.sentimiento]
    return (
        f"Análisis v{analysis.version}, hecho sobre la investigación v{analysis.version_investigacion}; "
        f"productos con estadísticas y sentimiento: {', '.join(complete) or 'ninguno'}."
    )


def describe_validation(state: OrchestratorState) -> str:
    validation = state.get("validation")
    if validation is None or validation.aprobado:
        return "Validación: sin problemas pendientes."
    return "Validación anterior con problemas: " + " ".join(validation.problemas)


def describe_previous_turns(state: OrchestratorState) -> str:
    previous = conversation_turns(state["messages"])[-PREVIOUS_TURNS_SHOWN:]
    return "\n".join(
        f"- Usuario: {question}\n  Respuesta: {answer[:PREVIOUS_ANSWER_CHARS]}" for question, answer in previous
    )


def describe_state(state: OrchestratorState) -> str:
    history = "\n".join(f"- {item.agente}: {item.detalle}" for item in turn_contributions(state))
    return "\n".join(
        [
            f"Solicitud actual del usuario: {request_text(state)}",
            f"Turnos anteriores de la conversación:\n{describe_previous_turns(state) or '- ninguno'}",
            f"Paso del supervisor: {state.get('supervisor_steps', 0) + 1} de {MAX_SUPERVISOR_STEPS}",
            describe_research(state),
            describe_analysis(state),
            describe_validation(state),
            f"Aportes de este turno:\n{history or '- ninguno'}",
        ]
    )


def default_decision(state: OrchestratorState) -> SupervisorDecision:
    research = state.get("research")
    analysis = state.get("analysis")
    if runs_of(state, "researcher") == 0:
        return SupervisorDecision(
            siguiente="researcher",
            instruccion=request_text(state),
            motivo="Decisión por defecto: falta investigar la solicitud actual.",
        )
    if research is not None and research.productos and (
        analysis is None or analysis.version_investigacion != research.version
    ):
        return SupervisorDecision(
            siguiente="analyst",
            instruccion="Analiza todos los productos investigados.",
            motivo="Decisión por defecto: falta un análisis vigente.",
        )
    return SupervisorDecision(siguiente="finish", instruccion="", motivo="Decisión por defecto: hay datos suficientes.")


def enforce_contracts(
    decision: SupervisorDecision, state: OrchestratorState
) -> tuple[SupervisorDecision, str | None]:
    research = state.get("research")
    if decision.siguiente == "analyst" and (research is None or not research.productos):
        note = "el análisis necesita productos investigados: se envía al researcher"
        return SupervisorDecision(siguiente="researcher", instruccion=request_text(state), motivo=decision.motivo), note
    if decision.siguiente != "finish" and runs_of(state, decision.siguiente) >= MAX_RUNS_PER_SPECIALIST:
        note = f"{decision.siguiente} ya trabajó {MAX_RUNS_PER_SPECIALIST} veces en este turno: se finaliza"
        return SupervisorDecision(siguiente="finish", instruccion="", motivo=decision.motivo), note
    return decision, None


def make_supervisor_node(model: BaseChatModel) -> Callable[[OrchestratorState], Awaitable[dict[str, Any]]]:
    decide = model.with_structured_output(SupervisorDecision, method="json_schema").with_retry(
        retry_if_exception_type=SUPERVISOR_FAILURES,
        wait_exponential_jitter=True,
        exponential_jitter_params=BACKOFF_PARAMS,
        stop_after_attempt=MAX_MODEL_ATTEMPTS,
    )

    async def supervise(state: OrchestratorState) -> dict[str, Any]:
        step = state.get("supervisor_steps", 0) + 1
        note: str | None = None
        if step > MAX_SUPERVISOR_STEPS:
            decision = SupervisorDecision(siguiente="finish", instruccion="", motivo="Se alcanzó el límite de pasos.")
        else:
            try:
                decision = await decide.ainvoke(
                    [SystemMessage(SUPERVISOR_PROMPT), HumanMessage(describe_state(state))]
                )
                if not isinstance(decision, SupervisorDecision):
                    raise OutputParserException("El supervisor respondió sin una decisión estructurada")
            except SUPERVISOR_FAILURES as error:
                log.warning("Decisión del supervisor inválida (%s): se usa la regla por defecto", type(error).__name__)
                decision = default_decision(state)
            decision, note = enforce_contracts(decision, state)

        detail = f"-> {decision.siguiente}: {decision.motivo}" + (f" (ajuste: {note})" if note else "")
        return {
            "next_agent": decision.siguiente,
            "instruction": decision.instruccion,
            "supervisor_steps": step,
            "contributions": [contribution(state, "supervisor", detail)],
            "messages": [AIMessage(content=detail, name="supervisor")],
        }

    return supervise


def route_after_supervisor(state: OrchestratorState) -> Literal["researcher", "analyst", "validator"]:
    next_agent = state["next_agent"]
    if next_agent == "finish":
        return "validator"
    return next_agent
