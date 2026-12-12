from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agents.analyst import make_analyst_node
from app.agents.researcher import make_research_node
from app.agents.supervisor import make_supervisor_node, route_after_supervisor
from app.agents.synthesizer import make_synthesizer_node
from app.agents.validator import route_after_validation, validate_results
from app.graph.hitl import human_approval, route_after_approval, route_after_synthesis
from app.graph.state import OrchestratorState, contribution
from app.jobs import ReportStore
from app.llm import RoleModels
from app.rag.retriever import RAGSystem
from app.tools.catalog import CATALOG_TOOLS
from app.tools.documentation import build_documentation_tool


async def start_turn(state: OrchestratorState) -> dict[str, Any]:
    return {
        "turn": state.get("turn", 0) + 1,
        "supervisor_steps": 0,
        "instruction": "",
        "validation": None,
        "final_answer": "",
        "sources": [],
        "approval": None,
        "published": False,
    }


def make_publisher_node(
    reports: ReportStore,
) -> Callable[[OrchestratorState, RunnableConfig], Awaitable[dict[str, Any]]]:
    async def publish(state: OrchestratorState, config: RunnableConfig) -> dict[str, Any]:
        job_id = config["configurable"]["job_id"]
        await reports.publish(job_id, state["final_answer"], state.get("sources", []), state["approval"].revisor)
        return {
            "published": True,
            "contributions": [contribution(state, "publisher", f"Informe publicado como report:{job_id}")],
        }

    return publish


def build_graph(
    models: RoleModels, rag: RAGSystem, checkpointer: BaseCheckpointSaver, reports: ReportStore
) -> CompiledStateGraph:
    research_tools = [*CATALOG_TOOLS, build_documentation_tool(rag)]

    workflow = StateGraph(OrchestratorState)
    workflow.add_node("start_turn", start_turn)
    workflow.add_node("supervisor", make_supervisor_node(models.supervisor))
    workflow.add_node("researcher", make_research_node(models.researcher, research_tools))
    workflow.add_node("analyst", make_analyst_node(models.analyst))
    workflow.add_node("validator", validate_results)
    workflow.add_node("synthesizer", make_synthesizer_node(models.synthesizer))
    workflow.add_node("human_approval", human_approval)
    workflow.add_node("publisher", make_publisher_node(reports))

    workflow.add_edge(START, "start_turn")
    workflow.add_edge("start_turn", "supervisor")
    workflow.add_conditional_edges("supervisor", route_after_supervisor)
    workflow.add_edge("researcher", "supervisor")
    workflow.add_edge("analyst", "supervisor")
    workflow.add_conditional_edges("validator", route_after_validation)
    workflow.add_conditional_edges("synthesizer", route_after_synthesis)
    workflow.add_conditional_edges("human_approval", route_after_approval)
    workflow.add_edge("publisher", END)
    return workflow.compile(checkpointer=checkpointer)
