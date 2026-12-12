import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

POLL_INTERVAL_S = 3.0
TIMEOUT_S = 600
WAITING_APPROVAL = "WAITING_APPROVAL"
TERMINAL_STATES = {"DONE", "FAILED", WAITING_APPROVAL}
REVIEWER = {"aprobado": True, "revisor": "pruebas-del-sistema", "comentario": "Aprobado por el script de pruebas."}
RESULTS_PATH = Path(__file__).resolve().parents[1] / "docs" / "evidencia" / "resultados_pruebas.json"


@dataclass
class Scenario:
    nombre: str
    objetivo: str
    turnos: list[str]
    publicar: bool = False


@dataclass
class TurnResult:
    solicitud: str
    job_id: str
    estado: str
    segundos: float
    respuesta: str | None
    fuentes: list[dict[str, Any]]
    delegacion: list[str]


@dataclass
class ScenarioResult:
    nombre: str
    objetivo: str
    conversacion_id: str | None = None
    turnos: list[TurnResult] = field(default_factory=list)


SCENARIOS = [
    Scenario(
        "1. Opiniones con análisis",
        "Delegación supervisor → investigador (catálogo) → analista → validador → redactor",
        ["Compara lo que opinan los clientes de los audífonos AuraSound X2 y Nimbus Pro, y dime cuál recomiendas."],
    ),
    Scenario(
        "2. Conocimiento vía RAG",
        "Búsqueda híbrida en la base documental y respuesta con fuentes citadas",
        ["Me llegó un producto roto. ¿Qué plazo tengo para reportarlo y qué opciones me dan?"],
    ),
    Scenario(
        "3. RAG más reseñas",
        "El investigador combina catálogo y documentación en una misma tarea",
        ["Varios clientes dicen que los Nimbus Pro dejaron de funcionar al mes. ¿Qué dicen las reseñas y qué cubre la garantía?"],
    ),
    Scenario(
        "4. Conversación de dos turnos",
        "Memoria del checkpointer: el segundo turno usa el contexto del primero",
        ["¿Qué opinan los clientes del parlante AuraSound Mini?", "¿Y qué dice su manual sobre usarlo en la playa?"],
    ),
    Scenario(
        "5. Aprobación humana",
        "Pausa en human_approval, aprobación por API y publicación del informe",
        ["Prepara un informe sobre la cafetera Brava 300: reseñas y qué significa el código E-17."],
        publicar=True,
    ),
]


async def wait_for(client: httpx.AsyncClient, job_id: str, started: float) -> dict[str, Any]:
    while time.perf_counter() - started < TIMEOUT_S:
        await asyncio.sleep(POLL_INTERVAL_S)
        body = (await client.get(f"/tasks/{job_id}")).json()
        if body["estado"] in TERMINAL_STATES:
            return body
    return {"estado": "TIMEOUT", "job_id": job_id}


async def run_turn(client: httpx.AsyncClient, request: str, publish: bool, conversation_id: str | None) -> dict[str, Any]:
    started = time.perf_counter()
    payload = {"solicitud": request, "publicar": publish, "conversacion_id": conversation_id}
    accepted = await client.post("/tasks", json=payload)
    accepted.raise_for_status()
    job_id = accepted.json()["job_id"]
    body = await wait_for(client, job_id, started)
    if body["estado"] == WAITING_APPROVAL:
        print(f"   {job_id} espera aprobación: se aprueba desde el script")
        (await client.post(f"/tasks/{job_id}/approve", json=REVIEWER)).raise_for_status()
        body = await wait_for(client, job_id, started)
    body["segundos"] = time.perf_counter() - started
    body["conversacion_id"] = accepted.json()["conversacion_id"]
    return body


async def run_scenario(client: httpx.AsyncClient, scenario: Scenario) -> ScenarioResult:
    result = ScenarioResult(nombre=scenario.nombre, objetivo=scenario.objetivo)
    for request in scenario.turnos:
        body = await run_turn(client, request, scenario.publicar, result.conversacion_id)
        result.conversacion_id = body["conversacion_id"]
        result.turnos.append(
            TurnResult(
                solicitud=request,
                job_id=body.get("job_id", ""),
                estado=body["estado"],
                segundos=round(body["segundos"], 1),
                respuesta=body.get("respuesta"),
                fuentes=body.get("fuentes", []),
                delegacion=body.get("delegacion", []),
            )
        )
        print(f"   {body['estado']:<8} {body['segundos']:6.1f} s  {request[:70]}")
    return result


async def main(base_url: str) -> None:
    async with httpx.AsyncClient(base_url=base_url, timeout=30) as client:
        (await client.get("/health")).raise_for_status()
        results = []
        for scenario in SCENARIOS:
            print(f"\n{scenario.nombre}: {scenario.objetivo}")
            results.append(await run_scenario(client, scenario))
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "ejecutado": datetime.now(timezone.utc).isoformat(),
        "api": base_url,
        "escenarios": [asdict(result) for result in results],
    }
    RESULTS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nResultados guardados en {RESULTS_PATH}")
    print("Busca cada job_id en los metadatos de las trazas de Phoenix (http://localhost:6006).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ejecuta las 5 pruebas de punta a punta contra la API.")
    parser.add_argument("--url", default="http://localhost:8000", help="dirección base de la API")
    asyncio.run(main(parser.parse_args().url))
