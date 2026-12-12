from conftest import drain, submit
from demo_scripts import damaged_delivery, follow_up_turn, headphones_comparison

from app.jobs import QUEUE_KEY
from app.schemas import JobStatus

COMPARISON = "Compara los audífonos AuraSound X2 y Nimbus Pro."
APPROVAL = {"aprobado": True, "revisor": "jhovan", "comentario": "Revisado."}


async def test_post_persists_the_job_before_queueing(client, jobs, redis):
    accepted = await submit(client, COMPARISON)
    assert (await jobs.get(accepted["job_id"])).estado == JobStatus.PENDING
    assert await redis.llen(QUEUE_KEY) == 1
    assert len(accepted["conversacion_id"]) == 32


async def test_invalid_requests_are_rejected_by_pydantic(client):
    assert (await client.post("/tasks", json={"solicitud": "  "})).status_code == 422
    assert (await client.post("/tasks", json={"solicitud": "hola", "conversacion_id": "x"})).status_code == 422
    assert (await client.post("/tasks", json={"solicitud": "hola", "extra": 1})).status_code == 422


async def test_supervisor_delegates_to_researcher_and_analyst(client, jobs, make_worker):
    accepted = await submit(client, COMPARISON)
    await drain(make_worker(headphones_comparison()), jobs)
    body = (await client.get(f"/tasks/{accepted['job_id']}")).json()
    assert body["estado"] == "DONE"
    agents = [step.split("]")[0].strip("[") for step in body["delegacion"]]
    assert agents == ["supervisor", "researcher", "supervisor", "analyst", "supervisor", "validator", "synthesizer"]


async def test_rag_answer_keeps_only_valid_citations_from_metadata(client, jobs, make_worker):
    accepted = await submit(client, "Me llegó un producto roto, ¿qué hago?")
    await drain(make_worker(damaged_delivery()), jobs)
    body = (await client.get(f"/tasks/{accepted['job_id']}")).json()
    assert body["estado"] == "DONE"
    assert [source["numero"] for source in body["fuentes"]] == [1]
    assert body["fuentes"][0]["fuente"] in {"devoluciones.md", "garantia.md"}


async def test_follow_up_turn_reuses_the_conversation_memory(client, jobs, make_worker):
    first = await submit(client, COMPARISON)
    await drain(make_worker(headphones_comparison()), jobs)
    second = await submit(client, "¿Y cuál me recomiendas?", conversacion_id=first["conversacion_id"])
    await drain(make_worker(follow_up_turn()), jobs)

    body = (await client.get(f"/tasks/{second['job_id']}")).json()
    assert body["estado"] == "DONE"
    assert body["delegacion"][0].startswith("[supervisor] -> finish")
    conversation = (await client.get(f"/conversations/{first['conversacion_id']}")).json()
    assert [turn["pregunta"] for turn in conversation["turnos"]] == [COMPARISON, "¿Y cuál me recomiendas?"]


async def test_a_conversation_accepts_one_active_job_at_a_time(client):
    first = await submit(client, COMPARISON)
    busy = await client.post("/tasks", json={"solicitud": "Otra", "conversacion_id": first["conversacion_id"]})
    assert busy.status_code == 409


async def test_an_exception_in_the_background_marks_the_job_failed(client, jobs, make_worker):
    models = headphones_comparison()
    models.supervisor.script[:] = [RuntimeError("fallo inesperado")]
    accepted = await submit(client, COMPARISON)
    await drain(make_worker(models), jobs)
    body = (await client.get(f"/tasks/{accepted['job_id']}")).json()
    assert body["estado"] == "FAILED" and body["error"] == "RuntimeError: fallo inesperado"
    assert (await client.post("/tasks", json={"solicitud": "Otra", "conversacion_id": accepted["conversacion_id"]})).status_code == 202


async def test_publishing_pauses_for_human_approval(client, jobs, make_worker):
    worker = make_worker(damaged_delivery())
    accepted = await submit(client, "Informe sobre productos dañados.", publicar=True)
    await drain(worker, jobs)
    waiting = (await client.get(f"/tasks/{accepted['job_id']}")).json()
    assert waiting["estado"] == "WAITING_APPROVAL"
    assert waiting["aprobacion_pendiente"]["accion"] == "publicar_informe"

    assert (await client.post(f"/tasks/{accepted['job_id']}/approve", json=APPROVAL)).status_code == 202
    assert (await client.post(f"/tasks/{accepted['job_id']}/approve", json=APPROVAL)).status_code == 409
    await drain(worker, jobs)

    done = (await client.get(f"/tasks/{accepted['job_id']}")).json()
    assert done["estado"] == "DONE" and done["publicado"] is True
    report = (await client.get(f"/reports/{accepted['job_id']}")).json()
    assert report["aprobado_por"] == "jhovan" and report["fuentes"]


async def test_unknown_resources_return_404(client):
    assert (await client.get("/tasks/no-existe")).status_code == 404
    assert (await client.get("/reports/no-existe")).status_code == 404
