from langchain_core.messages import AIMessage

from app.llm import RoleModels
from scripted_model import ScriptedChatModel, call, decision, tool_calls


def answer(text: str, cited: list[int] | None = None) -> AIMessage:
    return tool_calls(call("FinalAnswer", "final", respuesta=text, fuentes_citadas=cited or []))


def headphones_comparison() -> RoleModels:
    return RoleModels(
        supervisor=ScriptedChatModel(
            script=[
                decision("researcher", "Busca los audífonos AuraSound X2 y Nimbus Pro y obtén sus reseñas.", "Faltan los datos."),
                decision("analyst", "Calcula estadísticas y sentimiento de ambos productos.", "La investigación cubre ambos."),
                decision("finish", "", "Investigación y análisis vigentes."),
            ]
        ),
        researcher=ScriptedChatModel(
            script=[
                tool_calls(call("buscar_producto", "r1", nombre="AuraSound X2"), call("buscar_producto", "r2", nombre="Nimbus Pro")),
                tool_calls(call("obtener_resenas", "r3", producto_id=1), call("obtener_resenas", "r4", producto_id=2)),
                AIMessage(content="Encontré AuraSound X2 (6 reseñas) y Nimbus Pro (6 reseñas)."),
            ]
        ),
        analyst=ScriptedChatModel(
            script=[
                tool_calls(
                    call("estadisticas_calificaciones", "a1", producto_id=1),
                    call("estadisticas_calificaciones", "a2", producto_id=2),
                    call("sentimiento_resenas", "a3", producto_id=1),
                    call("sentimiento_resenas", "a4", producto_id=2),
                ),
                AIMessage(content="AuraSound X2 promedia 4,17; Nimbus Pro promedia 2,5."),
            ]
        ),
        synthesizer=ScriptedChatModel(script=[answer("Recomiendo los AuraSound X2: promedian 4,17 frente a 2,5.")]),
    )


def damaged_delivery() -> RoleModels:
    return RoleModels(
        supervisor=ScriptedChatModel(
            script=[
                decision("researcher", "Busca en las políticas qué hacer si un producto llega dañado.", "Es una consulta de política."),
                decision("finish", "", "La documentación responde la consulta."),
            ]
        ),
        researcher=ScriptedChatModel(
            script=[
                tool_calls(
                    call("buscar_documentacion", "d1", consulta="producto llega dañado plazo para reportarlo", categoria="politicas")
                ),
                AIMessage(content="Encontré la política de devoluciones."),
            ]
        ),
        analyst=ScriptedChatModel(),
        synthesizer=ScriptedChatModel(script=[answer("Tienes 5 días hábiles para reportarlo [1].", [1, 99])]),
    )


def follow_up_turn() -> RoleModels:
    return RoleModels(
        supervisor=ScriptedChatModel(script=[decision("finish", "", "La conversación ya tiene los datos.")]),
        researcher=ScriptedChatModel(),
        analyst=ScriptedChatModel(),
        synthesizer=ScriptedChatModel(script=[answer("Como vimos, los AuraSound X2 tienen mejores reseñas.")]),
    )
