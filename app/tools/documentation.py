import logging
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.graph.state import DocumentFragment
from app.rag.documents import CHUNK_ID_KEY
from app.rag.index import is_transient
from app.rag.retriever import RAGSystem

log = logging.getLogger("sistema")

MAX_QUERY_CHARS = 500
RETRIEVAL_FAILURE_MESSAGE = (
    "La base documental no respondió. Intenta una vez más; si vuelve a fallar, indícalo en tu resumen."
)


class BuscarDocumentacionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    consulta: str = Field(
        min_length=1,
        max_length=MAX_QUERY_CHARS,
        description=(
            "Qué buscar, en lenguaje natural y con los términos exactos que importen. "
            "Ejemplo: 'garantía de la batería de los audífonos' o 'código de error E-17'."
        ),
    )
    categoria: Literal["manuales", "politicas", "soporte"] | None = Field(
        default=None,
        description=(
            "Limita la búsqueda: 'manuales' (uso, especificaciones y fallas de cada producto), "
            "'politicas' (garantía y devoluciones) o 'soporte' (preguntas frecuentes). Omitir para buscar en todo."
        ),
    )

    @field_validator("consulta")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("consulta no puede estar en blanco")
        return stripped


class DocumentationResult(BaseModel):
    estado: Literal["encontrado", "sin_resultados"] = Field(description="Si hubo fragmentos relevantes.")
    fragmentos: list[DocumentFragment] = Field(description="Fragmentos encontrados, del más al menos relevante.")
    siguiente_paso: str = Field(description="Qué hacer con este resultado.")


def fragment_from(document: Document) -> DocumentFragment:
    metadata = document.metadata
    return DocumentFragment(
        chunk_id=metadata[CHUNK_ID_KEY],
        fuente=metadata["source"],
        seccion=metadata["section"],
        pagina=int(metadata["page"]),
        categoria=metadata["category"],
        texto=document.page_content,
    )


def build_documentation_tool(rag: RAGSystem) -> BaseTool:
    @tool(args_schema=BuscarDocumentacionInput)
    async def buscar_documentacion(consulta: str, categoria: str | None = None) -> dict[str, Any]:
        """Busca en la base documental de la empresa con búsqueda híbrida (léxica BM25 y
        semántica en Pinecone) y devuelve los fragmentos más relevantes, cada uno con su archivo,
        sección y página.

        La base documental contiene los manuales de cada producto (especificaciones, uso,
        códigos de error y solución de problemas), la política de garantía, la política de
        devoluciones y las preguntas frecuentes de soporte. Úsala cuando la tarea pregunte qué
        cubre la garantía, cómo devolver un producto, cómo usarlo o resolver una falla, o qué
        dice el fabricante. No sirve para opiniones de clientes: para eso usa obtener_resenas.
        Si no aparece lo que buscas, reformula la consulta con otros términos una vez.
        """
        try:
            documents = await rag.aretrieve(consulta, categoria)
        except Exception as error:
            if not is_transient(error):
                raise
            log.error("Fallo de la búsqueda documental: %s", type(error).__name__)
            raise ToolException(RETRIEVAL_FAILURE_MESSAGE) from error
        fragments = [fragment_from(document) for document in documents]
        if fragments:
            return DocumentationResult(
                estado="encontrado", fragmentos=fragments, siguiente_paso="Usa los fragmentos que respondan la tarea."
            ).model_dump()
        return DocumentationResult(
            estado="sin_resultados", fragmentos=[], siguiente_paso="Reformula la consulta con otros términos una vez."
        ).model_dump()

    buscar_documentacion.handle_tool_error = True
    return buscar_documentacion
