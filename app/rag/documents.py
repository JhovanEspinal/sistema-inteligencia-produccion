import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.rag.processor import DocumentProcessor

DOCUMENT_GLOB = "*/*.md"
TITLE_HEADING = re.compile(r"^# +(.+)$", re.MULTILINE)
SECTION_HEADING = re.compile(r"^## +(.+)$", re.MULTILINE)
CATEGORY_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"
ID_HASH_LENGTH = 16
TEXT_METADATA_KEY = "text"
CHUNK_ID_KEY = "chunk_id"


class KnowledgeBaseError(Exception): ...


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1, description="ID estable del fragmento; es el mismo ID del vector.")
    source: str = Field(min_length=1, description="Archivo de origen.")
    page: int = Field(ge=1, description="Página lógica: posición de la sección `##` dentro del archivo.")
    section: str = Field(min_length=1, description="Título de la sección a la que pertenece el fragmento.")
    category: str = Field(pattern=CATEGORY_PATTERN, description="Carpeta de la base documental, usada en filtros.")
    chunk_index: int = Field(ge=0, description="Posición del fragmento dentro de su sección.")
    tokens: int = Field(gt=0, description="Tamaño del fragmento en tokens de tiktoken.")
    ingested_at: str = Field(description="Fecha y hora de la preparación en formato ISO 8601.")

    @field_validator("ingested_at")
    @classmethod
    def must_be_iso_datetime(cls, value: str) -> str:
        datetime.fromisoformat(value)
        return value


@dataclass(frozen=True)
class Section:
    source: str
    category: str
    document_title: str
    page: int
    title: str
    text: str


def split_sections(path: Path, category: str) -> list[Section]:
    raw_text = path.read_text(encoding="utf-8")
    title_match = TITLE_HEADING.search(raw_text)
    document_title = title_match.group(1).strip() if title_match else path.stem
    parts = SECTION_HEADING.split(raw_text)
    preamble = TITLE_HEADING.sub("", parts[0], count=1)
    titled_bodies = [(document_title, preamble), *zip(parts[1::2], parts[2::2])]
    return [
        Section(path.name, category, document_title, page, title.strip(), body)
        for page, (title, body) in enumerate(titled_bodies, start=1)
        if body.strip()
    ]


def build_chunk_id(section: Section, chunk_index: int, content: str) -> str:
    digest = hashlib.sha256(f"{section.source}\n{content}".encode("utf-8")).hexdigest()
    return f"{Path(section.source).stem}-{section.page}-{chunk_index}-{digest[:ID_HASH_LENGTH]}"


def prepare_chunks(knowledge_dir: Path) -> list[Document]:
    paths = sorted(knowledge_dir.glob(DOCUMENT_GLOB))
    if not paths:
        raise KnowledgeBaseError(f"No hay documentos {DOCUMENT_GLOB} en {knowledge_dir}")
    processor = DocumentProcessor()
    prepared_at = datetime.now(timezone.utc).isoformat()
    chunks = []
    for path in paths:
        for section in split_sections(path, path.parent.name):
            for chunk_index, text in enumerate(processor.process_document(section.text)):
                content = f"{section.document_title} · {section.title}\n{text}"
                chunk_id = build_chunk_id(section, chunk_index, content)
                metadata = ChunkMetadata(
                    chunk_id=chunk_id,
                    source=section.source,
                    page=section.page,
                    section=section.title,
                    category=section.category,
                    chunk_index=chunk_index,
                    tokens=processor.calculate_tokens(content),
                    ingested_at=prepared_at,
                )
                chunks.append(Document(id=chunk_id, page_content=content, metadata=metadata.model_dump()))
    return chunks
