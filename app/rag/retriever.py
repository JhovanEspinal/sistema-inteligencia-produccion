import logging
import re
from dataclasses import dataclass
from typing import Any

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from app.rag.documents import CHUNK_ID_KEY, TEXT_METADATA_KEY
from app.rag.index import is_transient

log = logging.getLogger("sistema")

TOP_K = 5
CANDIDATES_PER_RETRIEVER = 20
BM25_WEIGHT = 0.5
DENSE_WEIGHT = 0.5

TOKEN_PATTERN = re.compile(r"\w+(?:[.-]\w+)*")
STOPWORDS = frozenset(
    """
    a al algo como con cual cuando de del donde el en es esta este hay la las lo los mi mis no o
    para pero por que qué se si sin su sus un una uno y
    """.split()
)


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in TOKEN_PATTERN.findall(text.lower()):
        if token in STOPWORDS:
            continue
        tokens.append(token)
        if "." in token or "-" in token:
            tokens.extend(re.split(r"[.-]", token))
    return tokens


class LexicalRetriever(BM25Retriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores = self.vectorizer.get_scores(self.preprocess_func(query))
        ranked = sorted(zip(scores, self.docs), key=lambda pair: pair[0], reverse=True)
        return [document for score, document in ranked[: self.k] if score > 0]


class PineconeDenseRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: Any
    embeddings: Embeddings
    namespace: str
    k: int = CANDIDATES_PER_RETRIEVER
    metadata_filter: dict[str, Any] | None = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise NotImplementedError("PineconeDenseRetriever solo admite uso asíncrono (ainvoke)")

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        vector = await self.embeddings.aembed_query(query)
        response = await self.index.query(
            vector=vector,
            top_k=self.k,
            namespace=self.namespace,
            filter=self.metadata_filter,
            include_metadata=True,
        )
        documents = []
        for match in response.matches:
            metadata = dict(getattr(match, "metadata", None) or {})
            text = metadata.pop(TEXT_METADATA_KEY, None)
            if text is not None:
                documents.append(Document(id=match.id, page_content=text, metadata=metadata))
        return documents


@dataclass(frozen=True)
class Channels:
    lexical: LexicalRetriever
    dense: PineconeDenseRetriever
    hybrid: EnsembleRetriever


class RAGSystem:
    def __init__(
        self,
        chunks: list[Document],
        index: Any,
        embeddings: Embeddings,
        namespace: str,
        top_k: int = TOP_K,
        candidates: int = CANDIDATES_PER_RETRIEVER,
    ):
        self.chunks = chunks
        self.index = index
        self.embeddings = embeddings
        self.namespace = namespace
        self.top_k = top_k
        self.candidates = candidates
        self._channels: dict[str | None, Channels] = {}

    def categories(self) -> list[str]:
        return sorted({chunk.metadata["category"] for chunk in self.chunks})

    def channels(self, category: str | None = None) -> Channels:
        if category not in self._channels:
            selected = [
                chunk for chunk in self.chunks if category is None or chunk.metadata["category"] == category
            ]
            if not selected:
                raise ValueError(f"Categoría desconocida: {category!r}. Opciones: {', '.join(self.categories())}")
            lexical = LexicalRetriever.from_documents(selected, preprocess_func=tokenize, k=self.candidates)
            dense = PineconeDenseRetriever(
                index=self.index,
                embeddings=self.embeddings,
                namespace=self.namespace,
                k=self.candidates,
                metadata_filter={"category": {"$eq": category}} if category else None,
            )
            self._channels[category] = Channels(
                lexical=lexical,
                dense=dense,
                hybrid=EnsembleRetriever(
                    retrievers=[lexical, dense], weights=[BM25_WEIGHT, DENSE_WEIGHT], id_key=CHUNK_ID_KEY
                ),
            )
        return self._channels[category]

    async def aretrieve(self, query: str, category: str | None = None) -> list[Document]:
        if not query.strip():
            raise ValueError("La consulta no puede estar vacía")
        channels = self.channels(category)
        try:
            documents = await channels.hybrid.ainvoke(query)
        except Exception as exc:
            if not is_transient(exc):
                raise
            log.warning("Pinecone no disponible (%s): se responde solo con BM25", type(exc).__name__)
            documents = await channels.lexical.ainvoke(query)
        return documents[: self.top_k]
