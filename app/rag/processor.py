import re

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE_TOKENS = 500
CHUNK_OVERLAP_TOKENS = 75

DEFAULT_ENCODING = "cl100k_base"
SEPARATORS = ["\n\n", "\n", " ", ""]

CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f�]")
DECORATIVE_RUNS = re.compile(r"[-_=*|~]{4,}")
HORIZONTAL_WHITESPACE = re.compile(r"[^\S\n]+")
SPACES_AROUND_NEWLINES = re.compile(r" *\n *")
EXTRA_BLANK_LINES = re.compile(r"\n{3,}")


class DocumentProcessor:
    def __init__(
        self,
        model_encoding: str = DEFAULT_ENCODING,
        chunk_size: int = CHUNK_SIZE_TOKENS,
        chunk_overlap: int = CHUNK_OVERLAP_TOKENS,
    ):
        self.tokenizer = tiktoken.get_encoding(model_encoding)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self.calculate_tokens,
            separators=SEPARATORS,
        )

    def clean_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = CONTROL_CHARACTERS.sub("", text)
        text = DECORATIVE_RUNS.sub(" ", text)
        text = HORIZONTAL_WHITESPACE.sub(" ", text)
        text = SPACES_AROUND_NEWLINES.sub("\n", text)
        text = EXTRA_BLANK_LINES.sub("\n\n", text)
        return text.strip()

    def calculate_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, disallowed_special=()))

    def process_document(self, raw_text: str) -> list[str]:
        cleaned_text = self.clean_text(raw_text)
        if not cleaned_text:
            return []
        return self.splitter.split_text(cleaned_text)
