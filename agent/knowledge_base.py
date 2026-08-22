"""
Knowledge base parser and chunker for Aster & Row support documents.
Preserves YAML frontmatter metadata and performs hierarchical markdown chunking.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import re
import yaml


@dataclass
class DocumentMetadata:
    document_id: str
    title: str
    status: str  # active, superseded, draft
    effective_date: Optional[str] = None
    last_reviewed: Optional[str] = None
    audience: str = "customer"  # customer, internal
    policy_authority: str = "official"  # official, none
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    customer_answering: bool = True
    raw_frontmatter: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentMetadata":
        return cls(
            document_id=str(data.get("document_id", "")),
            title=str(data.get("title", "")),
            status=str(data.get("status", "active")).lower(),
            effective_date=str(data.get("effective_date", "")) or None,
            last_reviewed=str(data.get("last_reviewed", "")) or None,
            audience=str(data.get("audience", "customer")).lower(),
            policy_authority=str(data.get("policy_authority", "official")).lower(),
            supersedes=data.get("supersedes"),
            superseded_by=data.get("superseded_by"),
            customer_answering=data.get("customer_answering", True),
            raw_frontmatter=data,
        )


@dataclass
class DocumentChunk:
    chunk_id: str
    filename: str
    doc_id: str
    doc_title: str
    heading: str
    content: str
    metadata: DocumentMetadata
    
    @property
    def source_citation(self) -> str:
        """Formatted source citation e.g. [01-returns-policy-current.md - Standard return window]"""
        if self.heading and self.heading != self.doc_title:
            return f"[{self.filename} - {self.heading}]"
        return f"[{self.filename} - {self.doc_title}]"

    @property
    def is_authoritative(self) -> bool:
        """True if document is active official policy suitable for customer answering."""
        return (
            self.metadata.status == "active"
            and self.metadata.policy_authority == "official"
            and self.metadata.customer_answering is not False
        )

    @property
    def is_internal_rule(self) -> bool:
        """True if document contains internal operational rules like support escalation."""
        return self.metadata.audience == "internal" and self.metadata.policy_authority == "official"


@dataclass
class Document:
    filename: str
    filepath: Path
    metadata: DocumentMetadata
    raw_body: str
    chunks: List[DocumentChunk] = field(default_factory=list)


class KnowledgeBaseLoader:
    """Loads, parses, and chunks markdown documents in the knowledge-base directory."""

    FRONTMATTER_REGEX = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
    HEADING_REGEX = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)

    def __init__(self, kb_dir: Path):
        self.kb_dir = kb_dir
        self.documents: Dict[str, Document] = {}
        self.chunks: List[DocumentChunk] = []

    def load(self) -> List[DocumentChunk]:
        """Loads all markdown documents from knowledge-base/ and builds chunks."""
        self.documents.clear()
        self.chunks.clear()

        if not self.kb_dir.exists():
            raise FileNotFoundError(f"Knowledge base directory not found: {self.kb_dir}")

        for file_path in sorted(self.kb_dir.glob("*.md")):
            doc = self._parse_file(file_path)
            if doc:
                self.documents[doc.filename] = doc
                self.chunks.extend(doc.chunks)

        return self.chunks

    def _parse_file(self, file_path: Path) -> Optional[Document]:
        text = file_path.read_text(encoding="utf-8")
        frontmatter_match = self.FRONTMATTER_REGEX.match(text)

        metadata_dict: Dict[str, Any] = {}
        body = text

        if frontmatter_match:
            frontmatter_str = frontmatter_match.group(1)
            try:
                metadata_dict = yaml.safe_load(frontmatter_str) or {}
            except yaml.YAMLError as e:
                print(f"Warning: Failed to parse YAML in {file_path.name}: {e}")
            body = text[frontmatter_match.end():]

        metadata = DocumentMetadata.from_dict(metadata_dict)
        doc = Document(
            filename=file_path.name,
            filepath=file_path,
            metadata=metadata,
            raw_body=body.strip(),
        )

        doc.chunks = self._chunk_document(doc)
        return doc

    def _chunk_document(self, doc: Document) -> List[DocumentChunk]:
        """Splits markdown body by sections, keeping headings attached to content."""
        chunks: List[DocumentChunk] = []
        lines = doc.raw_body.split("\n")

        current_heading = doc.metadata.title or "General"
        current_lines: List[str] = []
        chunk_idx = 0

        for line in lines:
            heading_match = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
            if heading_match:
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()

                # If we have accumulated lines, create a chunk
                if current_lines:
                    chunk_text = "\n".join(current_lines).strip()
                    if chunk_text:
                        chunks.append(
                            DocumentChunk(
                                chunk_id=f"{doc.filename}#{chunk_idx}",
                                filename=doc.filename,
                                doc_id=doc.metadata.document_id,
                                doc_title=doc.metadata.title,
                                heading=current_heading,
                                content=chunk_text,
                                metadata=doc.metadata,
                            )
                        )
                        chunk_idx += 1
                    current_lines = []

                current_heading = heading_text
                current_lines.append(line)
            else:
                current_lines.append(line)

        # Final chunk
        if current_lines:
            chunk_text = "\n".join(current_lines).strip()
            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.filename}#{chunk_idx}",
                        filename=doc.filename,
                        doc_id=doc.metadata.document_id,
                        doc_title=doc.metadata.title,
                        heading=current_heading,
                        content=chunk_text,
                        metadata=doc.metadata,
                    )
                )

        return chunks
