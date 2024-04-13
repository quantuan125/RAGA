from langchain.text_splitter import MarkdownHeaderTextSplitter
from langchain.schema import Document as LCDocument
from typing import List, Optional


class CustomMarkdownHeaderTextSplitter(MarkdownHeaderTextSplitter):
    def split_text(self, text: str, original_metadata: dict) -> List[LCDocument]:
        # Use the parent class's split_text method to split the text
        split_documents = super().split_text(text)

        # Add the original metadata to each split document
        for doc in split_documents:
            doc.metadata.update(original_metadata)

        return split_documents

class ExtendedDocument(LCDocument):
    """Extended Document class to include embeddings."""

    embedding: Optional[List[float]] = None
    """Optional numerical embeddings associated with the document's content."""