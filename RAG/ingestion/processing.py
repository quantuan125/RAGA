from langchain.text_splitter import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter, CharacterTextSplitter
from unstructured.cleaners.core import clean_extra_whitespace, clean_dashes, clean_bullets, clean_trailing_punctuation, clean_ordered_bullets
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings, OpenAIEmbeddings
from typing import List, Optional
from llama_index.core.schema import Document as LlamaDocument
from langchain.schema import Document as LCDocument
import json
import uuid
import os
import copy
from RAG.ingestion.custom.gh_custom_splitter import CustomMarkdownHeaderTextSplitter, ExtendedDocument 
from llama_index.core.node_parser import MarkdownNodeParser
from utility.gh_utility_document_format import convert_to_llama_format, convert_to_langchain_format

class DocumentSplitter:
    
    def __init__(self, documents, splitter_type, chunk_size, chunk_overlap):
        
        # Assuming these settings could be dynamically set or passed in as parameters as needed
        self.documents = copy.deepcopy(documents)
        self.splitter_type = splitter_type
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", " ", ""]
        self.headers_md = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")]
        # Save headers to a JSON file if needed
        # LangchainDocumentSplitter.save_headers_to_split_on(self.headers_to_split_on)

    def split(self):
        if self.splitter_type == 'Markdown Header Splitter':
            return self.llama_markdown_splitter()
        elif self.splitter_type == 'Recursive Splitter':
            return self.lc_recursive_splitter()
        elif self.splitter_type == 'Character Splitter':
            return self.lc_character_splitter()
        else:
            raise ValueError(f"Unsupported splitting function: {self.splitter_type}")

    def lc_markdown_header_splitter(self):
        md_header_splitted_documents = []
        markdown_splitter = CustomMarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_md,
            strip_headers=False,
            )
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
        )

        for doc in self.documents:
            #content = getattr(doc, 'page_content', getattr(doc, 'text', ''))
            header_documents = markdown_splitter.split_text(doc.page_content, doc.metadata)
            section_documents = text_splitter.split_documents(header_documents)
            md_header_splitted_documents.extend(section_documents)

        # st.markdown("### Header MD Splitted Chunks:")
        # st.write(md_header_splitted_documents)
        return md_header_splitted_documents

    def lc_recursive_splitter(self):
        recursive_splitted_documents = []
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
        )

        for doc in self.documents:
            section_documents = text_splitter.split_documents([doc])
            recursive_splitted_documents.extend(section_documents)

        # st.markdown("### Recursive Splitted Document Chunks:")
        # st.write(recursive_splitted_documents)
        return recursive_splitted_documents

    def lc_character_splitter(self):
        character_splitted_documents = []
        text_splitter = CharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        for doc in self.documents:
            section_documents = text_splitter.split_documents([doc])
            character_splitted_documents.extend(section_documents)

        # st.markdown("### Character Splitted Document Chunks:")
        # st.write(character_splitted_documents)
        return character_splitted_documents
    
    def llama_markdown_splitter(self):
        #documents = self.documents
        #print(self.documents)
        llama_documents = convert_to_llama_format(self.documents)
        #print(llama_documents)

        splitter = MarkdownNodeParser()
        documents = splitter.get_nodes_from_documents(llama_documents)
        lc_documents = convert_to_langchain_format(documents)
        return lc_documents
    
    
    

class DocumentIndexer:
    def __init__(self, documents):
        self.documents = copy.deepcopy(documents)
        
    def process_metadata(self, selected_keys):
        """Adds 'unique_id' to metadata if selected, and filters metadata to keep only selected keys."""
        for doc in self.documents:
            if 'unique_id' in selected_keys:
                # Generate a unique ID combining filename from metadata and a UUID
                file_name = doc.metadata.get('file_name', 'unknown')
                unique_id = f"{file_name}_{uuid.uuid4()}"
                doc.metadata['unique_id'] = unique_id
            
            # Filter metadata to keep only selected keys (including 'unique_id' if it was added)
            doc.metadata = {key: value for key, value in doc.metadata.items() if key in selected_keys}
        
        return self.documents


class DocumentProcessor:
    def __init__(self, documents):
        self.documents = copy.deepcopy(documents)

    def clean_chunks_content(self):
        cleaning_functions = [
            clean_extra_whitespace, 
            clean_dashes,
            clean_bullets, 
            clean_trailing_punctuation, 
            clean_ordered_bullets
        ]

        for document in self.documents:
            cleaned_text = document.page_content
            for cleaning_function in cleaning_functions:
                # Apply each cleaning function to the text
                cleaned_text = cleaning_function(cleaned_text)
            
            # Update the document's page_content with the cleaned text
            document.page_content = cleaned_text

        return self.documents
    
    def filter_short_documents(self):
        """
        Removes documents with page content of 50 characters or less.

        Args:
            document_chunks (List[Document]): A list of Document objects.

        Returns:
            List[Document]: A list of Document objects with the short ones removed.
        """
        filtered_documents = [doc for doc in self.documents if len(doc.page_content) > 50]

        return filtered_documents
    

class DocumentEmbedder:
    def __init__(self, documents, model_type: str):
        self.documents = documents
        self.model_type = model_type

    def extract_texts(self):
        # Extracts the page_content from each document
        return [doc.page_content for doc in self.documents]

    def openai_embedding_model(self):
        embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
        return embedding_model

    def huggingface_embedding_model(self):
        inference_api_key = os.getenv('HF_API_TOKEN')
        model_name = "BAAI/bge-large-en-v1.5"
        api_url = "https://api-inference.huggingface.co/models/BAAI/bge-large-en-v1.5"

        embedding_model = HuggingFaceInferenceAPIEmbeddings(api_key=inference_api_key, model_name=model_name, api_url=api_url)
        return embedding_model

    def embed_documents(self) -> List[ExtendedDocument]:
        if self.model_type == 'openai':
            embedding_model = self.openai_embedding_model()
        elif self.model_type == 'huggingface':
            embedding_model = self.huggingface_embedding_model()
        else:
            raise ValueError("Unsupported model type. Please choose either 'openai' or 'huggingface'.")
        
        texts = self.extract_texts()
        embeddings = embedding_model.embed_documents(texts)

        # Create ExtendedDocument instances with embeddings
        embedded_documents = []
        for i, doc in enumerate(self.documents):
            embedded_document = ExtendedDocument(
                page_content=doc.page_content,  # Keep original page_content
                metadata=doc.metadata,  # Keep original metadata
                embedding=embeddings[i]  # Add embedding
            )
            embedded_documents.append(embedded_document)

        return embedded_documents