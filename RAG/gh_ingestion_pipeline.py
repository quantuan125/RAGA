import tempfile
import os
from RAG.ingestion.loading import DocumentLoader, WebLoader
from RAG.ingestion.processing import DocumentSplitter, DocumentIndexer, DocumentProcessor
from RAG.ingestion.writing import ChromaDB, PineconeDB
from utility.gh_utility_document_format import convert_to_llama_format, convert_to_langchain_format

class Ingestion:
    def __init__(self, documents=[], file_name=None):
        self.documents = documents
        self.file_name = file_name

    @classmethod
    def load_from_web(cls, urls=[], selected_metadata_keys=[]):
        loader = WebLoader(urls)
        documents = loader.load_with_llamaindex()
        #documents = convert_to_langchain_format(documents)
        
        for i, doc in enumerate(documents):
            if i < len(urls):
                doc = cls.add_metadata_to_documents([doc], selected_metadata_keys, url=urls[i])[0]
                documents[i] = doc
        
        return cls(documents=documents)

    @classmethod
    def load_from_docs(cls, file_name, file_content, selected_metadata_keys=[]):
        loader = DocumentLoader(file_name, file_content)
        with tempfile.NamedTemporaryFile(delete=False, suffix=loader.file_extension) as tmpfile:
            tmpfile.write(loader.file_content)
            file_path = tmpfile.name
            print(file_path)

        try:
            if loader.file_extension == '.md':
                documents = loader.load_markdown(file_path)
            elif loader.file_extension in ['.csv', '.xlsx', '.xls']:
                documents = loader.load_csv_excel(file_path)
            elif loader.file_extension == '.pdf':
                documents = loader.load_pdf_llama_parse(file_path)
            elif loader.file_extension == '.docx':
                documents = loader.load_docx_unstructured(file_path)
            else:
                raise ValueError("Unsupported file format. Please upload a .md, .pdf, .csv, .xlsx, or .xls file.")
        finally:
            os.remove(file_path)

        #documents = convert_to_langchain_format(documents)
        documents = cls.add_metadata_to_documents(documents, selected_metadata_keys, file_name=file_name, file_extension=loader.file_extension)
        return cls(documents=documents, file_name=file_name)

    
    @classmethod
    def from_processing(cls, documents, processing_options):
        processed_documents = documents

        for option in processing_options:
            if option == 'splitting':
                splitter_type = processing_options['splitting']['splitter_type']
                chunk_size = processing_options['splitting']['chunk_size']
                chunk_overlap = processing_options['splitting']['chunk_overlap']
                splitter = DocumentSplitter(processed_documents, splitter_type, chunk_size, chunk_overlap)
                processed_documents = splitter.split()
                #processed_documents = convert_to_langchain_format(processed_documents)
            
            elif option == 'indexing':
                selected_keys = processing_options['indexing']['selected_keys']
                indexer = DocumentIndexer(processed_documents)
                processed_documents = indexer.process_metadata(selected_keys)
            
            elif option == 'cleaning':
                processor = DocumentProcessor(processed_documents)
                processed_documents = processor.clean_chunks_content()
            
            elif option == 'filtering':
                processor = DocumentProcessor(processed_documents)
                processed_documents = processor.filter_short_documents()

        return cls(documents=processed_documents)
    
    @classmethod
    def from_writing(cls, documents, database_type, collection_name, document_embedder=None):
        if database_type == "chroma":
            vectorstore = ChromaDB(documents, collection_name, document_embedder)
        elif database_type == "pinecone":
            vectorstore = PineconeDB(documents, collection_name, document_embedder)
        else:
            raise ValueError(f"Unsupported database type: {database_type}")
        
        vectorstore.write_documents()



    @staticmethod
    def add_metadata_to_documents(documents, selected_metadata_keys, file_name=None, file_extension=None, url=None):
        for doc in documents:
            if 'file_name' in selected_metadata_keys and file_name:
                doc.metadata['file_name'] = file_name
            if 'file_extension' in selected_metadata_keys and file_extension:
                doc.metadata['file_extension'] = file_extension
            if 'url' in selected_metadata_keys and url:
                doc.metadata['url'] = url
        return documents