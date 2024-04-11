import tempfile
import os
from RAG.ingestion.loading import LangchainDocumentLoader
from RAG.ingestion.processing import LangchainDocumentSplitter, LangchainDocumentIndexer, LangchainDocumentProcessor
from RAG.ingestion.writing import LangchainVectorstore




class Ingestion:
    def __init__(self, documents=[], file_name=None):
        self.documents = documents
        self.file_name = file_name

    @classmethod
    def from_loading(cls, file_name, file_content, selected_raw_metadata=[]):
        loader = LangchainDocumentLoader(file_name, file_content, selected_raw_metadata=selected_raw_metadata)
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

        documents = loader.add_metadata_to_documents(documents)
        return cls(documents=documents, file_name=file_name)

    
    @classmethod
    def from_processing(cls, documents, processing_options):
        processed_documents = documents

        for option in processing_options:
            if option == 'splitting':
                splitter_type = processing_options['splitting']['splitter_type']
                chunk_size = processing_options['splitting']['chunk_size']
                chunk_overlap = processing_options['splitting']['chunk_overlap']
                splitter = LangchainDocumentSplitter(processed_documents, splitter_type, chunk_size, chunk_overlap)
                processed_documents = splitter.split()
            
            elif option == 'indexing':
                selected_keys = processing_options['indexing']['selected_keys']
                indexer = LangchainDocumentIndexer(processed_documents)
                processed_documents = indexer.process_metadata(selected_keys)
            
            elif option == 'cleaning':
                processor = LangchainDocumentProcessor(processed_documents)
                processed_documents = processor.clean_chunks_content()
            
            elif option == 'filtering':
                processor = LangchainDocumentProcessor(processed_documents)
                processed_documents = processor.filter_short_documents()

        return cls(documents=processed_documents)
    
    @classmethod
    def from_writing(cls, documents, collection_name, document_embedder=None, db_path="db/chroma"):
        vectorstore = LangchainVectorstore(documents, collection_name, document_embedder, db_path)
        vectorstore.write_documents()