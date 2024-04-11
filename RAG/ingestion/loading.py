import tempfile
import os
import json
import pandas as pd
import csv
import docx
from langchain_community.document_loaders.text import TextLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_community.document_loaders import PyMuPDFLoader
from llama_parse import LlamaParse
from typing import List, Optional
from langchain.schema import Document
from unstructured.partition.api import partition_via_api
from unstructured.documents.elements import Table, Text
from pydantic import BaseModel
from llmsherpa.readers import LayoutPDFReader
from llmsherpa.readers import Document as LSDocument
from langchain_community.document_loaders import UnstructuredWordDocumentLoader, Docx2txtLoader
from llama_index.core.readers import SimpleDirectoryReader
from llama_index.readers.file.docs.base import DocxReader
#from unstructured.partition.docx import partition_docx


class CustomLayoutPDFReader(LayoutPDFReader):
    def read_pdf(self, path_or_url, contents=None):
        """
        Enhanced read_pdf to ensure compatibility with both absolute and relative file paths.
        """
        if contents is not None:
            pdf_file = (os.path.basename(path_or_url), contents, 'application/pdf')
        else:
            if os.path.isfile(path_or_url):
                # It's a valid file path, handle it directly
                file_name = os.path.basename(path_or_url)
                with open(path_or_url, "rb") as f:
                    file_data = f.read()
                    pdf_file = (file_name, file_data, 'application/pdf')
            else:
                # Assume it's a URL and try to download the PDF
                pdf_file = self._download_pdf(path_or_url)
        
        # This part remains unchanged, as it handles the PDF parsing
        parser_response = self._parse_pdf(pdf_file)
        response_json = json.loads(parser_response.data.decode("utf-8"))
        blocks = response_json['return_dict']['result']['blocks']
        # Assuming Document is a class from llmsherpa or defined elsewhere in your code
        return LSDocument(blocks)


class LangchainDocumentLoader:
    def __init__(self, file_name: str, file_content: bytes, selected_raw_metadata=[]):
        self.file_name = file_name
        self.file_content = file_content
        self.file_extension = os.path.splitext(file_name)[1].lower()
        self.selected_raw_metadata = selected_raw_metadata

    def load_markdown(self, file_path):
        loader = TextLoader(file_path)  # Assuming TextLoader can handle markdown files directly
        documents = loader.load()
        return documents

    def load_csv_excel(self, file_path):
        if self.file_extension in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
            with tempfile.NamedTemporaryFile(delete=False, suffix='.csv', mode='w+') as temp_csv_file:
                df.to_csv(temp_csv_file.name, index=False)
                file_path = temp_csv_file.name

        loader = CSVLoader(file_path)
        documents = loader.load()
        return documents

    def load_pdf_pymu(self, file_path):
        loader = PyMuPDFLoader(file_path)
        documents = loader.load()
        return documents
    
    def load_pdf_llama_parse(self, file_path):
        parsing_instruction = """
        The provided document is a semi-structured pdf. 
        Sections that contains an integer such as "6" or subsection "6.1" must be parsed with corresponding level of markdown headers. 
        Example:
        - "6.
        """
        parsing_instruction=""
        parser = LlamaParse(result_type="markdown", parsing_instruction=parsing_instruction)
        llamaindex_documents = parser.load_data(file_path)
        documents = []
        for doc in llamaindex_documents:
            doc = doc.to_langchain_format()
            documents.append(doc)
        return documents
    
    def load_pdf_unstructured(self, file_path):
        partitioned_elements = partition_via_api(
            filename=file_path,
            chunking_strategy="by_title",
            strategy="hi_res",
            max_characters=3000,
            new_after_n_chars=2500,
            combine_under_n_chars=1000,
            pdf_infer_table_structure=True,
            include_page_breaks=False,
            api_key=os.getenv("UNSTRUCTURED_API"),
            api_url=os.getenv("UNSTRUCTURED_URL")
        )

        documents = []
        for element in partitioned_elements:
            element_metadata = {}
            if element.metadata:
                element_metadata.update(element.metadata.to_dict())
                element_metadata.pop("orig_elements", None)

            element_type = type(element).__name__
            element_text = element.text

            if isinstance(element, Table):
                element_metadata["text_as_html"] = element.text_as_html if hasattr(element, "text_as_html") else ""

            element_metadata["element_type"] = element_type

            document = Document(
                page_content=element_text,
                metadata=element_metadata,
            )
            documents.append(document)

        return documents
   
    def load_pdf_llmsherpa(self, file_path):
        llmsherpa_api_url = "http://localhost:5010/api/parseDocument?renderFormat=all&useNewIndentParser=true"
        do_ocr = True
        if do_ocr:
            llmsherpa_api_url = llmsherpa_api_url + "&applyOcr=yes"
        pdf_reader = CustomLayoutPDFReader(llmsherpa_api_url)
        doc = pdf_reader.read_pdf(file_path)
        print(doc.to_html())
        
        documents = []
        for section in doc.sections():
            section_text = section.to_text(include_children=True, recurse=True)
            section_metadata = {
                "type": "section",
                "html": section.to_html(include_children=True, recurse=True)
            }
            document = Document(
                page_content=section_text,
                metadata=section_metadata
            )
            documents.append(document)

        for table in doc.tables():
            table_text = table.to_text(include_children=True, recurse=True)
            table_metadata = {
                "type": "table",
                "html": table.to_html(include_children=True, recurse=True)
            }
            document = Document(
                page_content=table_text,
                metadata=table_metadata
            )
            documents.append(document)

        return documents
    
    def load_pdf(self, file_path, method):
        pass

    def remove_headers_and_footers():
        pass

    
    def load_docx_langchain(self, file_path):
        loader = Docx2txtLoader(file_path)
        documents = loader.load()
        return documents
    
    def load_docx_llamaindex(self, file_path):
        loader = DocxReader()
        llamaindex_documents = loader.load_data(file_path)
        documents = []
        for doc in llamaindex_documents:
            doc = doc.to_langchain_format()
            documents.append(doc)
        return documents
    
    def load_docx_unstructured(self,file_path):
        partitioned_elements = partition_via_api(
            filename=file_path,
            chunking_strategy="by_title",
            strategy="hi_res",
            max_characters=3000,
            new_after_n_chars=2500,
            combine_under_n_chars=1000,
            pdf_infer_table_structure=True,
            include_page_breaks=False,
            api_key=os.getenv("UNSTRUCTURED_API"),
            api_url=os.getenv("UNSTRUCTURED_URL")
        )

        documents = []
        for element in partitioned_elements:
            element_metadata = {}
            if element.metadata:
                element_metadata.update(element.metadata.to_dict())
                element_metadata.pop("orig_elements", None)

            element_type = type(element).__name__
            element_text = element.text

            if isinstance(element, Table):
                element_metadata["text_as_html"] = element.text_as_html if hasattr(element, "text_as_html") else ""

            element_metadata["element_type"] = element_type

            document = Document(
                page_content=element_text,
                metadata=element_metadata,
            )
            documents.append(document)

        return documents


    
    def add_metadata_to_documents(self, documents):
        for doc in documents:
            if 'file_name' in self.selected_raw_metadata:
                doc.metadata['file_name'] = self.file_name
            if 'file_extension' in self.selected_raw_metadata:
                doc.metadata['file_extension'] = self.file_extension
        return documents
    
