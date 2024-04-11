import json
import os
from typing import Iterable
from langchain.schema import Document

def save_docs_to_jsonl(documents: Iterable[Document], file_name: str, directory="documents"):
    # Ensure the directory exists
    os.makedirs(directory, exist_ok=True)

    # Define the full path for the JSON Lines file
    file_path = os.path.join(directory, f"{file_name}.jsonl")
    
    # Serialize and save documents as JSON Lines
    with open(file_path, "w") as jsonl_file:
        for doc in documents:
            # Assuming doc.to_dict() method exists to convert Document to dictionary
            jsonl_file.write(doc.json() + '\n')

    return file_path

def load_docs_from_jsonl(file_name: str, directory="documents"):
    # Define the full path for the JSON Lines file
    file_path = os.path.join(directory, f"{file_name}.jsonl")
    documents = []

    with open(file_path, "r") as jsonl_file:
        for line in jsonl_file:
            doc_data = json.loads(line)
            #content = getattr(doc_data, 'page_content', getattr(doc_data, 'text', ''))
            doc = Document(page_content=doc_data['page_content'], metadata=doc_data['metadata'])
            documents.append(doc)
            
    return documents