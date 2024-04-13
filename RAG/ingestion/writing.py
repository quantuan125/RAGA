import os
import streamlit as st
import chromadb
from chromadb.config import Settings
from langchain.vectorstores.chroma import Chroma
from langchain.vectorstores.redis import Redis
from langchain.schema import Document
from langchain_community.embeddings.openai import OpenAIEmbeddings
import uuid
from llama_index.core import VectorStoreIndex
from langchain.vectorstores.pinecone import Pinecone
from pinecone import Pinecone as PineconeClient

class ChromaDB:
    def __init__(self, documents, collection_name=str, document_embedder=None, db_path="db/chroma"):
        self.documents = documents
        self.collection_name = collection_name
        #settings=Settings(chroma_api_impl="chromadb.api.segment.SegmentAPI")
        self.chroma_client = chromadb.PersistentClient(path=db_path)
        self.document_embedder = document_embedder or OpenAIEmbeddings(model="text-embedding-3-small")

    def get_existing_collections(self):
        collections = self.chroma_client.list_collections()
        sorted_collections = sorted([col.name for col in collections])
        return sorted_collections

    def add_documents_to_collection(self):
        # Create or get the collection
        collection = self.chroma_client.get_or_create_collection(name=self.collection_name)
        
        # Prepare the data for adding to the collection
        documents = [doc.page_content for doc in self.documents]
        metadatas = [doc.metadata for doc in self.documents]
        embeddings = [doc.embedding for doc in self.documents]
        ids = [doc.metadata.get('unique_id', f'doc_{i}') for i, doc in enumerate(self.documents)]
        
        # Add documents to the collection
        collection.add(embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids)

    def add_documents_to_database(self):
        chroma = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.document_embedder,
            client=self.chroma_client
        )

        for doc in self.documents:
            file_name = doc.metadata.get('file_name')
            
            # Check if documents exist by file_name
            existing_docs = chroma.get(
                where={"file_name": {"$eq": file_name}},
                include=["documents", "metadatas", "embeddings"]
            )
            
            if existing_docs["ids"]:
                # Documents exist, update them
                doc_ids = existing_docs["ids"]
                
                # Update the documents
                chroma.update_documents(
                    ids=doc_ids,
                    documents=self.documents,
                )
            else:
                # Use the ids that were passed to the function, which already include the file name
                use_unique_id = all('unique_id' in doc.metadata for doc in self.documents)

                # If 'unique_id' is present in all documents, use it as the id
                ids = [doc.metadata['unique_id'] for doc in self.documents] if use_unique_id else None

                if ids is None:
                    unique_ids = [doc.metadata.get('unique_id') for doc in self.documents]
                    if len(unique_ids) != len(set(unique_ids)):
                        # Generate new IDs combining filename and a UUID
                        ids = [f"{doc.metadata.get('file_name', 'unknown')}_{uuid.uuid4()}" for doc in self.documents]
                    else:
                        ids = unique_ids

                print(self.documents)

                Chroma.from_documents(
                    documents=self.documents, 
                    embedding=self.document_embedder, 
                    ids=ids,  
                    client=self.chroma_client, 
                    collection_name=self.collection_name
                )


    def check_document_exists(self, file_name):
        """
        Check if a document with the same file name already exists in the Chroma database.
        
        Args:
        - collection: The Chroma collection object
        
        Returns:
        - bool: True if document exists, False otherwise
        """
        # Fetch documents from the Chroma collection with the same filename
        matching_documents = self.collection_name.get(where={"file_name": {"$eq": file_name}}, include=["documents"])
        document_ids = matching_documents.get("ids", [])
        
        return document_ids
        
    def write_documents(self):
        if isinstance(self.documents[0], Document):
            self.add_documents_to_database()
        else:
            self.add_documents_to_collection()


class PineconeDB:
    def __init__(self, documents, collection_name=str, document_embedder=None, index_name="ghost-raga"):
        self.documents = documents
        self.index_name = index_name
        self.collection_name = collection_name
        self.client = PineconeClient(api_key=os.getenv("PINECONE_API_KEY"))
        self.document_embedder = document_embedder or OpenAIEmbeddings(model="text-embedding-3-small")

    def get_existing_collections(self):
        collections = self.client.list_indexes()
        sorted_collections = sorted([col.name for col in collections])
        return sorted_collections
    
    def get_pinecone_index(self):
        vectorstore = Pinecone.from_existing_index(
            index_name=self.index_name, 
            embedding=self.document_embedder,
            namespace=self.collection_name
            )
        
        return vectorstore
    
    def write_documents(self):
        Pinecone.from_documents(
            documents=self.documents,
            embedding=self.document_embedder,
            index_name=self.index_name,
            namespace=self.collection_name,
        )

