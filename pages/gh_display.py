import chromadb
import streamlit as st
from collections import defaultdict
from dotenv import load_dotenv
from UI.css import apply_css
from RAG.ingestion.writing import ChromaDB, PineconeDB
from chromadb.config import Settings

def main():
    load_dotenv()
    st.set_page_config(page_title="DB Management", page_icon="🗃️", layout="wide")
    apply_css()
    st.title("Database Management 🗃️")

    database_types = ["chroma", "pinecone"]
    selected_database_type = st.selectbox("Select a database type", database_types)

    if selected_database_type == "chroma":
        vectorstore = ChromaDB(documents=[], collection_name="")
        existing_collections = vectorstore.get_existing_collections()

        if existing_collections:
            selected_collection_name = st.selectbox("Select a collection:", existing_collections)
        else:
            st.write("No existing collections found.")
            return  # Exit if no collections to display
        
        collection = vectorstore.chroma_client.get_collection(name=selected_collection_name)

    elif selected_database_type == "pinecone":
        vectorstore = PineconeDB(documents=[], collection_name="")

        existing_collections = vectorstore.get_existing_collections()

        if existing_collections:
            selected_collection_name = st.selectbox("Select a collection:", existing_collections)
        else:
            st.write("No existing collections found.")
            return  # Exit if no collections to display
        
        collection = vectorstore.client.Index(name=selected_collection_name)
        st.write(collection)

        for ids in collection.list(namespace=selected_collection_name):
            st.write(ids)

    
    if collection:
        document_count = collection.count()
        st.subheader(f"Collection '{selected_collection_name}' has {document_count} documents.")
        if document_count > 0:
            # Listing the first 10 documents
            documents = collection.peek(limit=document_count)

            # Displaying each document chunk with actions
            ids = documents['ids']
            contents = documents.get('documents', [])
            metadatas = documents.get('metadatas', [])
            embeddings = documents.get('embeddings', [])

            parent_docs_dict = defaultdict(list)
            for doc_id, doc in zip(documents['ids'], documents['documents']):
                # Extracting the file name from the doc_id
                file_name = doc_id.rsplit('_', 1)[0]  # Split by the last underscore
                parent_docs_dict[file_name].append(doc)
            
            # Create UI Elements to Select Parent Document
            parent_docs_sorted = sorted(parent_docs_dict.keys())
            st.subheader(f"There are {len(parent_docs_sorted)} documents in the collection.")
            parent_doc = st.radio('Select a document:', parent_docs_sorted)

            filtered_ids = [doc_id for doc_id in ids if doc_id.startswith(parent_doc)]
            #st.write(filtered_ids)

            filtered_docs = [(doc_id, metadatas[ids.index(doc_id)]) for doc_id in filtered_ids]
            #st.write(filtered_docs)
        
            if st.button(f"Delete '{parent_doc}'"):
                st.session_state['delete'] = True

            if st.session_state.get('delete', False):
                st.warning(f"Are you sure you want to delete all chunks in {parent_doc}? This action cannot be undone.")

                if st.button("Yes, Delete All"):

                    st.write("Deleting the following IDs: ", filtered_ids)  # Displaying IDs being deleted
                    collection.delete(ids=filtered_ids)
                    st.session_state['deleted'] = True
        
                    # Reset 'delete' state to False
                    st.session_state['delete'] = False

                    st.experimental_rerun()

            if st.session_state.get('deleted', False):

                st.success(f"The selected document deleted successfully!")
                
                st.session_state['deleted'] = False



            # Creating columns
            col1, col2 = st.columns(2)
            
            # First Column

            with col1:
                st.subheader("Available IDs")
                combined_ids = [
                    f"(Page {doc_metadata.get('page', 'N/A') if doc_metadata else 'N/A'}): {doc_id}"
                    for doc_id, doc_metadata in filtered_docs
                ]
                selected_chunk_id_combined = st.selectbox('Select a chunk:', combined_ids)
                selected_chunk_id = selected_chunk_id_combined.split(": ", 1)[1]

                with st.expander("View All IDs"):
                    for combined_id in combined_ids:
                        st.write(combined_id)
                
            # Find the selected document
            idx = ids.index(selected_chunk_id)  # Find the index of selected_chunk_id in ids list
            selected_content = contents[idx] if idx < len(contents) else ""
            selected_metadata = metadatas[idx] if idx < len(metadatas) else ""
            selected_embedding = embeddings[idx] if idx < len(embeddings) else []
            
            # Display content
            with col2:
                st.subheader("Content:")
                st.write(selected_content)

                # Display metadata and content for the selected chunk
                st.subheader("Metadata")
                st.write(selected_metadata)

                st.subheader("Embedding")
                st.write(selected_embedding)
                
                
                if st.button(f"Delete Page"):
                    st.session_state['delete_chunk'] = True

                if st.session_state.get('delete_chunk', False):
                    st.warning(f"Are you sure you want to delete {selected_chunk_id}? This action cannot be undone.")

                    if st.button("Yes, Delete"):
                        collection.delete(selected_chunk_id)
                        st.session_state['deleted_chunk'] = True
                        
                        # Reset 'delete_chunk' state to False
                        st.session_state['delete_chunk'] = False

                        st.experimental_rerun()

                if st.session_state.get('deleted_chunk', False):
                    st.success(f"{selected_chunk_id} deleted successfully!")
                    
                    # Reset 'deleted_chunk' state
                    st.session_state['deleted_chunk'] = False
        else:
            st.error("Please select a collection to continue.")


if __name__ == "__main__":
    main()