import streamlit as st
import tempfile
import base64
import os
import pandas as pd
# from RAG.ingestion.writing import LangchainVectorstore
from RAG.gh_ingestion_pipeline import Ingestion
from utility.gh_utility_json import save_docs_to_jsonl, load_docs_from_jsonl
from RAG.ingestion.writing import ChromaDB, PineconeDB

@st.cache_data
def display_loaded_document(document_file):
    file_extension = os.path.splitext(document_file.name)[1].lower()

    if file_extension == '.pdf':
        # Display PDF using an iframe
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmpfile:
            tmpfile.write(document_file.getvalue())
            pdf_path = tmpfile.name

        with open(pdf_path, "rb") as pdf_file:
            base64_pdf = base64.b64encode(pdf_file.read()).decode('utf-8')
        pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
        st.markdown(pdf_display, unsafe_allow_html=True)

    elif file_extension == '.txt':
        # Display plain text
        st.write(document_file.getvalue().decode('utf-8'))

    elif file_extension == '.md':
        # Display Markdown
        st.markdown(document_file.getvalue().decode('utf-8'))

    elif file_extension in ['.csv', '.xlsx', '.xls']:
        # Display CSV or Excel file using pandas
        if file_extension == '.csv':
            df = pd.read_csv(document_file)
        else:
            df = pd.read_excel(document_file)
        st.dataframe(df)

    else:
        st.write("Unsupported file type for display.")


def handle_step_change():
    """Handles the transition between steps by saving temporary changes."""
    if 'display_documents' in st.session_state and st.session_state['display_documents'] is not None:
        # Commit the temporary changes to the main documents
        st.session_state['ingested_documents'] = st.session_state['display_documents']
        # Reset temporary documents for the next operation
        st.session_state['display_documents'] = None


def load_document_ui():
    load_from_web = st.toggle("Load from Web URL", key="load_from_web_toggle")

    if load_from_web:
        url_input = st.text_input("Enter the URL")
        options=['url']
        default_selections = ['url']

        # Display metadata keys for selection
        selected_metadata_keys = st.multiselect(
            "Select metadata keys to include:",
            options=options,
            default=default_selections,
            key='metadata_key_selection'
        )

        if st.button("Load from Web", key="load_from_web"):
            if url_input:
                urls = [url.strip() for url in url_input.split(", ")]
                st.session_state['ingested_documents'] = []
                ingested_doc = Ingestion.load_from_web(urls, selected_metadata_keys)
                st.session_state['display_loaded_documents'] = ingested_doc.documents
                st.session_state['ingestion_object'] = ingested_doc
                st.session_state['document_loaded'] = True
                st.success(f"Successfully loaded content from {len(urls)} URLs")
            else:
                st.error("Please enter at least one valid URL.")

    else: 

        load_existing_documents = st.checkbox("Load Existing Documents")

        if load_existing_documents:
            directory = "documents"
            file_list = [f[:-6] for f in os.listdir(directory) if f.endswith(".jsonl")]
            
            # Display the selectbox for choosing the existing file
            selected_file = st.selectbox("Select Existing File", file_list, key="existing_file_selectbox")
            
            if st.button("Load Existing File", key="load_existing_file"):
                if selected_file:
                    # Load the existing documents from the selected file
                    loaded_documents = load_docs_from_jsonl(selected_file, directory)
                    ingested_doc = Ingestion(documents=loaded_documents, file_name=selected_file)
                    st.session_state['display_loaded_documents'] = loaded_documents
                    st.session_state['ingestion_object'] = ingested_doc
                    st.session_state['document_loaded'] = True
                    st.success("Successfully loaded document")
                else:
                    st.error("Please select an existing file.")

        else:
            document_file = st.file_uploader("Upload File Here", type=['md', 'csv', 'xlsx', 'xls', 'pdf', 'docx'])
            options=['file_name', 'file_extension']
            default_selections = ['file_name', 'file_extension']

            # Display metadata keys for selection
            selected_metadata_keys = st.multiselect(
                "Select metadata keys to include:",
                options=options,
                default=default_selections,
                key='metadata_key_selection'
            )

            if st.button("Load Documents", key="load_documents"):
                if document_file:
                    st.session_state['ingested_documents'] = None
                    ingested_doc = Ingestion.load_from_docs(
                        file_name=document_file.name,
                        file_content=document_file.getvalue(),
                        selected_raw_metadata=selected_metadata_keys
                    )
                    st.session_state['display_loaded_documents'] = ingested_doc.documents
                    st.session_state['ingestion_object'] = ingested_doc
                    st.session_state['document_loaded'] = True
                    st.success("Successfully loaded document")
                else:
                    st.error("Please upload a document.")

    
    if st.session_state.get('document_loaded', False):
        #st.write(st.session_state['display_documents'])
        display_document_checkbox = st.checkbox("Document Display", key="display_document_checkbox")
        display_loaded_documents = st.session_state.get('display_loaded_documents', None)
        #content = getattr(display_loaded_documents, 'page_content', getattr(display_loaded_documents[0], 'text', ''))

        if display_document_checkbox:
            # Create two columns with 40% and 60% width
            col1, col2, col3 = st.columns([0.3, 0.05, 0.5], gap='large')

            # Display the loaded document in the first column
            with col1:
                st.write(display_loaded_documents)
                for i, doc in enumerate(display_loaded_documents, start=1):
                    content = getattr(doc, 'page_content', getattr(doc, 'text', ''))
                    html_content = doc.metadata.get('html', '')
                    st.subheader(f"Document {i}:")
                    st.write(content)
                    st.markdown(html_content, unsafe_allow_html=True)

            # Display the PDF in the second column using an iframe
            with col3:
                display_loaded_document(document_file)
        else:
            st.write(display_loaded_documents)
            for i, doc in enumerate(display_loaded_documents, start=1):
                content = getattr(doc, 'page_content', getattr(doc, 'text', ''))
                html_content = doc.metadata.get('html', '')
                st.subheader(f"Document {i}:")
                #st.write(content)
                #st.code(content, language="markdown")
                edited_content = st.text_area(f"Edit Document {i}", value=content, height=1000)
                doc.page_content = edited_content
                st.code(edited_content, language="markdown")
                #st.markdown(html_content, unsafe_allow_html=True)

        if st.button("Save Loaded Document", key="saved_loaded_documents"):
            ingested_doc = st.session_state['ingestion_object']
            st.session_state['ingested_documents'] = ingested_doc.documents
            file_path = save_docs_to_jsonl(ingested_doc.documents, ingested_doc.file_name)
            st.success(f"Document '{ingested_doc.file_name}' loaded successfully. Saved at {file_path}.")
    

    

def process_document_ui():
    if 'ingested_documents' in st.session_state:
        # Display the loaded document or its metadata
        ingested_documents = st.session_state['ingested_documents'] 
        st.write("Previous Docs", ingested_documents)

        processing_options = st.multiselect(
            "Select Processing Options",
            ['splitting', 'indexing', 'cleaning', 'filtering'],
            default=['splitting', 'indexing', 'cleaning', 'filtering'],
            key='processing_options'
        )

        processing_options_dict = {}
        processed_documents = ingested_documents

        for option in processing_options:
            if option == 'splitting':
                with st.expander("Splitting Configuration"):
                    splitter_type = st.selectbox(
                        "Select splitting method",
                        ('Markdown Header Splitter', 'Recursive Splitter', 'Character Splitter'),
                        key='splitting_method'
                    )
                    chunk_size = st.slider(
                        "Choose the size of text chunks",
                        min_value=100,
                        max_value=10000,
                        value=2000,
                        step=100
                    )
                    chunk_overlap = st.slider(
                        "Choose the overlap between text chunks",
                        min_value=0,
                        max_value=500,
                        value=200,
                        step=10
                    )

                    processing_options_dict['splitting'] = {
                        'splitter_type': splitter_type,
                        'chunk_size': chunk_size,
                        'chunk_overlap': chunk_overlap
                    }
                
                ingested_doc = Ingestion.from_processing(processed_documents, processing_options_dict)
                processed_documents = ingested_doc.documents


        # Indexing options
            elif option == 'indexing':
                with st.expander("Indexing Configuration"):
                    all_metadata_keys = set()
                    for doc in processed_documents:
                        all_metadata_keys.update(doc.metadata.keys())
                    all_metadata_keys.add('unique_id')
                    sorted_metadata_keys = sorted(list(all_metadata_keys))

                    default_selections = ['unique_id'] + [key for key in ['title', 'file_name'] if key in sorted_metadata_keys]
                    selected_metadata_keys = st.multiselect(
                        "Select metadata keys to keep:",
                        options=sorted_metadata_keys,
                        default=default_selections,
                        key='metadata_key_selection'
                    )
                    processing_options_dict['indexing'] = {
                        'selected_keys': selected_metadata_keys
                    }
                
                ingested_doc = Ingestion.from_processing(processed_documents, processing_options_dict)
                processed_documents = ingested_doc.documents

            elif option == 'cleaning':
                with st.expander("Cleaning"):
                    processing_options_dict['cleaning'] = True

                    ingested_doc = Ingestion.from_processing(processed_documents, processing_options_dict)
                    processed_documents = ingested_doc.documents
            
            # Filtering options
            elif option == 'filtering':
                with st.expander("Filtering"):
                    processing_options_dict['filtering'] = True

                    ingested_doc = Ingestion.from_processing(processed_documents, processing_options_dict)
                    processed_documents = ingested_doc.documents

        st.session_state['display_processing_documents'] = processed_documents
        st.write(st.session_state.get('display_processing_documents', None))
        
        for doc in processed_documents:
            content = getattr(doc, 'page_content', getattr(doc, 'text', ''))
            st.code(content, language="markdown")

        if st.button("Save Split Document", key='split_document'):
            # Initialize the document splitter with the loaded document

            st.session_state['ingested_documents'] = processed_documents

            st.success("Save documents successfully.")

            #st.rerun()
            
            
            

def write_document_ui():
    if 'ingested_documents' in st.session_state:
        ingested_documents = st.session_state['ingested_documents'] 
        st.write("Previous Docs", ingested_documents)

        # Select the database type
        database_types = ["chroma", "pinecone"]
        selected_database_type = st.selectbox("Select a database type", database_types)

        if selected_database_type == "chroma":
            vectorstore = ChromaDB(documents=[], collection_name="")
            existing_collections = vectorstore.get_existing_collections()
        elif selected_database_type == "pinecone":
            vectorstore = PineconeDB(documents=[], collection_name="")
            existing_collections = vectorstore.get_existing_collections()
            st.write(vectorstore)
            st.write(existing_collections)
        else:
            raise ValueError(f"Unsupported database type: {selected_database_type}")

        # Select or create a collection name
        selected_collection = st.selectbox("Select a collection", existing_collections, placeholder="Choose a collection")

        # Check if the user wants to create a new collection
        create_new_collection = st.checkbox("Create a new collection")

        if create_new_collection:
            collection_name = st.text_input("Enter a new collection name")
        else:
            collection_name = selected_collection

        document_embedder = None  # Set the document embedder if needed

        if st.button("Write Document to Database", key='write_document'):
            # Perform metadata customization
            if collection_name:
                Ingestion.from_writing(ingested_documents, selected_database_type, collection_name, document_embedder)
                st.success("Save documents successfully.")
            else:
                st.warning("Please enter a collection name.")