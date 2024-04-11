import streamlit as st
import chromadb
from chromadb import Settings
from dotenv import load_dotenv
from UI.css import apply_css
#from utility.sessionstate import Init
import extra_streamlit_components as stx
from UI.display_raga import load_document_ui, process_document_ui, write_document_ui
from utility.utils_raga import load_docs_from_jsonl



    
def main():
    load_dotenv()
    st.set_page_config(page_title="test", page_icon="", layout="wide")
    apply_css()
    st.title("TEST")
    
    with st.empty():
        if 'ingested_documents' not in st.session_state:
            st.session_state['ingested_documents'] = None
        if 'temp_documents' not in st.session_state:
            st.session_state['temp_documents'] = None

        if 'current_step' not in st.session_state:
            st.session_state['current_step'] = 0 

    #previous_step = st.session_state.get('current_step', 0)
    pipeline_steps = ["Document Loading", "Document Processing", "Write to Database"]
    st.session_state['current_step'] = stx.stepper_bar(steps=pipeline_steps, lock_sequence=False)
    st.write(st.session_state.current_step)

    col1, col2 = st.columns([0.8, 0.2], gap='small')
    with col2:
        if st.button("Reset Document Ingestion"):
            if 'ingestion_object' in st.session_state and st.session_state['ingestion_object']:
                original_documents = load_docs_from_jsonl(st.session_state['ingestion_object'].file_name)
                st.session_state['ingested_documents'] = original_documents
                st.session_state['temp_documents'] = original_documents
                #st.rerun()
                st.success("Document ingestion reset to original state.")

    # if st.session_state['current_step'] != previous_step:
    #     # If the current step has changed, handle the transition
    #     handle_step_change()

    if st.session_state.current_step == 0:
        load_document_ui()
    elif st.session_state.current_step == 1:
        process_document_ui()
    elif st.session_state.current_step == 2:
        write_document_ui()

    #st.write(st.session_state.get('ingested_documents', None))

           

        # if 'splitted_documents' in st.session_state:
        #     splitted_documents = st.session_state['splitted_documents']
        #     st.write(splitted_documents)

            # format_func = lambda x: "OpenAI Embedding Model" if x == 'openai' else "HuggingFace Embedding Model"

            # embedding_model_selection = st.selectbox(
            #     "Select embedding model",
            #     ('openai', 'huggingface'),  # Updated options to match the input expected by `embed_documents`
            #     format_func=format_func,  # Formatting for display
            #     key='embedding_model'
            # )

            # if st.button("Embed Document", key='embed_document'):
            #     embedder = LangchainEmbedder(splitted_documents)
            #     # Directly use the selected model type to process embeddings
            #     embeddings = embedder.embed_documents(embedding_model_selection)
                
            #     # Store and display the embeddings
            #     st.session_state['embedded_documents'] = embeddings


            # if 'embedded_documents' in st.session_state:
            #     embedded_documents = st.session_state['embedded_documents']
            #     st.write(embedded_documents)

            #     if st.button("Add Document Metadata", key='customize_metadata'):
            #         # Perform metadata customization
            #         document_processor = LangchainDocumentProcessor(embedded_documents)
            #         indexed_documents = document_processor.add_unique_id_to_metadata()
            #         st.session_state['indexed_documents'] = indexed_documents


            #     if 'indexed_documents' in st.session_state:
            #         indexed_documents = st.session_state['indexed_documents']
            #         st.write(indexed_documents)
                    

            #         if st.button("Add Document to Database", key='add_to_database'):
            #             vectorstore = LangchainVectorstore(indexed_documents)

            #             # Specify the name of your collection
            #             collection_name = 'test2'

            #             # Add your documents to the collection
            #             vectorstore.add_documents_to_collection(collection_name)
            #             st.success(f"Document added to vector database successfully.")

            #             st.session_state['vs_collection'] = vectorstore.chroma_client.get_collection(name="test2")

                    
            #         if 'vs_collection' in st.session_state:
            #             collection = st.session_state['vs_collection']
            #             st.write(collection)




if __name__ == "__main__":
    main()