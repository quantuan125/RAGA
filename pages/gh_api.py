import streamlit as st
from dotenv import load_dotenv
from UI.css import apply_css
from RAG.ingestion.writing import PineconeDB
from langchain.vectorstores.pinecone import Pinecone
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

#from utility.sessionstate import Init


def main():
    load_dotenv()
    st.set_page_config(page_title="test", page_icon="", layout="wide")
    apply_css()
    st.title("TEST")

    pinecone = PineconeDB(documents=[], collection_name="ghost-raga")
    vectorstore = pinecone.get_pinecone_index()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
    st.write(retriever)

    user_query = st.text_input("Enter your query:")

    if st.button("Answer with Runnables"):
        model = ChatAnthropic(temperature=0, model_name="claude-3-haiku-20240307")

        # RAG prompt
        template = """Answer the question based only on the following context:
        {context}
        Question: {question}
        """

        prompt = ChatPromptTemplate.from_template(template)

        gh_chain = (
            RunnableParallel({"context": retriever, "question": RunnablePassthrough()})
            | prompt
            | model
            | StrOutputParser()
        )

        gh_response = gh_chain.invoke(user_query)
        st.session_state['response'] = gh_response
    
    st.write("Final Response:", st.session_state.get('response', None))



    # docs = vectorstore.similarity_search(query)
    # st.write(docs)









if __name__ == "__main__":
    main()