from llama_index.core.schema import Document as LlamaDocument, TextNode
from langchain.schema import Document as LCDocument



@staticmethod
def convert_to_langchain_format(llama_documents):
    lc_documents = []
    for doc in llama_documents:
        print("Convert to LC:", type(doc))
        if isinstance(doc, LlamaDocument):
            doc = doc.to_langchain_format()
            lc_documents.append(doc)
        elif isinstance (doc,TextNode):
            doc = LCDocument(page_content=doc.text, metadata=doc.metadata)
            lc_documents.append(doc)
        else:
            return llama_documents
    return lc_documents
    
@staticmethod
def convert_to_llama_format(lc_documents):
    llama_documents = []
    for doc in lc_documents:
        print("Pre-convert:", type(doc))
        if isinstance(doc, LCDocument):
            doc = LlamaDocument.from_langchain_format(doc)
            llama_documents.append(doc)
            print("After-convert:", type(doc))
        elif isinstance(doc, (LlamaDocument, TextNode)):
            llama_documents.append(doc)
            print("After-convert:", type(doc))
        else:
            print("After-convert:", type(doc))
            raise ValueError(f"Unsupported document type: {type(doc)}")
    return llama_documents