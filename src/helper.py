from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import BaseRetriever
from typing import Any
from pydantic import BaseModel, Field
from langchain.embeddings import HuggingFaceEmbeddings

# Creating SimpleRetriever class for as_retrieval class
class SimpleRetriever(BaseRetriever):
    vectorstore: Any  # Declare as a field with a type hint

    def __init__(self, vectorstore):
        super().__init__()
        self.vectorstore = vectorstore

    def _get_relevant_documents(self, query):
        return self.vectorstore.similarity_search(query, k=2)

    async def _aget_relevant_documents(self, query):
        return self._get_relevant_documents(query)

# Extract data from the PDF
def load_pdf(data):
    loader = DirectoryLoader(data, glob="*.pdf",loader_cls=PyPDFLoader)
    documents = loader.load()

    return documents


# create text chuncks
def text_split(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 500,
                                   chunk_overlap = 20)
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks

# download embedding model
def download_hugging_face_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name = "C:/Users/HP/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2")
    return embeddings

