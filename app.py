from flask import Flask, render_template, jsonify, request
from src.helper import download_hugging_face_embeddings, SimpleRetriever
from langchain_pinecone.vectorstores import PineconeVectorStore
import pinecone
from langchain.prompts import PromptTemplate
from langchain.llms import CTransformers
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os
from pinecone import Pinecone, ServerlessSpec
from store_index import embeddings
from src.prompt import *

app = Flask(__name__)

load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
PINECONE_API_ENV = os.environ.get('PINECONE_API_ENV')

# Intializing pincone vector database

index_name = "medical-chatbot"
pc = Pinecone(
    api_key = PINECONE_API_KEY,    
)

# the `retreiver`` replaces the `as_retriever` method
docsearch = PineconeVectorStore.from_existing_index(index_name, embeddings)
retriever = SimpleRetriever(docsearch)

# Creating Prompt using langchain PromptTemplate Method
PROMPT = PromptTemplate(template=prompt_template,
                        input_variables=["context", "question"])

# Creating our LLM instance
llm = CTransformers(model = "model/llama-2-7b-chat.ggmlv3.q4_0.bin",
                    model_type="llama",
                    config={'max_new_tokens': 512,
                            'temperature': 0.8})

qa = RetrievalQA.from_chain_type(
    llm = llm,
    chain_type="stuff",
    retriever = retriever,
    return_source_documents = True,
)

@app.route("/")
def index():
    return render_template('chat.html')

@app.route("/get", methods=["GET", "POST"])
def chat():
    try:
        msg = request.form['msg']
        print("User message:", msg)

        result = qa({"query": msg})
        print("Response: ", result.get("result", "No result key"))
        
        return str(result.get("result", "Error: No result returned"))

    except Exception as e:
        print("Error in chat():", e)
        return f"Error: {str(e)}", 500


if __name__ == '__main__':
    app.run(host = "0.0.0.0", port = 8080, debug = True)

