import os 
import streamlit as st 
from dotenv import load_dotenv 

#Langchain imports 
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#Step 1: Page Configuration 
st.set_page_config(page_title="C++ Rack Chatbot", page_icon="🗨️")
st.title("🗨️ C++ Rack Chatbot")
st.write("Ask any question related to C++ introduction")

#Step2: Load Enviornment Variables
load_dotenv()

#Step3 : Cache document loading 
@st.cache_resource
def load_vector_store():
    #step A: Load Document 
    loader = TextLoader("C++_Introduction.txt", encoding="utf-8")
    documents = loader.load()

    #step B: Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, 
        chunk_overlap=20 
        #Chunk overlap - 20 characters overlaps 
        # Overlap helps maintain context continuity 
    )
    final_documents = text_splitter.split_documents(documents)

    #step C: Embeddings 
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
        #This is the embedding model
    )

    #Step D: Create FAISS vector store 
    #Converts each chunk to embedding, then stores them and makes searchable
    db = FAISS.from_documents(final_documents, embedding_model)

    #return faiss database
    return db 

#Vector database runs only once because of cache concepts 
db = load_vector_store()

query = st.text_input("Enter your question about c++ ")

if query:
    # converts user question to embeddings
    #Searches FAISS Database 
    documents = db.similarity_search(query, k=3)

    st.subheader("📒 Retrived context")
    
    for i, doc in enumerate(documents):
        st.markdown(f"**Result : {i+1} : **")
        st.write(doc.page_content)


                   