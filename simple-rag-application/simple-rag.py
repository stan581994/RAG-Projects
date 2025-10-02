from document import DocumentLoader
from dotenv import load_dotenv
from langchain_community.docstore.document import Document
from langchain.vectorstores.faiss import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage, SystemMessage
import os

# Load all values from env
load_dotenv()
documentLoader = DocumentLoader()

HF_API_KEY = os.getenv("HF_KEY")

phil_documents = documentLoader.get_documents()

# Check how many docs we have
print(f"We have {len(phil_documents)} documents")

# Wrap each string in a Document
documents = [Document(page_content=text) for text in phil_documents]

# use transformer-based embedding model with local cache
# Set local_files_only=True to use cached model (no internet needed after first download)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# Create FAISS vector store from documents
faiss_store = FAISS.from_documents(documents, embedding_model)

index = faiss_store.index

# Print total Indexex
print(f"Totla number of indexes: {index.ntotal}")

# Print total of dimension
print(f"Total number of dimensions: {index.d}")

# Print embeddings
print(f"Embeddings for the first vector:\n {index.reconstruct(0)}")



llm = HuggingFaceEndpoint(
    repo_id="google/gemma-3-27b-it",
    task = "text-generation"
)

chat_model = ChatHuggingFace(llm = llm)

query = "What is the best place to visit in the philippines?"
context = faiss_store.similarity_search(query)
messages = [
    SystemMessage(content="You are a tourguide in the philippines and answer only based on the retrieved docs and tell I don't know if you have no records retrieved"),
    HumanMessage(content=f"Answer this {query} based on the {context}")
]

ai_output = chat_model.invoke(messages)
print(f"Response: {ai_output}")