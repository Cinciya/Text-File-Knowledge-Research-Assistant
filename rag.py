import os
from glob import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

#LOAD MULTIPLE PDFs

DATA_PATH = "data"

pdf_files = glob(os.path.join(DATA_PATH, "*.pdf"))

documents = []

for pdf in pdf_files:
    print(f"Loading: {pdf}")
    loader = PyPDFLoader(pdf)
    documents.extend(loader.load())

print(f"\n✅ Loaded {len(documents)} pages")

#SPLIT DOCUMENTS

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

docs = splitter.split_documents(documents)

print(f"✅ Created {len(docs)} chunks")

#EMBEDDINGS (LOCAL)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

#VECTOR DATABASE

vectorstore = FAISS.from_documents(docs, embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

print("✅ Vector DB Ready")

#LOCAL LLM (OLLAMA)

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)
print("✅ Ollama Connected")

#PROMPT TEMPLATE

prompt = ChatPromptTemplate.from_template("""
You are a research assistant.

Answer ONLY using the provided context.
If multiple PDFs contain different ideas,
compare them clearly.

Context:
{context}

Question:
{question}

Answer:
""")

#FORMAT DOCUMENTS

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

#BUILD MODERN RAG PIPELINE
         
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt
    | llm
    | StrOutputParser()
)

print("\n✅ Text File Knowledge Research Assistant Ready!")
print("Type 'exit' to quit.\n")

#CHAT LOOP

while True:
    query = input("Ask research question: ")

    if query.lower() == "exit":
        break

    answer = rag_chain.invoke(query)

    print("\n🤖 Answer:\n")
    print(answer)
    print("\n" + "=" * 60 + "\n")