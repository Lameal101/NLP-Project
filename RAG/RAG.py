from google import genai
import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
import hashlib

load_dotenv()

chromaclient = chromadb.PersistentClient(path="./chromadb")
collection = chromaclient.get_or_create_collection("healthcare_data")

client = genai.Client()

# Text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""]
)


def get_file_hash(file_path):
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def embedding(documents, file_hash, source_file): #Embedding into vectorDB

    embeddings = []

    for document in documents:
        result = client.models.embed_content(
            model="gemini-embedding-2",
            contents=document.page_content
        )

        embeddings.append(result.embeddings[0].values)

    ids = [
        f"{file_hash}_{i}"
        for i in range(len(documents))
    ]

    metadatas = [
        {
            "source_file": source_file,
            "file_hash": file_hash,
            "page": doc.metadata.get("page", -1),
            "chunk_index": i,
            "file_type": "pdf"
        }
        for i, doc in enumerate(documents)
    ]

    collection.upsert(
        documents=[doc.page_content for doc in documents],
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas
    )
    
def process_single(pdf_file): #For andding new files
    pdf_dir = Path(pdf_file)
    source_file = str(pdf_file.relative_to(pdf_dir))
    file_hash = get_file_hash(pdf_file)

    existing = collection.get(
        where={"source_file": source_file},
        include=["metadatas"]
    )

    if existing["metadatas"]:

        old_hash = existing["metadatas"][0]["file_hash"]

        if old_hash == file_hash:
            print(f"Skipping unchanged file: {source_file}")
            return

        collection.delete(
            where={"source_file": source_file}
        )

        print(f"Updating modified file: {source_file}")

    else:
        print(f"Processing new file: {source_file}")

    try:

        loader = PyPDFLoader(str(pdf_file))
        documents = loader.load()

        for doc in documents:
            doc.metadata["source_file"] = source_file
        
        split_docs = text_splitter.split_documents(documents)

        embedding(split_docs, file_hash, source_file)

        print(f"Stored {len(split_docs)} chunks.")

    except Exception as e:
        print(f"Error processing {source_file}: {e}")

def process_full(directory): #run it only once

    pdf_dir = Path(directory)
    pdf_files = list(pdf_dir.rglob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files.")

    for pdf_file in pdf_files:

        source_file = str(pdf_file.relative_to(pdf_dir))
        file_hash = get_file_hash(pdf_file)

        existing = collection.get(
            where={"source_file": source_file},
            include=["metadatas"]
        )

        if existing["metadatas"]:

            old_hash = existing["metadatas"][0]["file_hash"]

            if old_hash == file_hash:
                print(f"Skipping unchanged file: {source_file}")
                continue

            collection.delete(
                where={"source_file": source_file}
            )

            print(f"Updating modified file: {source_file}")

        else:
            print(f"Processing new file: {source_file}")

        try:

            loader = PyPDFLoader(str(pdf_file))
            documents = loader.load()

            for doc in documents:
                doc.metadata["source_file"] = source_file
            
            split_docs = text_splitter.split_documents(documents)

            embedding(split_docs, file_hash, source_file)

            print(f"Stored {len(split_docs)} chunks.")

        except Exception as e:
            print(f"Error processing {source_file}: {e}")

def retrieve(query, top_k=5):
    try:
        result = client.models.embed_content(
            model="gemini-embedding-2",
            contents=query
        )

        query_embedding = result.embeddings[0].values

    except Exception as e:
        print(f"Embedding error: {e}")
        return None

    if collection.count() == 0:
        return None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    return results