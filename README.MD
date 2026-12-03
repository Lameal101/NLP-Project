# RAG Pipeline

## Installation & Setup

### 1. Install Dependencies

Install all required dependencies:

    pip install -r requirements.txt

### 2. Add PDF Documents

Place all PDF documents you want to process inside the `RAG/data/` directory.

### 3. Initialize the RAG Pipeline

Execute the following command to create a new vector database and generate embeddings from the PDF documents:

    RAG.process_full()

### Processing Workflow

Running `RAG.process_full()` will:

1. Read PDF documents from `RAG/data/`.
2. Extract text from the PDF documents.
3. Split the extracted text into chunks.
4. Generate embeddings for each chunk.
5. Create a new ChromaDB vector database.
6. Store the embeddings for future retrieval.

**Note:** Run `RAG.process_full()` whenever you want to create a fresh vector database using the available PDF documents.