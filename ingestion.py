import os

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

if __name__ == "__main__":
    print("Ingesting...")

    loader = UnstructuredLoader(
        file_path=["./mediumblog1.txt"],
        chunking_strategy="basic",
        max_characters=1000000,
    )

    document = loader.load()

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)

    texts = text_splitter.split_documents(document)

    print(f"Created {len(texts)} chunks")

    embeddings = OllamaEmbeddings(model="qwen3-embedding:4b", dimensions=1536)

    print("Ingesting...")

    PineconeVectorStore.from_documents(
        texts, embeddings, index_name=os.environ["INDEX_NAME"]
    )

    print("finish")
