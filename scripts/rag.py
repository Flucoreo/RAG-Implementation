"""
Implementation of Retrieval Augmented Generation
"""

import os
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_redis import RedisVectorStore
from langchain_community.document_loaders import UnstructuredPDFLoader, DirectoryLoader


load_dotenv()
REDIS_HOST = os.getenv("REDIS_HOST")
REDIS_PORT = os.getenv("REDIS_PORT")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")

# If SSL is enabled on the endpoint, use rediss:// as the URL prefix
REDIS_URL = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}"


def clean_metadata(doc):
    """
    Clean the metadata that UnstructuredPDFLoader outputs
    
    :param doc: given document
    """

    allowed_keys = ["source", "page_number", "category"]
    clean = {}

    for k in allowed_keys:
        if k in doc.metadata:
            clean[k] = str(doc.metadata[k])

    doc.metadata = clean
    return doc


def chuncking():
    """
    Load the PDFs and convert them to chunks
    """

    # load the pdf files
    path = "../docs/"

    loader = DirectoryLoader(
        path,
        glob="**/*.pdf",
        loader_cls=UnstructuredPDFLoader,
        loader_kwargs={
            "mode": "elements",
            "strategy": "auto"
        }
    )

    documents = loader.load()

    # set up the file the text splitter to create chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512, chunk_overlap=20, separators=["\n\n", "\n", ".", " ", ""],
    )

    # create the chunks
    chunks_ = text_splitter.split_documents(documents)

    print("Done preprocessing. Created", len(chunks_))

    chunks_ = [clean_metadata(d) for d in chunks_]
    return chunks_


def embedding():
    """ 
    Intitalize the embedding model
    """

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    # model stored in .cache/hugginface/hub

    print(REDIS_URL)
    return embeddings


def store(embed, text_chunks):
    """ 
    Create a redis vector store
    """

    index_name = "langchain_ex"

    # construct the vector store class from texts and metadata
    rds = RedisVectorStore.from_documents(
        text_chunks,
        embed,
        index_name=index_name,
        redis_url=REDIS_URL,
        metadata_schema=[
            {"name": "source", "type": "text"},
            {"name": "page_number", "type": "numeric"},
            {"name": "category", "type": "tag"},
        ]
    )

    # view the number of documents stored in redis
    print("documents stored -> ", rds._index.client.dbsize())


# def search(embed):
#     """
#     Performing similarity search
#     """

#     r = RedisVectorStore.from_existing_index(
#         embedding=embed,
#         index_name="langchain_ex",
#         redis_url=REDIS_URL,
#     )

#     res = r.similarity_search_with_score(query="", k=4)
#     for doc in res:
#         text, similarity = doc
#         print(text.page_content)


def main():
    """
    Main
    """

    chunks = chuncking()
    em = embedding()
    store(em, chunks)
    # search(em)

if __name__ == "__main__":
    main()
