"""
Creating a dataset of test questions for our RAG system, 
based on given PDFs of Context data
"""

from ragas.testset import TestsetGenerator
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import UnstructuredPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel
# from langchain_community.document_loaders import PyPDFLoader

class Output(BaseModel):
    summary: str

def main():
    """
    Load pdfs and create questions from them
    """

    path = "../docs/"

    print("loading pdfs...")
    loader = DirectoryLoader(
        path,
        glob="**/*.pdf",
        loader_cls=UnstructuredPDFLoader
        # loader_cls=PyPDFLoader
    )
    # ^ PyPDFLoader as a faster, yet less accurate alternative

    docs = loader.load()
    print("Completed loading pdfs")


    generator_llm = ChatOpenAI (
        model="local-model",
        openai_api_key="dummy-key",
        openai_api_base="http://localhost:1234/v1",
        temperature=0.7,
    )
    # generator_llm = generator_llm.with_structured_output(Output)


    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
    generator = TestsetGenerator.from_langchain(llm = generator_llm, embedding_model = embeddings)
    testset = generator.generate_with_langchain_docs(docs, testset_size=20)

    df = testset.to_pandas()
    df.head()
    name = 'test_questions.csv'
    df.to_csv(name)
    print("Saved Questions to csv {name} !")


if __name__ == "__main__":
    main()
