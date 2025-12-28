"""
Using the vectors stored in the Vector Database as context for LLM queries
"""

import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_redis import RedisVectorStore
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


os.environ["TOKENIZERS_PARALLELISM"] = "false" # fix to weird hugging face warning
load_dotenv()
REDIS_HOST = os.getenv("REDIS_HOST")
REDIS_PORT = os.getenv("REDIS_PORT")
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD")
REDIS_URL = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}"


# instantiate a connection to a local llm
llm = ChatOpenAI (
    model="local-model",
    openai_api_key="dummy-key",
    openai_api_base="http://localhost:1234/v1",
    temperature=0.7,
)

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

rds = RedisVectorStore.from_existing_index(
    embedding=embeddings,
    index_name="langchain_ex",
    redis_url=REDIS_URL,
)


def chat_with_llm(prompt: str):
    """
    Chat with the local llm

    :param q: given user query
    """

    response = llm.invoke(prompt)
    print(response.content)


def view_vector_results(q: str):
    """
    View the top K (5) vector results from a query

    :param q: given user query
    """

    res = rds.similarity_search_with_score(
            query=q,
            k=4
        )

    for doc in res:
        text, similarity = doc
        print(text.page_content)
        print("")


def format_docs(docs):
    """
    Format the docs in a way langchain can use
    
    :param docs: given docs
    """

    return "\n\n".join(doc.page_content for doc in docs)


def llm_with_rag(q: str):
    """
    The chain that connects feeds the retrieved context to the LLM

    :param q: given user query
    """

    prompt_template = """
        You are a helpful assistant who is good at analyzing source information and answering questions.
        Use the following pieces of context to answer the user question at the end. 
        If you don't know the answer, say that you don't know, don't try to make up an answer.
        Use three sentences maximum and keep the answer concise.

        Context:
        ---------
        {context}
        ---------
        Question:
        {question}
        Answer:
    """

    prompt = ChatPromptTemplate.from_template(prompt_template)

    rag_chain = (
        {
            "context": rds.as_retriever() | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    query = q
    ans = rag_chain.invoke(query)

    print("\n---------- LLM RESPONSE ----------")
    print(ans)

    retriever = rds.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(query)

    print("\n---------- TOP-K CONTEXT CHUNKS ----------")
    for i, d in enumerate(docs, 1):
        print(f"\n--- Chunk {i} ---")
        print(d.page_content)
        print("Metadata:", d.metadata)


def main():
    """
    Docstring for main
    """
    # chat_with_llm("Explain what LangChain is in one sentence.")
    # view_vector_results(q="")

    # pass in a question and get an augmented response from vector db
    question = input("Question: ")
    llm_with_rag(q=question)


if __name__ == "__main__":
    main()
