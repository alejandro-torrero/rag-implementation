import os
from operator import itemgetter

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()


print("Initializing components")

embeddings = OllamaEmbeddings(model="qwen3-embedding:4b", dimensions=1536)

llm = ChatOllama(model="qwen3:1.7B", temperature=0)

vectorstore = PineconeVectorStore(
    index_name=os.environ["INDEX_NAME"],
    embedding=embeddings,
)

retriever = vectorstore.as_retriever(search_kwards={"k": 3})

prompt_template = ChatPromptTemplate.from_template("""
    Answer the question based only on the following context:
    
    {context}
    
    Question: {question}
    
    Provide a detailed answer:
    """)


def format_docs(docs):
    """Format recieved documents into a single string"""

    return "\n\n".join(doc.page_content for doc in docs)


def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL
    Manually retrieves the documents, fromats them and generate a response
    """

    # Step 1. Retrieve relevant documents
    documents = retriever.invoke(query)

    # Step 2. Format docs

    context = format_docs(documents)

    # Step3. Format the prompt with contexts and questions

    messages = prompt_template.format(context=context, question=query)

    response = llm.invoke(messages)

    return response.content


def create_retrieval_chain_lcel():
    """Create a retrieval chain using LCEL (Lancgchain expression langauge)
    Returns a chain that can be invoked with {"question": "...}
    """

    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return retrieval_chain


if __name__ == "__main__":
    print("Retrieving...")

    query = "What is pinecone in machine learning?"

    print("=" * 30)
    print("Raw invocation")
    print("=" * 30)

    result_raw = llm.invoke([HumanMessage(content=query)])

    print("Result: \n")
    print(result_raw.content)

    print("=" * 30)
    print("LLM without LCEL")
    print("=" * 30)

    print(retrieval_chain_without_lcel(query))

    print("=" * 30)
    print("LLM with LCEL")
    print("=" * 30)
    
    chain = create_retrieval_chain_lcel()
    
    result = chain.invoke({"question": query})
    
    print("Result with lcel: \n")
    print(result)
