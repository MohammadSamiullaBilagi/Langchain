import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from operator import itemgetter

load_dotenv()

print("Initializing.....")

embeddings=OpenAIEmbeddings()
llm=ChatOpenAI(model="gpt-4o-mini")

vectorstore=PineconeVectorStore(index_name=os.environ['INDEX_NAME'],embedding=embeddings)

retriever=vectorstore.as_retriever(search_kwargs={"k":3})

prompt_template=ChatPromptTemplate.from_template(
    """  
    Answer question based only on following context:

    {context}

    Question:{question}

    Provide detailed answer:     
    """
)
 

def format_docs(docs):
    """Format retrieved documents into a single string"""
    return "\n\n".join(doc.page_content for doc in docs)

def retrieval_chain_withou_lcel(query:str):
    # step 1: retrieve relevant docs
    docs=retriever.invoke(query)

    # format documents into context string
    context=format_docs(docs)

    #format prompt with context and question
    messages=prompt_template.format_messages(context=context,question=query)

    response=llm.invoke(messages)

    return response.content

def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL, returns a chain that can be invoked with {"question":"..."}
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

if __name__=="__main__":
    print("Retrieving...")

    query="What is vectordb in machine learning?"


    # print("\n"+"="*70)
    # print("IMPLEMENTATION 1: Without LCEL")
    # print("="*70)
    # result_without_lcel=retrieval_chain_withou_lcel(query=query)
    # print("\nAnswer:")
    # print(result_without_lcel)


    chain_with_lcel=create_retrieval_chain_with_lcel()
    result_with_lcel=chain_with_lcel.invoke({'question':query})
    print("\nAnswer")
    print(result_with_lcel)