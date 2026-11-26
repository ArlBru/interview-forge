# LangChain's core idea: everything is a Runnable, composed with | (LCEL)
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

docs = {"seepage": "Clause 4.2(b): gradual seepage excluded unless notified within 14 days.",
        "excess": "Clause 6.1: standard excess £350."}
retriever = RunnableLambda(lambda q: [v for k, v in docs.items() if k in q.lower()])  # swap: vector store retriever

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context and cite the clause. Context:\n{context}"),
    ("human", "{question}")])
llm = FakeListChatModel(responses=["Excluded unless notified within 14 days [Clause 4.2(b)]."])  # swap: ChatOpenAI, ChatAnthropic...

chain = (RunnableParallel(context=retriever | RunnableLambda("\n".join), question=RunnablePassthrough())
         | prompt | llm | StrOutputParser())

print(chain.invoke("Is seepage covered?"))
print(type(chain).__name__, "->", [type(s).__name__ for s in chain.steps])
# The same chain also supports .batch([...]), .stream(...), and async .ainvoke(...) for free.
