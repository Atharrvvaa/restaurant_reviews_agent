from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever
model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions about restaurant reviews.
Here are some relevant reviews : {reviews}
Here is the question to answer: {question}

"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    question = input("Enter your question about reviews (or 'q' to quit): ")
    if question.lower() == 'q':
        break

    reviews = retriever.invoke(question)
    print("reviews:", reviews)
    result =chain.invoke({"reviews": reviews, "question": question})
    print(result)

#response = model(prompt.format(Rep=[], question="What is the cost of pen"))

