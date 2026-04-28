from flask import Flask, request, render_template_string
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

app = Flask(__name__)

model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions about restaurant reviews.
Here are some relevant reviews:
{reviews}

Question:
{question}
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Review QA Agent</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; max-width: 760px; }
    label { font-weight: bold; display: block; margin-bottom: 8px; }
    input[type=text] { width: 100%; padding: 10px; font-size: 1rem; }
    button { padding: 10px 16px; margin-top: 10px; }
    .box { background: #f8f8f8; border: 1px solid #ddd; padding: 16px; border-radius: 6px; margin-top: 16px; }
    .result { white-space: pre-wrap; }
  </style>
</head>
<body>
  <h1>Review QA Agent</h1>
  <form method="post">
    <label for="question">Ask a question about restaurant reviews:</label>
    <input id="question" name="question" type="text" value="{{ question|default('') }}" required />
    <button type="submit">Ask</button>
  </form>

  {% if reviews_text %}
  <div class="box">
    <strong>Retrieved reviews:</strong>
    <div class="result">{{ reviews_text }}</div>
  </div>
  {% endif %}

  {% if answer %}
  <div class="box">
    <strong>Agent answer:</strong>
    <div class="result">{{ answer }}</div>
  </div>
  {% endif %}
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""
    reviews_text = ""
    question = ""

    if request.method == "POST":
        question = request.form["question"]
        raw_reviews = retriever.invoke(question)

        if isinstance(raw_reviews, list):
            reviews_text = "\n\n".join(
                getattr(doc, "page_content", str(doc)) for doc in raw_reviews
            )
        else:
            reviews_text = str(raw_reviews)

        result = chain.invoke({"reviews": reviews_text, "question": question})
        if isinstance(result, dict):
            answer = result.get("text") or result.get("output") or str(result)
        else:
            answer = str(result)

    return render_template_string(
        PAGE,
        question=question,
        reviews_text=reviews_text,
        answer=answer,
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
