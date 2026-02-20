import os
import gradio as gr
import pandas as pd
import joblib

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(dotenv_path="../.env")

# OpenAI API kw<
api_key = os.getenv("OPENAI_API_KEY")
if api_key is None:
    raise ValueError("OPENAI_API_KEY not set in environment!")

client = OpenAI(api_key=api_key)

# load sentiment analysis model (DistilBERT saved locally)
SENTIMENT_MODEL_PATH = "../models/model_sentiment_analysis_distilbert/"

tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_PATH)

sentiment_model = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    return_all_scores=False
)

# label mapping
label_map = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive"
}

def classify_review(text):
    result = sentiment_model(text)[0]
    label = label_map.get(result["label"], result["label"])
    score = result["score"]
    return label, score

# load clustering model (KMeans + Sentence Transformers)
CLUSTER_MODEL_PATH = "../models/model_product_clustering.pkl"

cluster_model = joblib.load(CLUSTER_MODEL_PATH)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def cluster_with_saved_model(categories):
    categories = [c for c in categories if c.strip() != ""]
    X = embedder.encode(categories)
    labels = cluster_model.predict(X)

    return pd.DataFrame({
        "Category": categories,
        "Cluster": labels
    })

# generative AI article (OpenAI gpt‑4o‑mini)
def generate_article(category):
    prompt = f"""
    You are an expert product analyst.

    Write a short, structured recommendation article for the product category: {category}.

    TASKS:
    - Identify the top 3 products in this category (invent realistic examples).
    - Describe key differences between them.
    - List the top complaints users typically have.
    - Identify the worst product in the category and explain why it should be avoided.
    - Write the article in a clear, concise blog style.
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You generate structured product recommendation articles."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=600,
        temperature=0.7
    )

    return response.choices[0].message.content

# Gradio UI
with gr.Blocks(title="NLP Product Review System") as demo:

    gr.Markdown("# 🛒 NLP Product Review System")
    gr.Markdown("Classify reviews • Cluster categories • Generate articles")

    # tab 1 — sentiment classification
    with gr.Tab("1. Review Classification"):
        review_input = gr.Textbox(label="Review text")
        classify_btn = gr.Button("Classify Review")
        sentiment_output = gr.Textbox(label="Sentiment")
        score_output = gr.Number(label="Confidence")

        classify_btn.click(
            classify_review,
            inputs=review_input,
            outputs=[sentiment_output, score_output]
        )

    # tab 2 — product category clustering
    with gr.Tab("2. Category Clustering"):
        categories_input = gr.Textbox(
            label="List categories",
            placeholder="Laptop stand\nEbook reader\nBattery pack"
        )
        cluster_btn = gr.Button("Cluster Categories")
        cluster_output = gr.Dataframe(label="Clustering Results")

        cluster_btn.click(
            lambda text: cluster_with_saved_model(text.split("\n")),
            inputs=categories_input,
            outputs=cluster_output
        )

    # tab 3 — generative article
    with gr.Tab("3. Generative AI Article"):
        category_dropdown = gr.Dropdown(
            label="Select category",
            choices=[
                "Batteries",
                "Smart Home products",
                "E-readers",
                "Accessories"
            ],
            value="Batteries"
        )

        generate_btn = gr.Button("Generate article")
        article_output = gr.Textbox(label="Article generated", lines=20)

        generate_btn.click(
            generate_article,
            inputs=category_dropdown,
            outputs=article_output
        )

demo.launch()