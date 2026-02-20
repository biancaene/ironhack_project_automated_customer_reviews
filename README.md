**IronHack AI Engineering Bootcamp – January 2026**  

# Project | Business Case: Automated Customer Reviews

[Project in GitHub](https://github.com/biancaene/ironhack_project_automated_customer_reviews.git)

---

## Project Goal

This project aims to develop a product review system powered by **Natural Language Processing (NLP)** models that aggregate customer feedback from different sources. The key tasks include classifying reviews, clustering product categories, and using **generative AI** to summarize reviews into recommendation articles.

---

## Project Overview

- **Part 1: Review Classification**
  - The selected model to perform sentiment analysis of the reviews is a DistilBERT model (PyTorch).  
- **Part 2: Product Category Clustering**
  - The selected model to perform clustering of the product is the Sentence Tranformers (embeddings) + KMeans.  
- **Part 3: Review Summarization Using Generative AI**
  - The generation of articles was done with the OpenAI model: "gpt-4o-mini". 

- **The dataset:**
  - The Amazon reviews available in Kaggle has been used (https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products).
  - The 2 .csv files have been merged to have more data to train the models.
  - The datasets contain product names, reviews, title, rating, product categories. Many of the available columns have been used to train the models. 
  - For data preprocessing, duplicated rows have been deleted.
  - These datasets are not balanced. More info in the presentation.
  - These datasets is used for training and validating the model (80% / 20%). 

- **Evaluation**
  - **Part 1: Review Classification**: perfomance metrics, like precision, Recall, F1-score, were verified to improve the model.
  - **Part 2: Product Category Clustering**: silhouette score for KMeans was used to define the most suitable number of categories to be used.
  - **Part 3: Review Summarization Using Generative AI**: human verification for the quality of the generated articles.
  
- **Reporting**
  - Presentation to exhibit results, methodology and findings.

---

## Project Results

- **Saved Models**
  - The sentiment analysis trained model is stored for future usage.

- **.CSV Files**
  - There is an output .csv file after each part of the project.

---

## Project Content

### Description of Content Structure

- **notebooks/**
  - `model_sentiment_analysis_distilbert`: notebook that is performing sentiment analysing using DistilBERT model (PyTorch).
  - `model_clustering_kmeans`: notebook that is performing clustering of product categories using Sentence Tranformers (embeddings) + KMeans. 
  -  `model_review_summarization` notebook that is generating articles for each product category.

- **data/raw/**
  - The folder were the datasets are stored.

- **data/processed/**
  - The folder were the generated .csv files are stored.

- **models/**
  - The place were the already trained models are stored.

- **presentation/**
  - `presentation.pptx`: presentation to exhibit results, methodology, and findings.

- **requirements/**
  - The `requirements.txt` file can be used to install the environment needed to run the notebooks  
  - It is recommended to use a **virtual environment**.

---

## Environment Setup

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
