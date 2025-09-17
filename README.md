# Spam SMS Detector

## Overview
This project is a **Spam SMS Detector** built in Python. It classifies SMS messages as either **spam** or **ham** (normal message) using machine learning and natural language processing techniques. The goal is to provide a tool for filtering unwanted SMS messages effectively.

---

## Features
- Visualizes the dataset (spam vs ham distribution, word count, numbers, currency symbols).  
- Handles class imbalance using oversampling.  
- Extracts text-based features and preprocesses messages:
  - Removes special characters and punctuation  
  - Converts text to lowercase  
  - Removes stopwords  
  - Lemmatization  
- Uses **TF-IDF vectorization** for converting text into numeric features.  
- Trains multiple classifiers:
  - **Naive Bayes**  
  - **Decision Tree**  
  - **Random Forest**  
  - **Voting Classifier** combining Naive Bayes and Decision Tree  
- Provides a **prediction function** for new SMS messages.

---

## Folder Structure
