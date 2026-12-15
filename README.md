# NLP-PROJECT 
# E-commerce Product Text Classification

An NLP project that predicts a product's category from its description.

**Live app:** paste your Streamlit link here

## Dataset
[E-commerce Text Classification (Kaggle)](https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification)

- 50,425 records (27,369 after cleaning)
- Classes: Books, Clothing & Accessories, Electronics, Household
- Input column: `text`, target column: `category`

## Method
1. Removed missing and duplicate records
2. Cleaned the text (lowercase, links, symbols, stop words)
3. Converted text to numbers with TF-IDF
4. Trained Naive Bayes, Logistic Regression and SVM

## Results
| Model | Accuracy | F1-score |
|---|---|---|
| Naive Bayes | 93.86% | 93.88% |
| Logistic Regression | 94.88% | 94.81% |
| **SVM (best)** | **95.71%** | **95.65%** |

## Run locally
1. Download the dataset into the project folder (needed only for the notebook)
2. `pip install -r requirements.txt`
3. `streamlit run app.py`

## Author
Eman Fatima
