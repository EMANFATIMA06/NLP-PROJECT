import re
import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text):  # same steps as in the notebook
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    return ' '.join(words)


@st.cache_resource
def load_files():
    return joblib.load('model.pkl'), joblib.load('vectorizer.pkl')


model, vectorizer = load_files()

st.set_page_config(page_title='Product Classifier', page_icon='🛒')
st.title('🛒 E-commerce Product Classifier')
st.write('Enter a product description in English to predict its category: '
         'Books, Clothing & Accessories, Electronics or Household.')

text = st.text_area('Product description', height=150,
                    placeholder='e.g. Wireless bluetooth headphones with long battery life')

if st.button('Predict', type='primary'):
    X = vectorizer.transform([clean_text(text)])
    if X.nnz == 0:
        st.warning('Please enter a longer description with meaningful English words.')
    else:
        probs = model.predict_proba(X)[0]
        best = probs.argmax()
        st.success(f'Predicted category: **{model.classes_[best]}**')
        st.metric('Confidence', f'{probs[best]:.1%}')
        st.subheader('Probability of each class')
        table = pd.DataFrame({'Category': model.classes_, 'Probability': probs})
        st.bar_chart(table, x='Category', y='Probability')
