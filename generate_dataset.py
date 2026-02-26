import pandas as pd
from sklearn.datasets import fetch_20newsgroups
import os

print("Downloading and preparing realistic text dataset...")
# Using sci.space as "REAL" news and talk.politics.misc as "FAKE" news for demonstration
# This gives us thousands of real textual paragraphs to test the model's TF-IDF and Logistic Regression
try:
    categories = ['sci.space', 'talk.politics.misc']
    newsgroups_data = fetch_20newsgroups(subset='all', categories=categories, remove=('headers', 'footers', 'quotes'))
    
    data = []
    for text, target in zip(newsgroups_data.data, newsgroups_data.target):
        # Filter out extremely short texts
        if len(text.strip()) > 50:
            label = 'REAL' if target == 0 else 'FAKE'
            data.append({'text': text, 'label': label})
            
    df = pd.DataFrame(data)
    
    # Save to fake_news.csv
    output_file = 'fake_news.csv'
    df.to_csv(output_file, index=False)
    
    print(f"Successfully generated {output_file}!")
    print(f"Dataset summary: {df.shape[0]} rows.")
    print(df['label'].value_counts())
    print("\nSample Data:")
    print(df.head(2))
    
except Exception as e:
    print(f"Error generating dataset: {e}")
