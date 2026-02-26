import pandas as pd
import urllib.request
import os

url = "https://raw.githubusercontent.com/joolsa/fake_news_tracker/master/data/fake_or_real_news.csv"
output_file = "fake_news.csv"

print(f"Downloading dataset from {url}...")
try:
    urllib.request.urlretrieve(url, output_file)
    print("Download complete!")
    
    # Load and check the data
    df = pd.read_csv(output_file)
    print(f"Dataset summary: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns present: {df.columns.tolist()}")
    
    # We only need 'text' and 'label' columns, so let's verify they exist
    if 'text' in df.columns and 'label' in df.columns:
        print("Success: Dataset is ready for use with the model.")
        print("\nSample Data:")
        print(df[['text', 'label']].head(2))
    else:
        print("Warning: Expected columns 'text' and 'label' not found.")
        
except Exception as e:
    print(f"Failed to download or read dataset: {e}")
