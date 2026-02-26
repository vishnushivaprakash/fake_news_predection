import pandas as pd
import requests
import io

print("Fetching genuine Fake vs Real news dataset...")
# Using a publicly accessible raw CSV from a GitHub repository containing the classic Fake News dataset
url = "https://raw.githubusercontent.com/joolsa/fake_news_tracker/master/data/fake_or_real_news.csv"

try:
    response = requests.get(url)
    response.raise_for_status()  # Check if the request was successful
    
    # Read the CSV data from the response content
    df = pd.read_csv(io.StringIO(response.text))
    
    # The dataset usually has ['Unnamed: 0', 'title', 'text', 'label']
    # We rename 'label' if it exists, otherwise we'll check columns
    print(f"Original columns: {df.columns.tolist()}")
    
    # Ensure we only keep 'text' and 'label' to match our model's expectations
    if 'text' in df.columns and 'label' in df.columns:
        df = df[['text', 'label']]
        
        # Save to our expected filename
        output_file = 'fake_news.csv'
        df.to_csv(output_file, index=False)
        
        print(f"Successfully downloaded and formatted {output_file}!")
        print(f"Dataset summary: {df.shape[0]} rows.")
        print(df['label'].value_counts())
        print("\nSample Data:")
        print(df.head(2))
    else:
        print("Error: The downloaded dataset does not contain 'text' and 'label' columns.")

except Exception as e:
    print(f"Error fetching dataset: {e}")
