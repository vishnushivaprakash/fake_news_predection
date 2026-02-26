import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score
import nltk
from nltk.corpus import stopwords
import os
import joblib

# Download NLTK stopwords word list (run once)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# 1. Load the dataset
# Replace 'fake_news.csv' with your actual dataset file path
DATASET_PATH = 'fake_news.csv'

def load_data(filepath):
    if os.path.exists(filepath):
        # Load from CSV if it exists
        # Assuming the CSV has columns 'text' and 'label'
        df = pd.read_csv(filepath)
        print(f"Loaded dataset from {filepath}")
    else:
        # Dummy data for demonstration purposes if CSV is not found
        print(f"CSV file '{filepath}' not found. Using a dummy dataset for demonstration.")
        data = {
            'text': [
                "This is a fake news article about aliens visiting Earth.",
                "The government has announced a new tax reform policy today.",
                "Breaking: Scientists claim the moon is made of green cheese!",
                "Stock markets closed higher this afternoon due to tech gains.",
                "Drinking water with lemon cures all known diseases instantly.",
                "A new species of frog was discovered in the Amazon rainforest."
            ],
            'label': ["FAKE", "REAL", "FAKE", "REAL", "FAKE", "REAL"]
        }
        df = pd.DataFrame(data)
    return df

# 2. Preprocess the text
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
        
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = "".join([char for char in text if char not in string.punctuation])
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = text.split()
    text = " ".join([word for word in words if word not in stop_words])
    
    return text

# Main script execution
if __name__ == "__main__":
    df = load_data(DATASET_PATH)

    # Apply preprocessing to the text column
    print("Preprocessing text...")
    df['clean_text'] = df['text'].apply(preprocess_text)

    # 3. Convert text into features using TF-IDF
    print("Extracting features with TF-IDF...")
    vectorizer = TfidfVectorizer(max_df=0.7)
    X = vectorizer.fit_transform(df['clean_text'])
    y = df['label']

    # 4 & 5. Split data into train and test and train a PassiveAggressiveClassifier model
    print("Splitting data and training PassiveAggressiveClassifier model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = PassiveAggressiveClassifier(max_iter=50)
    model.fit(X_train, y_train)

    # 6. Print accuracy score
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

    # SAVE THE MODEL AND VECTORIZER FOR THE FLASK APP
    print("Saving model and vectorizer to disk...")
    joblib.dump(model, 'fake_news_model.pkl')
    joblib.dump(vectorizer, 'fake_news_vectorizer.pkl')
    print("Successfully saved!")

    # 7. Create a simple prediction function
    def predict_news(text):
        """
        Takes a string of news text and returns 'FAKE' or 'REAL'.
        """
        # Preprocess the input text
        clean_text = preprocess_text(text)
        
        # Transform the text using the trained TF-IDF vectorizer
        features = vectorizer.transform([clean_text])
        
        # Predict the label using the trained model
        prediction = model.predict(features)[0]
        
        return prediction

    # Test the prediction function interactively
    print("\n--- Interactive Content Authenticity Analyzer ---")
    print("Type 'quit' or 'exit' at any time to stop.")
    
    while True:
        user_input = input("\nPaste a headline or article here: ")
        
        if user_input.lower() in ['quit', 'exit']:
            print("Exiting...")
            break
            
        if not user_input.strip():
            print("Please enter some text.")
            continue
            
        prediction = predict_news(user_input)
        print(f"-> Model Prediction: {prediction}")
