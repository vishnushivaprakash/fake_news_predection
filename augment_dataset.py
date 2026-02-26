import pandas as pd
import os

# Load the existing dataset
df = pd.read_csv('fake_news.csv')

print(f"Original dataset size: {len(df)} rows")

# Create a small dataset of general true facts to help the model generalize
# and not assume that anything lacking complex political vocabulary is FAKE.
true_facts = [
    "The Prime Minister of India is Narendra Modi.",
    "Water is composed of two hydrogen atoms and one oxygen atom.",
    "The Earth revolves around the Sun.",
    "Paris is the capital of France.",
    "The sky appears blue during the day due to Rayleigh scattering.",
    "Mount Everest is the highest mountain on Earth.",
    "William Shakespeare wrote Romeo and Juliet.",
    "The speed of light in a vacuum is approximately 299,792 kilometers per second.",
    "Gravity is the force that attracts two bodies toward each other.",
    "Photosynthesis is the process by which plants convert light energy into chemical energy.",
    "The human body has 206 bones in adulthood.",
    "The currency of Japan is the Yen.",
    "The Great Wall of China is one of the longest human-made structures in the world.",
    "A year usually has 365 days, except for leap years which have 366.",
    "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions.",
    "Oxygen is a chemical element with the symbol O and atomic number 8.",
    "The Moon is Earth's only natural satellite.",
    "Albert Einstein developed the theory of relativity.",
    "Iron is a chemical element with symbol Fe and atomic number 26.",
    "New York City is the most populous city in the United States.",
    "The Nile is widely considered to be the longest river in the world.",
    "Jupiter is the largest planet in the Solar System.",
    "A triangle is a polygon with three edges and three vertices.",
    "Diamond is a solid form of the element carbon.",
    "The Sahara is the largest hot desert in the world.",
    "Python is a high-level, interpreted programming language.",
    "The World War II ended in 1945.",
    "Antarctica is Earth's southernmost continent.",
    "The capital of Australia is Canberra.",
    "An apple a day keeps the doctor away is a common English proverb.",
    "Students receive scholarships from the state government."
]

# Create a DataFrame for these true facts
facts_df = pd.DataFrame({'text': true_facts, 'label': ['REAL'] * len(true_facts)})

# Append the new facts to the existing dataset
new_df = pd.concat([df, facts_df], ignore_index=True)

# Save the augmented dataset
new_df.to_csv('fake_news.csv', index=False)

print(f"Added {len(true_facts)} general true facts to the dataset.")
print(f"New dataset size: {len(new_df)} rows")
