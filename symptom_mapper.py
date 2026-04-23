import pandas as pd
import os
import difflib

# LOAD CSV
base_dir = os.path.dirname(__file__)
file_path = os.path.join(base_dir, "data", "advanced_symptoms_dataset.csv")

df = pd.read_csv(file_path)

# 🔥 FIX COLUMN NAMES
df.columns = ["disease", "symptoms", "description", "precautions", "remedies"]

# CLEAN
df["symptoms"] = df["symptoms"].astype(str).str.lower()

# ---------------- BUILD SYMPTOMS LIST ----------------
SYMPTOMS_LIST = set()

for symptoms in df["symptoms"]:
    for s in symptoms.split(","):
        s = s.strip()
        if s:
            SYMPTOMS_LIST.add(s)

SYMPTOMS_LIST = list(SYMPTOMS_LIST)

# ---------------- CLEAN INPUT ----------------
def clean_input(text):
    return text.lower()

# ---------------- FUZZY MATCH ----------------
def fuzzy_match(word):
    match = difflib.get_close_matches(word, SYMPTOMS_LIST, n=1, cutoff=0.7)
    return match[0] if match else None

# ---------------- EXTRACT ----------------
def extract_symptoms(user_input):
    user_input = clean_input(user_input)

    user_input = user_input.replace(",", " ")
    words = user_input.split()

    found = set()

    # direct match
    for symptom in SYMPTOMS_LIST:
        if symptom in user_input:
            found.add(symptom)

    # fuzzy match
    for word in words:
        match = fuzzy_match(word)
        if match:
            found.add(match)

    print("DEBUG FOUND:", found)

    return list(found)