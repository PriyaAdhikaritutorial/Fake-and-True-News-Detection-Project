# import modules
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

print(fake.head())
print(true.head())

fake["label"] = 0   # FAKE
true["label"] = 1   # TRUE

df = pd.concat([fake, true], axis=0)

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# print(df.head())
import pandas as pd

# Load data
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine
df = pd.concat([fake, true])
df = df.sample(frac=1).reset_index(drop=True)

# Remove missing values
df = df.dropna()


df["content"] = df["title"] + " " + df["text"]

X = df["content"]
y = df["label"]


# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# train the model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# predict
y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
def predict_news(news):
    news_vec = vectorizer.transform([news])
    prediction = model.predict(news_vec)[0]
    
    return "TRUE NEWS" if prediction == 1 else "FAKE NEWS"

# print(predict_news("Trump says Russia probe will be fair, but timeline unclear: NYT"))


import streamlit as st
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# App title
st.title("📰 Fake News Detection App")

st.write("Enter a news article below to check if it is REAL or FAKE.")

# Input box
news_input = st.text_area("Enter News Text Here")

# Predict function
def predict_news(news):
    news_vec = vectorizer.transform([news])
    prediction = model.predict(news_vec)[0]
    return prediction

# Buttonexplorer .
if st.button("Check News"):
    if news_input.strip() == "":
        st.warning("Please enter some news text.")
    else:
        result = predict_news(news_input)

        if result == 1:
            st.success("This is TRUE News")
        else:
            st.error("This is FAKE News")

st.set_page_config(page_title="Fake News Detector", layout="centered")

st.markdown("## AI Fake News Detector")
st.markdown("---")

# Run this once
import pickle

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))


