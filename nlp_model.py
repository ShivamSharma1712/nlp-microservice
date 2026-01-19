# ================================
# Customer Sentiment Analysis (Improved)
# Hybrid NLP + ANN with Negation Handling
# Keras 3 | CRM-ready | Exam-safe
# ================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nltk
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2

import joblib

# -------------------------------
# 1. Setup
# -------------------------------
nltk.download("stopwords")
STOP_WORDS = set(stopwords.words("english"))

DATA_PATH = "amazon_reviews.csv"

# -------------------------------
# 2. Load Dataset
# -------------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("amazon_reviews.csv not found")

df = pd.read_csv(DATA_PATH)
df = df[["Score", "Summary", "Text"]].dropna()
df["review"] = df["Summary"] + " " + df["Text"]

# -------------------------------
# 3. Improved Text Cleaning
# -------------------------------
NEGATIONS = {"not", "no", "never", "hardly", "barely", "n't"}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    tokens = text.split()

    cleaned_tokens = []
    negate = False

    for token in tokens:
        if token in NEGATIONS:
            negate = True
            cleaned_tokens.append("NEGATION")
            continue

        if token in STOP_WORDS:
            continue

        if negate:
            cleaned_tokens.append("NEG_" + token)
            negate = False
        else:
            cleaned_tokens.append(token)

    return " ".join(cleaned_tokens)


df["clean_review"] = df["review"].apply(clean_text)

# -------------------------------
# 4. TF-IDF Vectorization
# -------------------------------
vectorizer = TfidfVectorizer(
    max_features=4000,
    ngram_range=(1, 2),
    min_df=5,
    dtype=np.float32
)

X_sparse = vectorizer.fit_transform(df["clean_review"])
y = df["Score"].astype(float)

# -------------------------------
# 5. Train-Test Split
# -------------------------------
X_train_sp, X_test_sp, y_train, y_test = train_test_split(
    X_sparse, y, test_size=0.2, random_state=42
)

X_train = X_train_sp.toarray()
X_test = X_test_sp.toarray()

# -------------------------------
# 6. Improved ANN Architecture
# -------------------------------
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(256, activation="relu", kernel_regularizer=l2(0.001)),
    Dropout(0.5),
    Dense(128, activation="relu", kernel_regularizer=l2(0.001)),
    Dropout(0.4),
    Dense(64, activation="relu", kernel_regularizer=l2(0.001)),
    Dropout(0.3),
    Dense(1, activation="linear")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0008),
    loss="mse",
    metrics=["mae"]
)

# -------------------------------
# 7. Training
# -------------------------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True
)

model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=25,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

# -------------------------------
# 8. Evaluation
# -------------------------------
y_pred = []
BATCH_SIZE = 512

for i in range(0, X_test_sp.shape[0], BATCH_SIZE):
    batch = X_test_sp[i:i+BATCH_SIZE].toarray()
    preds = model.predict(batch, verbose=0).flatten()
    y_pred.extend(preds)

y_pred = np.array(y_pred)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"MAE : {mae:.3f}")
print(f"RMSE: {rmse:.3f}")

# -------------------------------
# 9. Save Artifacts
# -------------------------------
MODEL_DIR = "sentiment_intensity_model_render"

if os.path.exists(MODEL_DIR):
    import shutil
    shutil.rmtree(MODEL_DIR)

model.save(MODEL_DIR)
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("\nMODEL SAVED SUCCESSFULLY")

# -------------------------------
# 10. Visualization
# -------------------------------
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.3)
plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Sentiment Intensity Regression (Improved)")
plt.savefig("training_scatter.png")
plt.close()

# -------------------------------
# 11. CRM Confidence Mapping (OPTIONAL)
# -------------------------------

def sentiment_label(score):
    if score <= 2.5:
        return "NEGATIVE"
    elif score <= 3.5:
        return "NEUTRAL"
    return "POSITIVE"

print("\nSample Predictions:")
for i in range(5):
    print(sentiment_label(y_pred[i]), "->", df.iloc[i]["review"])
