
import pandas as pd

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer
)

from sklearn.metrics.pairwise import cosine_similarity


documents = [
    "Python Python SQL",
    "Python Excel SQL",
    "Finance Excel"
]


# 1. Bag of Words

count_vectorizer = CountVectorizer()

bow_matrix = count_vectorizer.fit_transform(
    documents
)

bow_df = pd.DataFrame(
    bow_matrix.toarray(),
    columns=count_vectorizer.get_feature_names_out(),
    index=["Resume", "Job 1", "Job 2"]
)

print("\n1. Bag of Words Matrix")

print(bow_df)


# 2. TF-IDF

tfidf_vectorizer = TfidfVectorizer()

tfidf_matrix = tfidf_vectorizer.fit_transform(
    documents
)

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf_vectorizer.get_feature_names_out(),
    index=["Resume", "Job 1", "Job 2"]
)

print("\n2. TF-IDF Matrix")

print(tfidf_df.round(3))


# 3. IDF values

idf_df = pd.DataFrame({
    "word":
        tfidf_vectorizer.get_feature_names_out(),

    "idf":
        tfidf_vectorizer.idf_
})

print("\n3. IDF Values")

print(idf_df.round(3))


# 4. Cosine similarity

similarities = cosine_similarity(
    tfidf_matrix[0:1],
    tfidf_matrix[1:]
)

print("\n4. Cosine Similarity")

print(
    "Resume vs Job 1:",
    round(similarities[0][0], 4)
)

print(
    "Resume vs Job 2:",
    round(similarities[0][1], 4)
)
