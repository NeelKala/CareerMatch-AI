
import sys

from semantic_matcher import (
    local_embeddings,
    hosted_embedding,
    EmbeddingError
)

from text_matcher import cosine_similarity


sentences = [

    "I develop software applications.",

    "I build computer programs.",

    "I analyze financial statements.",

    "I enjoy cooking food."
]


backend = (
    sys.argv[1] if len(sys.argv) > 1
    else "local"
)


try:

    if backend == "local":

        embeddings = local_embeddings(sentences)

    elif backend == "hosted":

        embeddings = [
            hosted_embedding(
                "task: sentence similarity | query: "
                + sentence
            )
            for sentence in sentences
        ]

    else:

        raise ValueError("Unknown backend.")


    print("Number of sentences:", len(sentences))

    print(
        "Embedding dimensions:",
        len(embeddings[0])
    )

    print("\nFirst 10 embedding values:")

    print(embeddings[0][:10])


    print("\nSemantic Similarity Results")

    for i in range(1, len(sentences)):

        similarity = cosine_similarity(
            embeddings[0],
            embeddings[i]
        )

        print("-" * 45)

        print("Sentence A:", sentences[0])

        print("Sentence B:", sentences[i])

        print(f"Similarity: {similarity:.4f}")


except EmbeddingError as error:

    print("Error:", error)

    print(
        "Try the other embedding backend "
        "if it is available."
    )
