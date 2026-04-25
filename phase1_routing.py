from sentence_transformers import SentenceTransformer
import chromadb


model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()


personas = [
    "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns.",

    "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature.",

    "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI.",
]

bots = [
    "Bot A",
    "Bot B",
    "Bot C",
]


embeddings = model.encode(personas).tolist()


persona_vectors = client.create_collection(
    name="personas",
    metadata={"hnsw:space": "cosine"}
)

persona_vectors.add(
    embeddings=embeddings,
    documents=personas,
    ids=bots
)



def route_post_to_bots(post_content: str, threshold: float = 0.85):
    post_embedding = model.encode(post_content).tolist()

    results = persona_vectors.query(
        query_embeddings=[post_embedding],
        n_results=3
    )

    matched_bots = []

    for i in range(len(results['distances'][0])):
        distance = results['distances'][0][i]
        bot_id = results['ids'][0][i]
        similarity = 1 - distance

        print(f"{bot_id} -> similarity: {round(similarity, 3)}")

        if similarity >= threshold:
            matched_bots.append(bot_id)

    return matched_bots



if __name__ == "__main__":
    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin is going to the moon, interest rates are dropping",
        "Big tech is mining your data while pretending to care about privacy",
    ]

    for post in test_posts:
        print(f"\nPost: {post}")
        matched = route_post_to_bots(post, threshold=0.25)
        print(f"Matched bots: {matched}")