
from pathlib import Path
from test_embedding import create_embedding
from similarity import cosine_similarity

def load_documents():
    documents = {}
    base_path = Path(__file__).resolve().parent
    folders = [
        "Document",
        "notes",
        "questionpapers",
        "teacherdocument"
    ]

    for folder_name in folders:
        folder = base_path / folder_name
        if folder.exists():
            for file in folder.rglob("*.txt"):
                filename = str(file.relative_to(base_path))
                content = file.read_text(encoding="utf-8")
                documents[filename] = content

    return documents


def create_chunks(documents, chunk_size=500, overlap=80):
    chunks = {}

    for filename, content in documents.items():
        start = 0
        chunk_number = 1

        while start < len(content):
            end = start + chunk_size
            text = content[start:end]

            chunk_id = f"{filename}_chunk_{chunk_number}"

            chunks[chunk_id] = {
                "filename": filename,
                "text": text
            }

            start += chunk_size - overlap
            chunk_number += 1

    return chunks


def retrieve(
    question,
    chunks,
    chunks_embeddings,
    allowed_folders=None,
    top_k=4
):
    question_embedding = create_embedding(question)
    results = []

    for chunk_id, chunk in chunks.items():
        filename = chunk["filename"]

        if allowed_folders is not None:
            folder_name = Path(
                filename.replace("\\", "/")
            ).parts[0].casefold()

            allowed = [name.casefold() for name in allowed_folders]

            if folder_name not in allowed:
                continue

        document_embedding = chunks_embeddings[chunk_id]

        semantic_score = cosine_similarity(
            question_embedding,
            document_embedding
        )

        query_words = set(question.lower().split())

        document_text = (
            filename + " " + chunk["text"]
        ).lower()

        matched_words = sum(
            1 for word in query_words
            if word in document_text
        )

        lexical_score = (
            matched_words / len(query_words)
            if query_words else 0
        )

        final_score = (
            0.85 * semantic_score +
            0.15 * lexical_score
        )

        results.append((
            final_score,
            filename,
            chunk["text"]
        ))

    results.sort(
        key=lambda item: item[0],
        reverse=True
    )

    selected_documents = results[:top_k]

    if not selected_documents:
        return ""

    context = ""

    for score, filename, content in selected_documents:
        context += f"\nDocument: {filename}\n"
        context += f"Content: {content}\n"

    return context
