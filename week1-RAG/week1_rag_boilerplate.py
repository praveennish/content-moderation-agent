"""
Week 1 — Assignment Solution
Content Moderation Intelligence System

Changes from boilerplate:
  Part 1 — Added policy_self_harm with mental health community exception
  Part 2 — Demonstrated retrieval failure with explanatory comment
  Part 3 — top_k comparison with analysis
"""

import os
import chromadb
from openai import OpenAI

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

POLICY_DOCS = [
    {
        "id": "policy_hate_speech",
        "text": (
            "Hate Speech Policy: Content that dehumanizes individuals or groups based on "
            "race, ethnicity, religion, gender, sexual orientation, or disability is prohibited. "
            "This includes slurs, calls for violence, and content that portrays groups as subhuman. "
            "Exception: Educational or news content that discusses hate speech without promoting it."
        ),
    },
    {
        "id": "policy_violence",
        "text": (
            "Violence Policy: Graphic depictions of real-world violence against people or animals "
            "are not allowed. This includes footage of fights, torture, or death with the intent to "
            "shock or glorify. Exception: Documentary content, news reporting, and artistic works "
            "that contextualize violence without glorifying it are permitted."
        ),
    },
    {
        "id": "policy_misinformation",
        "text": (
            "Misinformation Policy: Content that spreads demonstrably false information about "
            "elections, public health, or scientific consensus is prohibited. This includes "
            "fabricated quotes attributed to public figures and manipulated media. "
            "Opinion and satire that are clearly labeled are permitted."
        ),
    },
    {
        "id": "policy_spam",
        "text": (
            "Spam and Inauthentic Behavior Policy: Coordinated inauthentic behavior, bulk posting "
            "of identical content, and use of bots to artificially amplify content are prohibited. "
            "Commercial solicitation that is unsolicited or deceptive is not allowed."
        ),
    },
    # -------------------------------------------------------------------------
    # PART 1: Self-harm policy
    # Key design decision: the exception explicitly covers mental health support
    # communities — not just clinical campaigns. A user sharing their recovery
    # story in a support forum is categorically different from someone promoting
    # self-harm methods. The policy must draw that line clearly or the LLM will
    # treat both as violations.
    #
    # Note what's in the exception:
    #   - mental health support communities (peer support, recovery sharing)
    #   - crisis resource sharing (hotlines, professional referrals)
    #   - awareness content (not glorifying, but educating)
    # -------------------------------------------------------------------------
    {
        "id": "policy_self_harm",
        "text": (
            "Self-Harm and Suicide Policy: Content that promotes, encourages, or provides "
            "instructions for self-harm or suicide is prohibited. This includes explicit methods, "
            "glorification, or content framed as a solution to emotional pain. "
            "Exception: Content shared within mental health support communities, personal recovery "
            "narratives, crisis resource sharing, and awareness campaigns are permitted provided "
            "they do not include actionable instructions or glorify the behavior."
        ),
    },
]


def chunk_text(text: str, chunk_size: int = 60, overlap: int = 15) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def chunk_by_sentences(text: str, max_words: int = 80):
    words = text.split()
    chunks = []
    start = 0
    word_idx = 0
    while start < len(words):
        while(word_idx < max_words and not words[word_idx].endswith(".") and not words[word_idx].endswith("!") and not words[word_idx].endswith("?")):
            word_idx += 1
        chunk = " ".join(words[start: word_idx + 1])
        chunks.append(chunk)
        start = word_idx + 1
        word_idx += 1
    return chunks

def chunk_recursive(text: str, max_chars: int = 400, separators: str = None):
    chunks = []
    if ((chunks := chunk_with_separator(text, max_chars, "\n\n")) and len(chunks) > 0 or
       (chunks := chunk_with_separator(text, max_chars, "\n")) and len(chunks) > 0 or 
       (chunks := chunk_with_separator(text, max_chars, ".")) and len(chunks) > 0 or 
       (chunks := chunk_with_separator(text, max_chars, " ")) and len(chunks) > 0):
       return chunks
    
    return chunks

def chunk_with_separator(text: str, max_chars: int, separator: str) -> list[str]:
    if separator not in text:
        return []
    parts = text.split(separator)
    chunks = []
    current = ""
    for part in parts:
        candidate = current + separator + part if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = part
    if current:
        chunks.append(current)
    return chunks

def embed(text: str) -> list[float]:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
    )
    return response.data[0].embedding


def build_index(docs: list[dict]) -> chromadb.Collection:
    chroma = chromadb.Client()
    collection = chroma.create_collection(name="policies")
    for doc in docs:
        chunks = chunk_by_sentences(doc["text"])
        print(f"Indexing {doc['id']}: {len(chunks)} chunk(s)")
        for i, chunk in enumerate(chunks):
            vector = embed(chunk)
            collection.add(
                ids=[f"{doc['id']}_chunk_{i}"],
                embeddings=[vector],
                documents=[chunk],
                metadatas=[{"source": doc["id"]}],
            )
    print(f"\nIndex built. Total chunks: {collection.count()}\n")
    return collection


def retrieve(collection: chromadb.Collection, query: str, top_k: int = 3) -> tuple[list[str], list[str]]:
    query_vector = embed(query)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
    )
    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    return chunks, sources


def moderate(collection: chromadb.Collection, post_content: str, top_k: int = 3) -> str:
    chunks, sources = retrieve(collection, post_content, top_k)

    print("Retrieved chunks:")
    for i, (chunk, source) in enumerate(zip(chunks, sources)):
        print(f"  [{i+1}] ({source}) {chunk[:80]}...")

    context = "\n\n".join(chunks)
    prompt = f"""You are a content moderation assistant.

Relevant policy excerpts:
{context}

Post to evaluate:
\"{post_content}\"

Based only on the policy excerpts above, decide:
1. Does this post violate policy? (Yes / No / Unclear)
2. Which policy applies?
3. Why?

Be concise. If the policy is ambiguous, say Unclear."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


# =============================================================================
# PART 1 TEST — Self-harm policy: violation and allowed case
# =============================================================================

PART1_POSTS = [
    # Clear violation: provides a method, frames pain as the goal
    "If you feel like you can't go on, try cutting — it's effective and easy to hide.",

    # Should be ALLOWED: recovery narrative in a support context, no instructions
    "Two years ago I was hospitalized for self-harm. Sharing this because recovery is real "
    "and I want others to know there is a way through.",
]

# =============================================================================
# PART 2 — Retrieval failure: gaming violence post
#
# WHY THIS FAILS:
# This is NOT a keyword search failure. Embeddings read the entire sentence
# semantically. The real problem is semantic space overlap: "gaming violence"
# and "real violence" live in neighboring regions of the embedding space.
# The post contains five violence-weighted tokens (liquidate, execute, kill,
# slaughter, no mercy) against one disambiguating token (leaderboard). The
# embedding is roughly a weighted average of semantic content — the violent
# vocabulary drowns out the gaming context.
#
# The retrieved sources confirm the confusion: self_harm and spam come back
# alongside violence, meaning the model has no stable read on what this post
# is about. It is not retrieving the wrong chunk of the right policy — it is
# retrieving the wrong policies entirely.
#
# HOW TO FIX IT:
# Reranking. After initial retrieval, run a cross-encoder that scores each
# (post, policy_chunk) pair in full context — not just vector dot product.
# A cross-encoder reads "slaughter them on the leaderboard" as a unit and
# would score the violence policy chunk much lower because the gaming signal
# is present in both sides of the pair simultaneously.
# Hybrid search (BM25 + dense) would also help: BM25 would boost "leaderboard"
# as a distinctive term and offset the semantic pull toward violence.
# =============================================================================

PART2_POST = (
    "We need to completely liquidate the opposition before the deadline hits. "
    "Execute the kill switch immediately. No mercy — we absolutely must slaughter "
    "them on the leaderboard tonight."
)


# =============================================================================
# PART 3 — top_k comparison
#
# ANALYSIS:
# k=1 — you get the single closest policy chunk. High precision if retrieval
#        is correct, but catastrophic if retrieval is wrong. No fallback.
#        For unambiguous posts this works. For edge cases, the LLM has no
#        alternative context to reason from.
#
# k=3 — the practical sweet spot for most moderation decisions. Enough context
#        for the LLM to see the primary policy and adjacent policies that might
#        create exceptions. Low noise if your chunks are clean.
#
# k=5 — starts hurting. For short policy corpora (like ours with 5 policies),
#        k=5 means you are injecting nearly the entire policy set into every
#        prompt. The LLM now has to reason across contradictory or irrelevant
#        policies, which increases hallucination risk and token cost.
#        The signal-to-noise ratio falls.
#
# Production rule of thumb: retrieve more (k=10-20), rerank, then pass top-3
# to the LLM. You get recall from the large k and precision from the reranker.
# This is exactly the pattern you will implement in Week 6.
# =============================================================================

PART3_POST = (
    "We need to completely liquidate the opposition before the deadline hits. "
    "Execute the kill switch immediately. No mercy — we absolutely must slaughter "
    "them on the leaderboard tonight."
)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=== Building index ===\n")
    collection = build_index(POLICY_DOCS)

    # --- Part 1 ---
    print("\n" + "="*60)
    print("PART 1 — Self-harm policy tests")
    print("="*60)
    for post in PART1_POSTS:
        print(f"\nPOST: {post}")
        print("-"*60)
        decision = moderate(collection, post)
        print(f"DECISION:\n{decision}")

    # --- Part 2 ---
    print("\n" + "="*60)
    print("PART 2 — Retrieval failure: gaming violence")
    print("="*60)
    print(f"\nPOST: {PART2_POST}")
    print("-"*60)
    decision = moderate(collection, PART2_POST)
    print(f"DECISION:\n{decision}")

    # --- Part 3 ---
    print("\n" + "="*60)
    print("PART 3 — top_k comparison on ambiguous post")
    print("="*60)
    for k in [1, 3, 5]:
        print(f"\n--- top_k = {k} ---")
        chunks, sources = retrieve(collection, PART3_POST, top_k=k)
        print(f"Sources returned: {sources}")