"""
RAG pipeline (Qdrant + Groq) + evaluation on a golden dataset.

Metrics
-------
Retrieval (deterministic, based on doc_id):
  precision@k = relevant docs retrieved / docs retrieved
  recall@k    = relevant docs retrieved / total relevant docs
Generation (LLM-as-judge via Groq):
  faithfulness = supported claims / total claims   (answer vs retrieved context)
  relevancy    = relevant claims / total claims    (answer vs question)
  correctness  = expected facts covered (0 if contradicting golden truth);
                 for unanswerable questions: 1 if the model refused, else 0

Usage:
  python rag_eval.py                  # baseline (no is_active filter)
  python rag_eval.py --filter-active  # only retrieve active docs
  python rag_eval.py --top-k 5
"""
import os
import re
import json
import time
import argparse
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition,
    MatchValue, PayloadSchemaType,
)

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

COLLECTION_NAME = "knowledge"
EMBEDDING_SIZE = 384
GEN_MODEL = "openai/gpt-oss-120b"
JUDGE_MODEL = "openai/gpt-oss-120b"
IDK = "I don't know based on the provided information."

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)
model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------------------------------------------- ingestion
def ingest(path="knowledge.json"):
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_SIZE, distance=Distance.COSINE),
    )
    # Index only the fields you filter on (category / is_active).
    # "text" does not need a KEYWORD index for vector search.
    client.create_payload_index(COLLECTION_NAME, "category", PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION_NAME, "is_active", PayloadSchemaType.BOOL)

    with open(path, "r", encoding="utf-8") as f:
        documents = json.load(f)

    embeddings = model.encode([d["text"] for d in documents])
    points = [
        PointStruct(id=i + 1, vector=embeddings[i].tolist(), payload=documents[i])
        for i in range(len(documents))
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"Uploaded {len(points)} documents to Qdrant")


# ---------------------------------------------------------------- RAG
ACTIVE_FILTER = Filter(
    must=[FieldCondition(key="is_active", match=MatchValue(value=True))]
)


def search_with_filter(query, query_filter=None, top_k=3):
    query_vector = model.encode(query).tolist()
    return client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        query_filter=query_filter,
    ).points


def ask_llm(question, context):
    prompt = f"""Answer the question using only the information provided below.

     Context:{context}

     Question:{question}
     If the answer not present in context, say:
     "I don't know based on the provided information."
"""
    response = groq_client.chat.completions.create(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content


def rag_answer(question, top_k=3, use_filter=False):
    results = search_with_filter(question, ACTIVE_FILTER if use_filter else None, top_k)
    retrieved_ids = [r.payload["doc_id"] for r in results]
    context = "\n".join(r.payload["text"].strip() for r in results)
    return ask_llm(question, context), context, retrieved_ids


# ---------------------------------------------------------------- metrics
def retrieval_metrics(retrieved_ids, relevant_ids):
    """Returns (precision, recall). None = not applicable (no relevant docs)."""
    if not relevant_ids:
        return None, None
    hits = len(set(retrieved_ids) & set(relevant_ids))
    precision = hits / len(retrieved_ids) if retrieved_ids else 0.0
    recall = hits / len(relevant_ids)
    return precision, recall


def judge_json(prompt):
    resp = groq_client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    text = resp.choices[0].message.content
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0)) if match else {}


def faithfulness_and_relevancy(question, context, answer, answerable):
    prompt = f"""You are a strict evaluator.
Break the ANSWER into atomic factual claims. For each claim decide:
- "supported": true only if the CONTEXT directly supports the claim.
- "relevant": true only if the claim helps answer the QUESTION.
If the ANSWER is a refusal such as "I don't know", return an empty claims list.
Return ONLY JSON: {{"claims":[{{"claim":"...","supported":true,"relevant":true}}]}}

QUESTION: {question}
CONTEXT: {context}
ANSWER: {answer}"""
    claims = judge_json(prompt).get("claims", [])
    if not claims:  # refusal / empty answer
        return 1.0, (1.0 if not answerable else 0.0)
    faith = sum(bool(c.get("supported")) for c in claims) / len(claims)
    rel = sum(bool(c.get("relevant")) for c in claims) / len(claims)
    return faith, rel


def correctness(question, answer, item):
    if not item["answerable"]:
        prompt = f"""Does the ANSWER refuse / say it does not know, WITHOUT giving a concrete answer?
Return ONLY JSON: {{"refusal": true}} or {{"refusal": false}}
QUESTION: {question}
ANSWER: {answer}"""
        return 1.0 if judge_json(prompt).get("refusal") else 0.0

    prompt = f"""You are a strict evaluator.
For each EXPECTED FACT say whether the ANSWER states it correctly.
Also say whether the ANSWER contradicts the GOLDEN TRUTH (e.g. gives a different number).
Return ONLY JSON:
{{"facts":[{{"fact":"...","present":true}}],"contradiction":false}}

QUESTION: {question}
GOLDEN TRUTH: {item['golden_truth']}
EXPECTED FACTS: {json.dumps(item['expected_info'])}
ANSWER: {answer}"""
    out = judge_json(prompt)
    facts = out.get("facts", [])
    if not facts or out.get("contradiction"):
        return 0.0
    return sum(bool(f.get("present")) for f in facts) / len(facts)


# ---------------------------------------------------------------- runner
def fmt(x):
    return "  n/a" if x is None else f"{x:5.2f}"


def evaluate(dataset_path="golden_dataset.json", top_k=3, use_filter=False):
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    rows = []
    for item in dataset:
        answer, context, retrieved = rag_answer(item["question"], top_k, use_filter)
        p, r = retrieval_metrics(retrieved, item["relevant_doc_ids"])
        faith, rel = faithfulness_and_relevancy(
            item["question"], context, answer, item["answerable"]
        )
        corr = correctness(item["question"], answer, item)
        rows.append({
            "id": item["id"], "question": item["question"],
            "scenario": item["scenario"], "golden_truth": item["golden_truth"],
            "answer": answer, "retrieved_ids": retrieved,
            "relevant_ids": item["relevant_doc_ids"],
            "precision": p, "recall": r,
            "faithfulness": faith, "correctness": corr, "relevancy": rel,
        })
        time.sleep(1)  # be gentle with Groq rate limits

    print(f"\nMode: {'ACTIVE-ONLY filter' if use_filter else 'NO filter'} | top_k={top_k}\n")
    print(f"{'ID':<5}{'Prec':>6}{'Rec':>6}{'Faith':>7}{'Corr':>6}{'Rel':>6}  Retrieved")
    for x in rows:
        print(f"{x['id']:<5}{fmt(x['precision']):>6}{fmt(x['recall']):>6}"
              f"{fmt(x['faithfulness']):>7}{fmt(x['correctness']):>6}"
              f"{fmt(x['relevancy']):>6}  {x['retrieved_ids']}")

    def avg(key):
        vals = [x[key] for x in rows if x[key] is not None]
        return sum(vals) / len(vals) if vals else 0.0

    print("\nAVERAGES")
    for k in ["precision", "recall", "faithfulness", "correctness", "relevancy"]:
        print(f"  {k:<13}: {avg(k):.3f}")

    print("\nDETAILS")
    for x in rows:
        print(f"\n[{x['id']}] {x['question']}\n  scenario : {x['scenario']}"
              f"\n  golden   : {x['golden_truth']}\n  answer   : {x['answer']}")

    out = "eval_results_filtered.json" if use_filter else "eval_results_baseline.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\nSaved per-question results to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--filter-active", action="store_true")
    ap.add_argument("--skip-ingest", action="store_true")
    args = ap.parse_args()

    if not args.skip_ingest:
        ingest()
    evaluate(top_k=args.top_k, use_filter=args.filter_active)