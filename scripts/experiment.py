import argparse
import csv
import json
import math
import platform
import re
from collections import Counter, defaultdict
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

from fetch_data import DATA, check_archive
from summarize import METHODS, summarize, write_tsv


TOKEN = re.compile(r"[a-z0-9]+")
K1 = 1.2
B = 0.75
TOP_K = 3


def tokenize(text):
    return TOKEN.findall(text.lower())


def jsonl(zipped, name):
    with zipped.open(f"scifact/{name}") as source:
        rows = (json.loads(line) for line in source if line.strip())
        return {str(row["_id"]): row for row in rows}


def load_data(archive, split):
    with ZipFile(archive) as zipped:
        documents = jsonl(zipped, "corpus.jsonl")
        queries = jsonl(zipped, "queries.jsonl")
        gold = defaultdict(set)
        with zipped.open(f"scifact/qrels/{split}.tsv") as source:
            for row in csv.DictReader(TextIOWrapper(source, encoding="utf-8"), delimiter="\t"):
                query_id, doc_id = row["query-id"], row["corpus-id"]
                if query_id not in queries or doc_id not in documents:
                    raise ValueError(f"Неизвестная пара ID в эталоне: {query_id}, {doc_id}")
                if int(row["score"]) > 0:
                    gold[query_id].add(doc_id)
    return documents, queries, gold


class SearchIndex:
    def __init__(self, documents):
        counts = {
            doc_id: Counter(tokenize(f'{doc["title"]} {doc["text"]}'))
            for doc_id, doc in documents.items()
        }
        self.lengths = {doc_id: sum(row.values()) for doc_id, row in counts.items()}
        self.average_length = sum(self.lengths.values()) / len(documents)
        self.postings = defaultdict(list)
        for doc_id, row in counts.items():
            for term, frequency in row.items():
                self.postings[term].append((doc_id, frequency))

        n = len(documents)
        self.idf = {
            term: math.log1p((n - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self.postings.items()
        }
        self.norms = {
            doc_id: math.sqrt(math.fsum((frequency * self.idf[term]) ** 2
                                       for term, frequency in row.items()))
            for doc_id, row in counts.items()
        }
        self.length_factors = {
            doc_id: K1 * (1 - B + B * length / self.average_length)
            for doc_id, length in self.lengths.items()
        }

    def rank(self, query):
        terms = sorted(set(tokenize(query)).intersection(self.idf))
        query_norm = math.sqrt(math.fsum(self.idf[term] ** 2 for term in terms))
        dot_products, bm25 = defaultdict(float), defaultdict(float)
        for term in terms:
            idf = self.idf[term]
            for doc_id, tf in self.postings[term]:
                dot_products[doc_id] += tf * idf ** 2
                bm25[doc_id] += idf * tf / (tf + self.length_factors[doc_id])
        tfidf = {
            doc_id: dot / (query_norm * self.norms[doc_id])
            for doc_id, dot in dot_products.items()
        }
        return {
            name: sorted(scores.items(), key=lambda item: (-item[1], int(item[0])))
            for name, scores in (("tfidf", tfidf), ("bm25", bm25))
        }


def explain(query_id, documents, queries, gold, index):
    query = queries[query_id]["text"]
    rankings = index.rank(query)
    print(f"Запрос {query_id}: {query}")
    print("Эталон:", " ".join(sorted(gold[query_id], key=int)))
    query_terms = set(tokenize(query))
    for name in METHODS:
        print("\n" + name)
        for rank, (doc_id, score) in enumerate(rankings[name], 1):
            if rank > TOP_K and doc_id not in gold[query_id]:
                continue
            doc = documents[doc_id]
            counts = Counter(tokenize(doc["title"] + " " + doc["text"]))
            matches = sorted(query_terms.intersection(counts), key=lambda term: (-index.idf[term], term))
            mark = " [эталон]" if doc_id in gold[query_id] else ""
            print(f"{rank:>4}. {doc_id}{mark}  {score:.8f}  {doc['title']}")
            print(f"      длина={index.lengths[doc_id]}, норма TF-IDF={index.norms[doc_id]:.3f}")
            print("      совпадения (слово, TF в документе, IDF):",
                  ", ".join(f"{term} {counts[term]} {index.idf[term]:.3f}" for term in matches))
        unranked = gold[query_id].difference(doc_id for doc_id, _ in rankings[name])
        if unranked:
            print("Эталон без совпадений:", " ".join(sorted(unranked, key=int)))


def evaluate(documents, queries, gold, index, split, output_dir, source):
    rows = []
    for query_id in sorted(gold, key=int):
        rankings = index.rank(queries[query_id]["text"])
        relevant = gold[query_id]
        row = {"query_id": query_id, "gold_ids": " ".join(sorted(relevant, key=int))}
        for name in METHODS:
            ranking = rankings[name]
            first = ranking[:TOP_K]
            best_rank = next((rank for rank, (doc_id, _) in enumerate(ranking, 1)
                              if doc_id in relevant), None)
            row[f"{name}_top3"] = " ".join(doc_id for doc_id, _ in first)
            row[f"{name}_scores"] = " ".join(str(score) for _, score in first)
            row[f"{name}_gold_rank"] = best_rank
            row[f"{name}_hit"] = int(best_rank is not None and best_rank <= TOP_K)
        rows.append(row)

    if not rows:
        raise ValueError("В выбранном разделе нет размеченных запросов")
    output_dir.mkdir(parents=True, exist_ok=True)
    per_query = output_dir / "per_query.tsv"
    write_tsv(per_query, list(rows[0]), rows)
    write_tsv(output_dir / "qrels.tsv", ["query_id", "doc_id", "relevant"], [
        {"query_id": query_id, "doc_id": doc_id, "relevant": 1}
        for query_id in sorted(gold, key=int)
        for doc_id in sorted(gold[query_id], key=int)
    ])

    run = {
        "dataset": source["dataset"],
        "archive_sha256": source["sha256"],
        "split": split,
        "documents": len(documents),
        "queries": len(rows),
        "gold_pairs": sum(map(len, gold.values())),
        "queries_with_multiple_gold": sum(len(ids) > 1 for ids in gold.values()),
        "mean_document_tokens": index.average_length,
        "vocabulary": len(index.idf),
        "python": platform.python_version(),
        "token_pattern": TOKEN.pattern,
        "bm25_k1": K1,
        "bm25_b": B,
        "top_k": TOP_K,
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    summarize(per_query, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Поиск по SciFact: косинус TF-IDF и BM25")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--archive", type=Path, default=DATA / "scifact.zip")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--inspect", help="показать выдачи и совпадения по ID одного запроса")
    args = parser.parse_args()

    source = json.loads((DATA / "source.json").read_text(encoding="utf-8"))
    check_archive(args.archive, source)
    documents, queries, gold = load_data(args.archive, args.split)
    index = SearchIndex(documents)
    if args.inspect is not None:
        if args.inspect not in gold:
            parser.error(f"запрос {args.inspect} не входит в размеченную часть {args.split}")
        explain(args.inspect, documents, queries, gold, index)
    else:
        output_dir = args.output_dir or Path("results" if args.split == "test" else "results/train")
        evaluate(documents, queries, gold, index, args.split, output_dir, source)


if __name__ == "__main__":
    main()
