import argparse
import csv
from pathlib import Path


METHODS = ("tfidf", "bm25")


def write_tsv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(per_query, output_dir):
    total = 0
    counts = dict.fromkeys(METHODS, 0)
    pairs = {(1, 1): 0, (1, 0): 0, (0, 1): 0, (0, 0): 0}
    seen = set()
    with per_query.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query_id = row["query_id"]
            if query_id in seen:
                raise ValueError(f"Запрос {query_id} учтен дважды")
            seen.add(query_id)
            gold = set(row["gold_ids"].split())
            outcomes = []
            for method in METHODS:
                top = row[f"{method}_top3"].split()
                if len(top) > 3 or len(top) != len(set(top)):
                    raise ValueError(f"Некорректный топ-3 для запроса {query_id}")
                hit = int(bool(gold.intersection(top)))
                if hit != int(row[f"{method}_hit"]):
                    raise ValueError(f"Ошибка в сохраненной оценке, запрос {query_id}, {method}")
                counts[method] += hit
                outcomes.append(hit)
            pairs[tuple(outcomes)] += 1
            total += 1

    if not total:
        raise ValueError("Таблица не содержит тестовых запросов")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(output_dir / "summary.tsv", ["method", "hits", "queries", "hit_at_3_percent"], [
        {"method": method, "hits": count, "queries": total,
         "hit_at_3_percent": f"{100 * count / total:.6f}"}
        for method, count in counts.items()
    ])
    write_tsv(output_dir / "paired.tsv", ["tfidf_hit", "bm25_hit", "queries"], [
        {"tfidf_hit": pair[0], "bm25_hit": pair[1], "queries": count}
        for pair, count in pairs.items()
    ])
    for method, count in counts.items():
        print(f"{method}: {count}/{total} = {100 * count / total:.2f}%")
    difference = 100 * (counts["bm25"] - counts["tfidf"]) / total
    print(f"BM25 минус TF-IDF: {difference:+.2f} п.п.")


def main():
    parser = argparse.ArgumentParser(description="Пересчет Hit@3 по сохраненным выдачам")
    parser.add_argument("--input", type=Path, default=Path("results/per_query.tsv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    summarize(args.input, args.output_dir)


if __name__ == "__main__":
    main()
