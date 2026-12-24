"""Interest clustering extracted from TikClothes. Input vectors must be unit vectors."""
import math


def normalize_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 1e-12:
        raise ValueError("zero vector")
    return [value / norm for value in vector]


def weighted_average(vectors: list[tuple[list[float], float]]) -> list[float] | None:
    if not vectors: return None
    size = len(vectors[0][0]); result = [0.0] * size
    for vector, weight in vectors:
        if len(vector) != size: continue
        for index, value in enumerate(vector): result[index] += value * weight
    try: return normalize_vector(result)
    except ValueError: return None


def cosine_similarity(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right)) if len(left) == len(right) else 0.0


def cluster_interests(samples: list[tuple[int, list[float], float, str]], max_interests: int | None = None) -> list[dict]:
    """Small-data weighted cosine clustering; deterministic and dependency-free."""
    limit = max_interests or 3
    clusters: list[dict] = []
    for product_id, vector, weight, source in sorted(samples, key=lambda row: (-row[2], row[0])):
        if weight <= 0: continue
        best = max(range(len(clusters)), key=lambda i: cosine_similarity(vector, clusters[i]["vector"]), default=None)
        if best is None or (len(clusters) < limit and cosine_similarity(vector, clusters[best]["vector"]) < 0.72):
            clusters.append({"vector": vector, "weight": weight, "products": [product_id], "sources": {source: weight}})
            continue
        cluster = clusters[best]
        combined = weighted_average([(cluster["vector"], cluster["weight"]), (vector, weight)])
        if combined: cluster["vector"] = combined
        cluster["weight"] += weight; cluster["products"].append(product_id)
        cluster["sources"][source] = cluster["sources"].get(source, 0) + weight
    total = sum(cluster["weight"] for cluster in clusters) or 1.0
    return [{"id": index + 1, "vector": cluster["vector"], "strength": cluster["weight"] / total,
             "source": max(cluster["sources"], key=cluster["sources"].get),
             "representative_products": cluster["products"][:5]}
            for index, cluster in enumerate(sorted(clusters, key=lambda row: row["weight"], reverse=True))]

