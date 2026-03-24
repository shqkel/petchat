from sqlmodel import Session
from app.models import Product
from app.search.sql_search import sql_search
from app.search.vector_search import vector_search


def rrf_score(ranks: list[int], k: int = 60) -> float:
    return sum(1.0 / (k + r) for r in ranks)


def hybrid_search(session: Session, query: str, top_k: int = 10) -> list[Product]:
    sql_results = sql_search(session, query, top_k=20)
    vec_results = vector_search(session, query, top_k=20)

    # 각 결과에 순위 부여
    sql_ranks: dict[int, int] = {p.id: rank for rank, p in enumerate(sql_results, 1)}
    vec_ranks: dict[int, int] = {p.id: rank for rank, p in enumerate(vec_results, 1)}

    # 모든 상품 ID 수집
    all_ids = set(sql_ranks.keys()) | set(vec_ranks.keys())

    # RRF 점수 계산
    max_rank = 1000  # 결과에 없는 경우 매우 낮은 순위
    scores: dict[int, float] = {}
    for pid in all_ids:
        ranks = [
            sql_ranks.get(pid, max_rank),
            vec_ranks.get(pid, max_rank),
        ]
        scores[pid] = rrf_score(ranks)

    # 점수 내림차순 정렬
    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]

    # Product 객체 매핑
    product_map: dict[int, Product] = {}
    for p in sql_results + vec_results:
        product_map[p.id] = p

    return [product_map[pid] for pid in sorted_ids if pid in product_map]
