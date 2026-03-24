"""검색 기능 테스트."""
from sqlmodel import Session
from app.database import engine
from app.search.sql_search import sql_search
from app.search.vector_search import vector_search
from app.search.hybrid import hybrid_search, rrf_score


def test_sql_search_returns_results():
    with Session(engine) as s:
        results = sql_search(s, "강아지 사료")
        assert len(results) > 0
        # 강아지 관련 상품이 포함되어야 함
        names = [p.name for p in results]
        assert any("강아지" in n or "독" in n.lower() for n in names) or \
               any(p.pet_type == "강아지" for p in results)


def test_sql_search_category_filter():
    with Session(engine) as s:
        results = sql_search(s, "간식")
        assert len(results) > 0
        assert any(p.category == "간식" for p in results)


def test_vector_search_returns_results():
    with Session(engine) as s:
        results = vector_search(s, "고양이 장난감 추천")
        assert len(results) > 0


def test_vector_search_semantic():
    with Session(engine) as s:
        results = vector_search(s, "피부와 털이 좋아지는 영양제", top_k=5)
        assert len(results) > 0
        # 오메가3나 피모 관련 제품이 상위에 나와야 함
        top_names = " ".join(p.name + " " + p.description for p in results[:3])
        assert "피모" in top_names or "오메가" in top_names or "피부" in top_names


def test_rrf_score_calculation():
    # rank 1, 2에 있는 문서의 RRF 점수 (k=60)
    score = rrf_score([1, 2], k=60)
    expected = 1/61 + 1/62
    assert abs(score - expected) < 1e-10


def test_hybrid_search_returns_results():
    with Session(engine) as s:
        results = hybrid_search(s, "강아지 간식 추천", top_k=5)
        assert len(results) == 5


def test_hybrid_search_relevance():
    with Session(engine) as s:
        results = hybrid_search(s, "고양이 화장실 모래", top_k=5)
        assert len(results) > 0
        top_items = [p.name + " " + p.description for p in results]
        combined = " ".join(top_items)
        assert "모래" in combined or "화장실" in combined or "고양이" in combined
