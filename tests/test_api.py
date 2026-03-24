"""FastAPI 엔드포인트 E2E 테스트."""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_pet_qa():
    resp = client.post("/chat", json={"query": "강아지 산책은 하루에 몇 번이 좋나요?"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "pet_qa"
    assert len(data["response"]) > 20


def test_chat_product_recommend():
    resp = client.post("/chat", json={"query": "고양이 간식 추천해줘"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "product_recommend"
    assert len(data["search_results"]) > 0
    assert len(data["response"]) > 20


def test_chat_empty_query():
    resp = client.post("/chat", json={"query": ""})
    # 빈 쿼리도 에러 없이 처리되어야 함
    assert resp.status_code == 200


def test_chat_response_schema():
    resp = client.post("/chat", json={"query": "강아지 장난감 뭐가 좋아?"})
    assert resp.status_code == 200
    data = resp.json()
    assert "query" in data
    assert "intent" in data
    assert "response" in data
    assert "search_results" in data
