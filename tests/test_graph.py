"""LangGraph 파이프라인 테스트."""
from app.graph.builder import chatbot
from app.graph.nodes import intent_classifier


def test_intent_pet_qa():
    state = intent_classifier({"query": "강아지 예방접종 시기가 언제인가요?"})
    assert state["intent"] == "pet_qa"


def test_intent_product_recommend():
    state = intent_classifier({"query": "소형견 사료 추천해주세요"})
    assert state["intent"] == "product_recommend"


def test_full_pipeline_pet_qa():
    result = chatbot.invoke({"query": "고양이가 구토를 자주 하면 어떻게 해야 하나요?"})
    assert result["intent"] == "pet_qa"
    assert len(result["response"]) > 50
    assert "search_results" not in result or len(result.get("search_results", [])) == 0


def test_full_pipeline_product_recommend():
    result = chatbot.invoke({"query": "강아지 관절에 좋은 영양제 추천해줘"})
    assert result["intent"] == "product_recommend"
    assert len(result["response"]) > 50
    assert len(result.get("search_results", [])) > 0


def test_pipeline_response_in_korean():
    result = chatbot.invoke({"query": "고양이 사료 추천해줘"})
    # 응답에 한글이 포함되어야 함
    korean_chars = [c for c in result["response"] if '\uac00' <= c <= '\ud7a3']
    assert len(korean_chars) > 10
