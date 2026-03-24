"""RAG 파이프라인 종합 테스트.

4가지 축으로 검증:
1. 검색 품질 (Retrieval Quality)
2. RAG 응답 충실도 (Faithfulness)
3. 컨텍스트 경계 (Edge Cases)
4. 파이프라인 무결성 (Pipeline Integrity)
"""
import pytest
from sqlmodel import Session
from app.database import engine
from app.graph.builder import chatbot
from app.graph.nodes import product_search_node, rag_response_node


# ============================================================
# 1. 검색 품질 (Retrieval Quality)
#    검색 결과가 쿼리 의도에 맞는 상품을 반환하는가?
# ============================================================

class TestRetrievalQuality:
    """검색 단계에서 쿼리에 맞는 상품이 올바르게 검색되는지 테스트."""

    def test_exact_category_match(self):
        """정확한 카테고리 매칭: '고양이 사료' → 고양이 사료가 상위에 오는가?"""
        state = product_search_node({
            "query": "고양이 사료 추천해주세요",
            "intent": "product_recommend",
        })
        results = state["search_results"]
        assert len(results) > 0
        # 상위 3개 중 고양이+사료 조합이 있어야 함
        top3 = results[:3]
        assert any(
            r["pet_type"] in ("고양이", "공용") and r["category"] == "사료"
            for r in top3
        ), f"상위 3개에 고양이 사료 없음: {[(r['name'], r['category'], r['pet_type']) for r in top3]}"

    def test_semantic_matching(self):
        """의미적 매칭: '털 빠짐 심한 우리 아이' → 피모/영양 관련 상품."""
        state = product_search_node({
            "query": "털 빠짐이 심한 우리 강아지한테 뭐가 좋을까요",
            "intent": "product_recommend",
        })
        results = state["search_results"]
        all_text = " ".join(r["name"] + " " + r["description"] for r in results)
        assert any(kw in all_text for kw in ("피모", "오메가", "피부", "영양")), \
            f"피모/영양 관련 상품이 검색되지 않음: {[r['name'] for r in results]}"

    def test_pet_type_filtering(self):
        """반려동물 종류별 필터링: '강아지 장난감' → 고양이 전용 제외."""
        state = product_search_node({
            "query": "강아지 장난감 추천",
            "intent": "product_recommend",
        })
        results = state["search_results"]
        # 상위 결과에 고양이 전용이 과반이면 안 됨
        cat_only = [r for r in results if r["pet_type"] == "고양이"]
        assert len(cat_only) < len(results) / 2, \
            f"강아지 장난감 검색인데 고양이 전용이 과반: {[r['name'] for r in results]}"

    def test_cross_category_broad_query(self):
        """교차 카테고리: '강아지 선물' → 여러 카테고리에서 검색."""
        state = product_search_node({
            "query": "강아지한테 줄 선물 뭐가 좋을까",
            "intent": "product_recommend",
        })
        results = state["search_results"]
        categories = set(r["category"] for r in results)
        # 최소 2개 이상 카테고리에서 검색되어야 함
        assert len(categories) >= 2, \
            f"단일 카테고리에서만 검색됨: {categories}"

    def test_price_sensitive_query(self):
        """가격 관련 쿼리: '저렴한 간식' → 가격이 낮은 상품이 포함."""
        state = product_search_node({
            "query": "가성비 좋은 저렴한 강아지 간식",
            "intent": "product_recommend",
        })
        results = state["search_results"]
        assert len(results) > 0
        # 간식 카테고리가 포함되어야 함
        assert any(r["category"] == "간식" for r in results), \
            f"간식 카테고리 없음: {[r['name'] for r in results]}"


# ============================================================
# 2. RAG 응답 충실도 (Faithfulness)
#    LLM이 검색 결과에 기반해서만 응답하는가?
# ============================================================

class TestRAGFaithfulness:
    """RAG 응답이 검색된 컨텍스트에 충실한지 테스트."""

    def test_response_contains_searched_product_names(self):
        """응답에 검색된 상품명이 최소 1개 포함되는가?"""
        result = chatbot.invoke({"query": "고양이 간식 추천해줘"})
        assert result["intent"] == "product_recommend"

        search_names = [r["name"] for r in result["search_results"]]
        response = result["response"]
        # 검색된 상품명 중 최소 1개가 응답에 포함
        found = [name for name in search_names if name in response]
        assert len(found) >= 1, \
            f"응답에 검색된 상품명이 없음.\n검색: {search_names}\n응답: {response[:200]}"

    def test_response_price_accuracy(self):
        """응답에 포함된 가격이 실제 검색 결과의 가격과 일치하는가?"""
        result = chatbot.invoke({"query": "강아지 사료 추천해줘"})
        search_results = result["search_results"]
        response = result["response"]

        # 검색된 상품의 가격이 응답에 나타나면, 그 값이 정확해야 함
        for item in search_results:
            name = item["name"]
            price = item["price"]
            if name in response:
                # 가격 형식: "45,000원" 또는 "45000원"
                price_formatted = f"{price:,}"
                price_plain = str(price)
                assert price_formatted in response or price_plain in response, \
                    f"'{name}' 가격 불일치. 실제: {price}원, 응답에서 찾을 수 없음"

    def test_no_hallucinated_product(self):
        """검색 결과에 없는 상품을 추천하지 않는가? (환각 방지)"""
        result = chatbot.invoke({"query": "고양이 장난감 추천해줘"})
        search_names = {r["name"] for r in result["search_results"]}
        response = result["response"]

        # DB에 있는 모든 상품명 가져오기
        with Session(engine) as session:
            from sqlmodel import select
            from app.models import Product
            all_products = session.exec(select(Product.name)).all()

        # 응답에 언급된 DB 상품 중, 검색 결과에 없는 것이 있으면 환각
        hallucinated = []
        for name in all_products:
            if name in response and name not in search_names:
                hallucinated.append(name)

        assert len(hallucinated) == 0, \
            f"검색 결과에 없는 상품이 응답에 포함됨 (환각): {hallucinated}"

    def test_response_includes_recommendation_reason(self):
        """추천 이유가 포함되는가? (단순 나열이 아닌 설명)"""
        result = chatbot.invoke({"query": "노령견 관절에 좋은 제품 있나요?"})
        response = result["response"]
        # 응답 길이가 충분해야 하고 (단순 상품명 나열이 아님)
        assert len(response) > 100, \
            f"응답이 너무 짧아 추천 이유가 없을 수 있음: {len(response)}자"


# ============================================================
# 3. 컨텍스트 경계 (Edge Cases)
#    비정상적인 입력이나 경계 상황에서 안전하게 동작하는가?
# ============================================================

class TestEdgeCases:
    """비정상 입력 및 경계 상황 테스트."""

    def test_empty_search_results_graceful(self):
        """search_results가 빈 리스트일 때 rag_response가 에러 없이 처리."""
        state = rag_response_node({
            "query": "화성에서 쓸 수 있는 우주 사료 추천해줘",
            "intent": "product_recommend",
            "search_results": [],
        })
        assert "response" in state
        assert len(state["response"]) > 0  # 에러 없이 응답 생성

    def test_vague_query(self):
        """모호한 쿼리: '뭐가 좋아?' 같은 막연한 질문도 처리."""
        result = chatbot.invoke({"query": "뭐가 좋아?"})
        assert "response" in result
        assert len(result["response"]) > 10

    def test_multi_condition_query(self):
        """복합 조건: '3만원 이하 고양이 장난감' 같은 다중 조건."""
        result = chatbot.invoke({"query": "3만원 이하 고양이 장난감 추천해줘"})
        assert result["intent"] == "product_recommend"
        assert len(result.get("search_results", [])) > 0
        assert len(result["response"]) > 50

    def test_long_query(self):
        """긴 쿼리도 에러 없이 처리."""
        long_query = (
            "우리 집 골든 리트리버가 5살인데 요즘 산책할 때 뒷다리를 절뚝거려요. "
            "수의사한테 가봤더니 관절이 안 좋다고 하더라고요. "
            "관절에 좋은 영양제나 보조제 같은 거 추천해주실 수 있나요? "
            "가격은 3만원 정도면 좋겠고, 맛있어서 잘 먹는 게 좋겠어요."
        )
        result = chatbot.invoke({"query": long_query})
        assert "response" in result
        assert len(result["response"]) > 50

    def test_mixed_intent_query(self):
        """혼합 의도: 질문+추천이 섞인 쿼리도 하나의 intent로 분류."""
        result = chatbot.invoke({
            "query": "강아지가 구토를 해서 걱정인데, 위장에 좋은 사료 추천도 해주세요"
        })
        assert result["intent"] in ("pet_qa", "product_recommend")
        assert len(result["response"]) > 50

    def test_special_characters_in_query(self):
        """특수문자가 포함된 쿼리도 에러 없이 처리."""
        result = chatbot.invoke({"query": "강아지 사료 추천!!! @#$% 좋은거 없나요???"})
        assert "response" in result
        assert len(result["response"]) > 10

    def test_single_search_result_context(self):
        """검색 결과가 1건뿐일 때도 정상 응답."""
        state = rag_response_node({
            "query": "이 상품 어때요?",
            "intent": "product_recommend",
            "search_results": [{
                "id": 1,
                "name": "테스트 사료",
                "category": "사료",
                "pet_type": "강아지",
                "price": 30000,
                "description": "테스트용 사료입니다.",
            }],
        })
        assert "response" in state
        assert len(state["response"]) > 20


# ============================================================
# 4. 파이프라인 무결성 (Pipeline Integrity)
#    각 노드 간 상태 전파가 올바른가?
# ============================================================

class TestPipelineIntegrity:
    """LangGraph 파이프라인의 상태 전파 및 무결성 테스트."""

    def test_state_propagation_product_flow(self):
        """상품추천 플로우: query → intent → search_results → response 모두 존재."""
        result = chatbot.invoke({"query": "강아지 간식 추천해줘"})
        assert "query" in result
        assert result["intent"] == "product_recommend"
        assert "search_results" in result
        assert len(result["search_results"]) > 0
        assert "response" in result
        assert len(result["response"]) > 0

    def test_state_propagation_pet_qa_flow(self):
        """pet_qa 플로우: search_results가 없거나 비어있어야 함."""
        result = chatbot.invoke({"query": "강아지 예방접종은 언제 하나요?"})
        assert result["intent"] == "pet_qa"
        assert result.get("search_results", []) == [] or "search_results" not in result
        assert len(result["response"]) > 0

    def test_search_results_schema(self):
        """search_results의 각 항목이 필수 키를 포함하는지 확인."""
        result = chatbot.invoke({"query": "고양이 사료 추천"})
        if result["intent"] == "product_recommend":
            for item in result["search_results"]:
                assert "id" in item
                assert "name" in item
                assert "category" in item
                assert "pet_type" in item
                assert "price" in item
                assert "description" in item
                assert isinstance(item["price"], int)

    def test_search_results_passed_to_rag(self):
        """product_search의 결과가 rag_response에 정확히 전달되는지 확인."""
        # 검색 노드 직접 실행
        search_state = product_search_node({
            "query": "강아지 사료",
            "intent": "product_recommend",
        })
        search_names = {r["name"] for r in search_state["search_results"]}

        # 같은 쿼리로 전체 파이프라인 실행
        full_result = chatbot.invoke({"query": "강아지 사료"})
        full_names = {r["name"] for r in full_result.get("search_results", [])}

        # 동일 쿼리이므로 검색 결과가 동일해야 함
        # (임베딩은 deterministic이므로 벡터 검색 결과도 동일)
        assert search_names == full_names, \
            f"검색 결과 불일치.\n직접: {search_names}\n파이프라인: {full_names}"

    def test_response_language_korean(self):
        """응답이 항상 한국어인지 확인."""
        queries = [
            "recommend dog food",  # 영어로 질문해도
            "강아지 사료 추천",
            "I want my cat's food."
        ]
        for query in queries:
            result = chatbot.invoke({"query": query})
            response = result["response"]
            # 한글 문자 비율 확인 (최소 30% 이상이어야 함)
            korean_chars = sum(1 for c in response if '\uac00' <= c <= '\ud7a3')
            total_chars = len(response.replace(" ", "").replace("\n", ""))
            if total_chars > 0:
                ratio = korean_chars / total_chars
                assert ratio > 0.3, \
                    f"한국어 비율 {ratio:.1%} (쿼리: {query}): {response[:100]}"

    def test_concurrent_different_intents(self):
        """다른 intent 쿼리를 연속 실행해도 상태가 오염되지 않음."""
        pet_result = chatbot.invoke({"query": "고양이 목욕 시키는 방법"})
        product_result = chatbot.invoke({"query": "고양이 샴푸 추천해줘"})

        assert pet_result["intent"] == "pet_qa"
        assert product_result["intent"] == "product_recommend"
        # pet_qa 결과에 search_results가 없어야 함
        assert pet_result.get("search_results", []) == [] or "search_results" not in pet_result
        # product_recommend 결과에 search_results가 있어야 함
        assert len(product_result.get("search_results", [])) > 0
