import os
from dotenv import load_dotenv
from openai import OpenAI
from sqlmodel import Session
from app.database import engine
from app.search.hybrid import hybrid_search
from app.graph.state import ChatState

load_dotenv()

_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def intent_classifier(state: ChatState) -> ChatState:
    query = state["query"]
    resp = _client.chat.completions.create(
        model=_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "당신은 반려동물 쇼핑몰 챗봇의 의도 분류기입니다.\n"
                    "사용자 질문을 다음 두 카테고리 중 하나로 분류하세요:\n"
                    "- pet_qa: 반려동물 건강, 훈련, 생활, 질병, 사육 등 일반 질문\n"
                    "- product_recommend: 상품 추천, 검색, 비교, 구매 관련 질문\n\n"
                    "반드시 'pet_qa' 또는 'product_recommend' 중 하나만 답하세요."
                ),
            },
            {"role": "user", "content": query},
        ],
    )
    intent = resp.choices[0].message.content.strip().lower()
    if "product" in intent:
        intent = "product_recommend"
    else:
        intent = "pet_qa"
    return {**state, "intent": intent}


def pet_qa_node(state: ChatState) -> ChatState:
    query = state["query"]
    resp = _client.chat.completions.create(
        model=_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "당신은 반려동물 전문가 챗봇입니다. "
                    "반려동물의 건강, 훈련, 생활, 질병 등에 대해 "
                    "친절하고 정확하게 한국어로 답변하세요. "
                    "의학적 조언은 수의사 상담을 권장하는 것도 잊지 마세요."
                ),
            },
            {"role": "user", "content": query},
        ],
    )
    return {**state, "response": resp.choices[0].message.content}


def product_search_node(state: ChatState) -> ChatState:
    query = state["query"]
    with Session(engine) as session:
        results = hybrid_search(session, query, top_k=5)
        search_results = []
        for p in results:
            search_results.append({
                "id": p.id,
                "name": p.name,
                "category": p.category,
                "pet_type": p.pet_type,
                "price": p.price,
                "description": p.description,
            })
    return {**state, "search_results": search_results}


def rag_response_node(state: ChatState) -> ChatState:
    query = state["query"]
    search_results = state.get("search_results", [])

    context_parts = []
    for i, item in enumerate(search_results, 1):
        context_parts.append(
            f"{i}. {item['name']} ({item['category']}/{item['pet_type']}) "
            f"- {item['price']:,}원\n   {item['description']}"
        )
    context = "\n".join(context_parts)

    resp = _client.chat.completions.create(
        model=_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "당신은 반려동물 쇼핑몰의 상품 추천 챗봇입니다.\n"
                    "아래 검색된 상품 정보를 바탕으로 사용자에게 적절한 상품을 추천하세요.\n"
                    "추천 이유를 함께 설명하고, 가격 정보도 포함하세요.\n"
                    "검색 결과에 없는 상품은 추천하지 마세요.\n\n"
                    f"[검색된 상품]\n{context}"
                ),
            },
            {"role": "user", "content": query},
        ],
    )
    return {**state, "response": resp.choices[0].message.content}
