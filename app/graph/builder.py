from langgraph.graph import StateGraph, END
from app.graph.state import ChatState
from app.graph.nodes import (
    intent_classifier,
    pet_qa_node,
    product_search_node,
    rag_response_node,
)


def route_by_intent(state: ChatState) -> str:
    return state["intent"]


def build_graph():
    graph = StateGraph(ChatState)

    graph.add_node("intent_classifier", intent_classifier)
    graph.add_node("pet_qa", pet_qa_node)
    graph.add_node("product_search", product_search_node)
    graph.add_node("rag_response", rag_response_node)

    graph.set_entry_point("intent_classifier")

    graph.add_conditional_edges(
        "intent_classifier",
        route_by_intent,
        {
            "pet_qa": "pet_qa",
            "product_recommend": "product_search",
        },
    )

    graph.add_edge("pet_qa", END)
    graph.add_edge("product_search", "rag_response")
    graph.add_edge("rag_response", END)

    return graph.compile()


chatbot = build_graph()
