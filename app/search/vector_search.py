from sqlmodel import Session
from sqlalchemy import text
from app.models import Product
from app.embedding import get_embedding


def vector_search(session: Session, query: str, top_k: int = 20) -> list[Product]:
    query_embedding = get_embedding(query)
    embedding_str = str(query_embedding)

    stmt = text(
        "SELECT id, 1 - (embedding <=> cast(:emb as vector)) AS similarity "
        "FROM product "
        "WHERE embedding IS NOT NULL "
        "ORDER BY embedding <=> cast(:emb as vector) "
        "LIMIT :top_k"
    )

    rows = session.exec(stmt.bindparams(emb=embedding_str, top_k=top_k)).all()

    products = []
    for row in rows:
        product = session.get(Product, row.id)
        if product:
            products.append(product)
    return products
