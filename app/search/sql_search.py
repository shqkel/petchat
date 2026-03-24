from sqlmodel import Session, select, or_
from app.models import Product


def sql_search(session: Session, query: str, top_k: int = 20) -> list[Product]:
    keywords = query.split()
    conditions = []
    for kw in keywords:
        pattern = f"%{kw}%"
        conditions.append(Product.name.ilike(pattern))
        conditions.append(Product.description.ilike(pattern))
        conditions.append(Product.category.ilike(pattern))
        conditions.append(Product.pet_type.ilike(pattern))

    if not conditions:
        return []

    stmt = select(Product).where(or_(*conditions)).limit(top_k)
    return list(session.exec(stmt).all())
