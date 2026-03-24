"""DB 모델 CRUD 테스트."""
from sqlmodel import Session, select, func
from app.database import engine
from app.models import Product, Review


def test_product_count():
    with Session(engine) as s:
        count = s.exec(select(func.count()).select_from(Product)).one()
        assert count == 50, f"상품 {count}건 (expected 50)"


def test_review_count():
    with Session(engine) as s:
        count = s.exec(select(func.count()).select_from(Review)).one()
        assert count == 50, f"리뷰 {count}건 (expected 50)"


def test_product_has_embedding():
    with Session(engine) as s:
        product = s.exec(select(Product).limit(1)).first()
        assert product is not None
        assert product.embedding is not None
        assert len(product.embedding) == 1536


def test_review_has_embedding():
    with Session(engine) as s:
        review = s.exec(select(Review).limit(1)).first()
        assert review is not None
        assert review.embedding is not None
        assert len(review.embedding) == 1536


def test_product_review_relationship():
    with Session(engine) as s:
        product = s.exec(select(Product).limit(1)).first()
        assert product is not None
        assert len(product.reviews) >= 1
        assert product.reviews[0].product_id == product.id


def test_product_categories():
    with Session(engine) as s:
        categories = s.exec(
            select(Product.category).distinct()
        ).all()
        expected = {"사료", "간식", "장난감", "건강", "위생", "의류", "용품"}
        assert set(categories) == expected


def test_product_pet_types():
    with Session(engine) as s:
        pet_types = s.exec(
            select(Product.pet_type).distinct()
        ).all()
        expected = {"강아지", "고양이", "공용"}
        assert set(pet_types) == expected
