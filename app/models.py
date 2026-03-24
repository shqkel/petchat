from typing import Optional, List
from sqlmodel import SQLModel, Field, Relationship
from sqlalchemy import Column, Text
from pgvector.sqlalchemy import Vector


class Product(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str = Field(max_length=200)
    category: str = Field(max_length=50)
    pet_type: str = Field(max_length=20)  # 강아지, 고양이, 공용
    price: int
    description: str = Field(sa_column=Column(Text))
    embedding: Optional[List[float]] = Field(
        default=None, sa_column=Column(Vector(1536))
    )

    reviews: List["Review"] = Relationship(back_populates="product")


class Review(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    product_id: int = Field(foreign_key="product.id")
    author: str = Field(max_length=50)
    rating: float
    content: str = Field(sa_column=Column(Text))
    embedding: Optional[List[float]] = Field(
        default=None, sa_column=Column(Vector(1536))
    )

    product: Optional[Product] = Relationship(back_populates="reviews")
