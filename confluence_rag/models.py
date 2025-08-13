from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import JSON, TIMESTAMP, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

try:
    from pgvector.sqlalchemy import Vector
except Exception:  # pragma: no cover - fallback type
    from sqlalchemy import ARRAY

    class Vector(ARRAY):
        def __init__(self, item_type):
            super().__init__(item_type)


class Base(DeclarativeBase):
    pass


class Page(Base):
    __tablename__ = "pages"

    page_id: Mapped[str] = mapped_column(String, primary_key=True)
    space: Mapped[str] = mapped_column(String, nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False)
    url: Mapped[str] = mapped_column(String, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    last_modified: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    labels: Mapped[Optional[dict]] = mapped_column(JSON)
    tags: Mapped[Optional[dict]] = mapped_column(JSON)
    topics: Mapped[Optional[dict]] = mapped_column(JSON)
    properties: Mapped[Optional[dict]] = mapped_column(JSON)

    sections: Mapped[list[Section]] = relationship(back_populates="page", cascade="all, delete-orphan")


class Section(Base):
    __tablename__ = "sections"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    page_id: Mapped[str] = mapped_column(ForeignKey("pages.page_id", ondelete="CASCADE"), nullable=False)
    anchor: Mapped[str] = mapped_column(String, nullable=False)
    h_level: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(String, nullable=False)
    html: Mapped[Optional[str]] = mapped_column(Text)
    text: Mapped[Optional[str]] = mapped_column(Text)
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(1024))

    page: Mapped['Page'] = relationship(back_populates="sections")

