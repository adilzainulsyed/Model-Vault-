from datetime import datetime, timezone
import uuid

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import Uuid


class Base(DeclarativeBase):
    pass


class UnlearningRequest(Base):
    __tablename__ = "unlearning_requests"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'success', 'failed')",
            name="ck_unlearning_request_status"
        ),
        Index(
            "uq_unlearning_request_success_sample",
            "sample_id",
            unique=True,
            postgresql_where=text("status = 'success'")
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4
    )
    sample_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="pending"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True
    )


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("unlearning_requests.id"),
        nullable=False,
        unique=True
    )
    affected_shard: Mapped[int] = mapped_column(Integer, nullable=False)
    affected_slice: Mapped[int] = mapped_column(Integer, nullable=False)
    replayed_slices: Mapped[int] = mapped_column(Integer, nullable=False)
    unlearning_time: Mapped[float] = mapped_column(Float, nullable=False)
    full_retraining_time: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )
    speedup: Mapped[float | None] = mapped_column(Float, nullable=True)


class CheckpointVersion(Base):
    __tablename__ = "checkpoint_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("unlearning_requests.id"),
        nullable=False,
        unique=True
    )
    version_name: Mapped[str] = mapped_column(String(255), nullable=False)
    original_checkpoint_path: Mapped[str] = mapped_column(
        String(1024),
        nullable=False
    )
    updated_checkpoint_path: Mapped[str] = mapped_column(
        String(1024),
        nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc)
    )
