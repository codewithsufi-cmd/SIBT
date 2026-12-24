"""SQLAlchemy models and helpers for data/landchange.db."""

from pathlib import Path
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import declarative_base, sessionmaker

DEFAULT_DB_PATH = Path("data/landchange.db")
Base = declarative_base()


class Region(Base):
    __tablename__ = "regions"

    region = Column(String, primary_key=True)
    display_name = Column(String, nullable=False)
    description = Column(String, default="")
    min_lon = Column(Float, nullable=False)
    min_lat = Column(Float, nullable=False)
    max_lon = Column(Float, nullable=False)
    max_lat = Column(Float, nullable=False)
    before_date = Column(String)
    after_date = Column(String)
    valid_hectares = Column(Float)
    valid_percent = Column(Float)
    registration_dx_px = Column(Float)
    registration_dy_px = Column(Float)
    registration_shift_px = Column(Float)
    registration_corrected = Column(Boolean, default=False)


class Scene(Base):
    __tablename__ = "scenes"
    __table_args__ = (UniqueConstraint("region", "period", name="uq_scene_region_period"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    region = Column(String, nullable=False, index=True)
    period = Column(String, nullable=False)  # "before" or "after"
    scene_id = Column(String, nullable=False)
    acquisition_date = Column(String, nullable=False)
    cloud_cover_pct = Column(Float)
    aoi_valid_pct = Column(Float)
    processing_baseline = Column(String)
    crs = Column(String)


class ChangeStat(Base):
    __tablename__ = "change_stats"
    __table_args__ = (UniqueConstraint("region", "class", name="uq_change_region_class"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    region = Column(String, nullable=False, index=True)
    # Column name in SQLite is literally "class"
    change_class = Column("class", String, nullable=False)
    hectares = Column(Float, nullable=False)
    percent = Column(Float, nullable=False)


class ValidationMetric(Base):
    __tablename__ = "validation"
    __table_args__ = (UniqueConstraint("region", "metric", name="uq_val_region_metric"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    region = Column(String, nullable=False, index=True)
    metric = Column(String, nullable=False)
    value = Column(Float, nullable=False)


class ValidationSample(Base):
    __tablename__ = "validation_samples"

    id = Column(Integer, primary_key=True, autoincrement=True)
    region = Column(String, nullable=False, index=True)
    lat = Column(Float, nullable=False)
    lon = Column(Float, nullable=False)
    true_label = Column(String, nullable=True)
    predicted_label = Column(String, nullable=False)


def get_session(db_path: Optional[Path] = None):
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path.as_posix()}", future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, future=True)(), engine
