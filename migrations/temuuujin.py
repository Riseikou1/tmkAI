from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON, 
    CheckConstraint, 
    DateTime, 
    ForeignKey, 
    ForeignKeyConstraint, 
    Index, Integer, String, Text, UniqueConstraint, func, text
)

from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase) :
    pass

class Record :
    id : Mapped[UUID] = mapped_column(primary_key = True, default = uuid4)
    created_at : Mapped[datetime] = mapped_column(DateTime(timezone = True, server_default = func.now()))

class User(Record, Base) :
    __tablename = "users"
    display_name : Mapped[str] = mapped_column(String(100))


class Conversation(Record, Base) :
    __tablename__ = "conversations"
    owner_id : Mapped[UUID] = mapped_column(ForeignKey("users.id"), index = True)
    title : Mapped[str] = mapped_column(String(100))
    updated_at : Mapped[datetime] = mapped_column(DateTime(timezone = True), server_default = func.now())
    __table_args__ = (UniqueConstraint("id", "owner_id"))


class AppSettings(Record, Base) :
    __tablename__ = "app_settings"
    owner_id : Mapped[UUID] = mapped_column(ForeignKey("users.id"), index = True)
    key : Mapped[str] = mapped_column(String(100))
    value : Mapped[dict] = mapped_column(JSON)
    __table_args__ = (UniqueConstraint("owner_id", "key"),)


class Note(Record, Base) :
    __tablename__ = "notes"
    owner_id : Mapped[UUID] = mapped_column(ForeignKey("users.id"), index = True)
    
