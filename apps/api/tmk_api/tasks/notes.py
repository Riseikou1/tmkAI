"""Owner-scoped note queries and the transaction-local effect receipt."""

from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.dialects.postgresql import insert

from tmk_api.models import Note


async def lookup_notes(sessions, owner: UUID, *, query=None, note_id=None):
    statement = select(Note).where(Note.owner_id == owner)
    if query is not None:
        statement = statement.where(
            or_(
                Note.title.icontains(query, autoescape=True),
                Note.body.icontains(query, autoescape=True),
            )
        )
    if note_id is not None:
        statement = statement.where(Note.id == note_id)
    async with sessions() as session:
        notes = await session.scalars(statement.order_by(Note.created_at, Note.id).limit(20))
        return [
            {"id": str(note.id), "title": note.title, "body": note.body[:4000]} for note in notes
        ]


async def write_note(session, receipt: UUID, owner: UUID, title: str, body: str):
    # The approval ID is the operation's idempotency key and the resulting note ID.
    statement = insert(Note).values(id=receipt, owner_id=owner, title=title, body=body)
    await session.execute(statement.on_conflict_do_nothing(index_elements=[Note.id]))
    note = await session.scalar(select(Note).where(Note.id == receipt, Note.owner_id == owner))
    if note is None or (note.title, note.body) != (title, body):
        raise ValueError("Note receipt does not match the approved action")
    return {"id": str(note.id), "title": note.title, "body": note.body}
