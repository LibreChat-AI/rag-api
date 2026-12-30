"""The one place a request's scope becomes a store predicate.

Files and their chunks are owner-scoped and carry raw content, so scope is
enforced structurally rather than remembered by each caller. Every route that
reads or removes stored content builds its predicate from :class:`ScopeFilter`.
Drift between hand-written scope clauses is the realistic failure mode; one
builder makes it impossible rather than merely reviewable.

The predicate is always ``(owner, file)`` and always goes into the store query
*before* ranking. Nothing downstream re-derives authorization from what the
store returned.
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fastapi import HTTPException, Request, status

logger = logging.getLogger(__name__)

PUBLIC_OWNER = "public"

OWNER_METADATA_KEY = "user_id"

ENTITY_CLAIM = "entities"

# What LibreChat 0.8.9 and older put into a token for this API, and nothing else.
SHORT_FORM_CLAIMS = frozenset({"id", "iat", "exp"})


@dataclass(frozen=True)
class ScopeFilter:
    """The owners a request may read, as a store-query clause."""

    owners: Tuple[str, ...]

    def owner_clause(self) -> Dict[str, Any]:
        return {OWNER_METADATA_KEY: {"$in": list(self.owners)}}

    def predicate(self, *clauses: Dict[str, Any]) -> Dict[str, Any]:
        """Combine caller clauses (e.g. file id) with the owner clause."""
        return {"$and": [*clauses, self.owner_clause()]}

    def owns(self, owner: Optional[str]) -> bool:
        """Whether a stored row's recorded owner falls inside this scope.

        A row with no recorded owner is *not* in scope. Before this release an
        absent ``user_id`` read as "belongs to everyone", which made any such
        chunk readable by every caller.
        """
        return owner in self.owners


def file_clause(file_id: str) -> Dict[str, Any]:
    return {"file_id": {"$eq": file_id}}


def files_clause(file_ids: Sequence[str]) -> Dict[str, Any]:
    return {"file_id": {"$in": list(file_ids)}}


def dedicated_key() -> Optional[str]:
    """``RAG_JWT_SECRET``, or ``None`` when it is unset or blank.

    Setting it also makes the ``entities`` claim mandatory: only a client that
    knows this key can sign with it, and such a client always sends the claim.
    """
    key = os.getenv("RAG_JWT_SECRET")
    return key if key and key.strip() else None


def authorize_entity(request: Request, entity_id: Optional[str]) -> Optional[str]:
    """Return the ``entity_id`` this request may act for, or refuse with a 403.

    Every route that takes an ``entity_id`` goes through here, for reads, deletes
    and ingestion alike. The answer depends on the token alone, so it says nothing
    about whether the entity or any file exists.

    A token without an ``entities`` claim reaches only its own user's files. The
    one exception is the short form older clients send, which holds nothing but
    ``SHORT_FORM_CLAIMS``: it is accepted unless ``RAG_JWT_SECRET`` is set. A claim
    that is present but is not a list of strings is refused, never read as absent.
    """
    user = getattr(request.state, "user", None)
    if user is None:
        return entity_id or None

    entities = user.get(ENTITY_CLAIM)
    has_claim = ENTITY_CLAIM in user
    if has_claim and not (
        isinstance(entities, list) and all(isinstance(e, str) for e in entities)
    ):
        raise _refuse_entity(user, "malformed claim")

    if not entity_id or entity_id == user.get("id"):
        return entity_id or None

    if has_claim:
        if entity_id not in entities:
            raise _refuse_entity(user, "not named by the token")
    elif dedicated_key() or not SHORT_FORM_CLAIMS.issuperset(user):
        raise _refuse_entity(user, "token carries no claim")

    return entity_id


def _refuse_entity(user: Dict[str, Any], reason: str) -> HTTPException:
    logger.warning("Refused entity_id | user_id=%s | reason=%s", user.get("id"), reason)
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Not authorized for the requested entity",
    )


def resolve_scope(request: Request, entity_id: Optional[str] = None) -> ScopeFilter:
    """Resolve the owners this request may read.

    The caller's own identity always comes from the verified token — never from
    the query string, the body, or the rows the store returned.

    An ``entity_id`` that :func:`authorize_entity` accepts *widens* the owner set
    rather than replacing it.
    """
    entity_id = authorize_entity(request, entity_id)
    user = getattr(request.state, "user", None)

    if user is None:
        # No signing key configured anywhere: preserve the unauthenticated
        # deployment's single-owner behaviour rather than opening the store.
        return ScopeFilter(owners=(entity_id or PUBLIC_OWNER,))

    owners = {user.get("id") or PUBLIC_OWNER}
    if entity_id:
        owners.add(entity_id)

    return ScopeFilter(owners=tuple(sorted(owners)))


def scope_owners(scope: ScopeFilter) -> List[str]:
    return list(scope.owners)
