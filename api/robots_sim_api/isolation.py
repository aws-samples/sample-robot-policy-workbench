"""Isolation of automated clients (design §9): a member of the Cognito group ``automation`` (an AI Researcher project's user, created
by the autoresearch extension) sees and uses only what it created, plus what people (users outside the group) created.

People (users outside the group, the web app's users) are not restricted: they see every project's work as it happens. Two
autoresearch projects never see each other's runs, suites, datasets, trainings, imported or trained models or pushed
components, through any route: the lists leave them out, a detail route answers 404, and a request that names one (``resumeFrom``,
``initFrom``, a run's model, a dataset, a component bundle) is refused as if it did not exist. What people create stays visible to
every project: the demos' baselines, Fauna's example policies, the packaged catalog.

What the models and datasets people made were made from stays visible too, whoever made it (an agent's dataset a person trained a
baseline on, the runs or datasets that dataset came from, a model a person's training started from, a plugin it used): an agent keeps
full access to everything its baselines use, as it does to the packaged catalog (robots, scenes, tasks, control stacks, packaged models), which is
never isolated. That set is :func:`set_lineage` 's provider (app.py, ``shared_lineage``).

An item records it at creation: :func:`stamp` adds ``scope: "isolated"`` next to ``createdBy`` when the creator is in the group. Items
from before this rule were stamped by ``infrastructure/scripts/backfill_item_scope.py``. People are not restricted at all.
"""
from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Callable

ISOLATED_GROUP = "automation"
ISOLATED = "isolated"

# the request being handled (set by the router): who creates an item, and whether it is isolated
CURRENT: ContextVar[Any] = ContextVar("robots_sim_request", default=None)


def is_isolated(req: Any = None) -> bool:
    req = req if req is not None else CURRENT.get()
    return req is not None and ISOLATED_GROUP in (getattr(req, "groups", None) or [])


def stamp(user: str) -> dict[str, Any]:
    """The owner fields of a new item: ``createdBy``, and ``scope: isolated`` when the current caller is an isolated client."""
    return {"createdBy": user, **({"scope": ISOLATED} if is_isolated() else {})}


def inherit(item: dict[str, Any]) -> dict[str, Any]:
    """The owner fields of an item made from another one (a training's expert dataset): the same owner and scope."""
    return {"createdBy": item.get("createdBy"), **({"scope": ISOLATED} if item.get("scope") == ISOLATED else {})}


# () -> {"run"|"suite"|"dataset"|"model"|"training"|"bundle": set of ids}: what people's items were made from
_LINEAGE: Callable[[], dict[str, set[str]]] | None = None


def set_lineage(provider: Callable[[], dict[str, set[str]]] | None) -> None:
    global _LINEAGE
    _LINEAGE = provider


def in_lineage(kind: str, ident: str) -> bool:
    return _LINEAGE is not None and ident in (_LINEAGE().get(kind) or set())


def visible(item: dict[str, Any] | None, req: Any = None, key: tuple[str, str] | None = None) -> bool:
    """May the caller see this item (a record with ``createdBy`` and maybe ``scope``; ``key``: its (kind, id) in the lineage)?
    People see everything; an isolated client sees its own items, those that are not isolated, and what people's items were
    made from."""
    req = req if req is not None else CURRENT.get()
    if item is None or not is_isolated(req):
        return True
    if item.get("createdBy") == req.user or item.get("scope") != ISOLATED:
        return True
    return key is not None and in_lineage(*key)


def predicate(req: Any, kind: str, id_field: str) -> Callable[[dict[str, Any]], bool] | None:
    """A filter for list functions (None: no filter), applied before their limit so a project sees its newest own items;
    ``kind`` and ``id_field`` name the lineage key of a listed record."""
    if not is_isolated(req):
        return None
    return lambda item: visible(item, req, (kind, str(item.get(id_field))))


def keep(items, pred: Callable[[dict[str, Any]], bool] | None):
    return list(items) if pred is None else [i for i in items if pred(i)]


def bundle_visible(provenance: dict[str, Any] | None, req: Any = None, bundle: str | None = None) -> bool:
    """May the caller see or use a pushed component bundle? Its ``_provenance.json`` names who pushed it (``pushedBy``, the
    ``scope``) and every isolated client that pushed the same content again (``users``); a client that has the content may use it."""
    req = req if req is not None else CURRENT.get()
    if not is_isolated(req):
        return True
    p = provenance or {}
    return (p.get("scope") != ISOLATED or p.get("pushedBy") == req.user or req.user in (p.get("users") or [])
            or (bundle is not None and in_lineage("bundle", bundle)))
