"""ACP historical catalog without storage initialization or an execution owner."""
from pathlib import Path

from persistence_assembly import open_persistence_reader, profile_scope, store_exists
from acp_adapter.session import (
    _normalize_cwd_for_compare, _parse_model_config, _session_info, _updated_at_sort_key,
)


def _store_scope(home):
    """The profile scope of *home*, a profile's folder."""
    return profile_scope(home=Path(home))


def _unset_acp_receipt_rows(persistence):
    """Rows whose private local receipt proves ACP creation but whose ``created_source`` an older
    owner left unset (its first routing write relabelled the row to ``local``). The receipt's own
    policy is the provenance, so the picker still lists them before the owner's boot repair runs."""
    from gateway.session_policy import created_surface
    rows = {}
    try:
        ids = persistence.bindings.local_session_ids()
    except Exception:  # health: allow BLE001 -- a store without receipts has nothing to repair
        return rows
    for sid in ids:
        try:
            receipt = persistence.bindings.receipt(sid)
        except Exception:  # health: allow BLE001 -- an undecodable receipt is not a row to list
            continue
        if created_surface(receipt.policy.get('source')) != 'acp':
            continue
        target = receipt.entry.get('session_id') if isinstance(receipt.entry, dict) else None
        if not isinstance(target, str):
            continue
        try:
            row = persistence.sessions.get(target)
        except Exception:  # health: allow BLE001 -- one unreadable row never hides the catalog
            continue
        if row is None or row.source != 'local' or created_surface(row.created_source):
            continue
        if row.hidden or row.archived:
            continue
        cells = row.as_session_row()
        cells['last_active'] = row.last_activity_at
        rows[str(target)] = cells
    return rows


def read_catalog_rows(home):
    scope = _store_scope(home)
    if not store_exists(scope):
        return {}
    from hermes_cli.gateway_session_store import SurfaceLabelReader
    from persistence.conversation.sessions import SessionQuery, SessionWindow
    # The owner stores an editor thread as ``local`` with ``created_source='acp'``; the surface
    # labels match both in SQL, before the LIMIT.
    with open_persistence_reader(scope.profile_dir) as persistence:
        expanded = SurfaceLabelReader(persistence)._expand(["acp"])
        query = (SessionQuery(sources=("acp",)) if expanded is None
                 else SessionQuery(sources=tuple(expanded[0]), local_created_sources=tuple(expanded[1])))
        entries = persistence.sessions.list_sessions(query, SessionWindow(limit=1000))
        rows = [entry.as_list_row() for entry in entries]
        catalog = {str(row["id"]): dict(row) for row in rows}
        catalog.update(_unset_acp_receipt_rows(persistence))
        return catalog


def _local_owners(persistence):
    """Physical id -> retained logical owner, from each private local creation receipt's lineage.
    A canonical reset or compression advances the receipt's physical target but keeps policy/FIFO
    on the creation id. Legacy reset histories have no receipt and stay independent chats."""
    owners = {}
    for receipt in persistence.bindings.list_lineages():
        for physical in receipt.lineage:
            owners[physical] = receipt.owner
    return owners


def read_local_owners(home):
    scope = _store_scope(home)
    if not store_exists(scope):
        return {}
    with open_persistence_reader(scope.profile_dir) as persistence:
        return _local_owners(persistence)


def logical_session_id(home, session_id):
    """The authority's logical id for an id an editor already holds: compression and a canonical
    reset advance the physical transcript, never the session identity (the local receipt's owner,
    else ``SessionAuthority.logical_owner``'s compression root)."""
    scope = _store_scope(home)
    if not store_exists(scope):
        return session_id
    with open_persistence_reader(scope.profile_dir) as persistence:
        lineage = persistence.lineage.lineage(session_id)
        root = lineage[0] if lineage else session_id
        return _local_owners(persistence).get(root, root)


def catalog_sessions(home, cwd=None):
    normalized = _normalize_cwd_for_compare(cwd) if cwd else None
    owners = read_local_owners(home)
    results = {}
    for sid, row in read_catalog_rows(home).items():
        # The listing projects a compressed chat's tip; the editor must hold the logical id.
        sid = row.get("_lineage_root_id") or sid
        sid = owners.get(sid, sid)
        count = int(row.get("message_count") or 0)
        session_cwd = row.get('cwd') or _parse_model_config(row.get("model_config")).get("cwd", ".")
        if count <= 0 or (normalized and _normalize_cwd_for_compare(session_cwd) != normalized):
            continue
        info = _session_info(sid, session_cwd, row.get("model") or "", count, row.get("title"),
                             row.get("preview"), row.get("last_active") or row.get("started_at"))
        # One row per logical conversation: its most recently active segment represents it.
        held = results.get(sid)
        if held is None or _updated_at_sort_key(info.get("updated_at")) > _updated_at_sort_key(held.get("updated_at")):
            results[sid] = info
    return sorted(results.values(), key=lambda row: _updated_at_sort_key(row.get("updated_at")), reverse=True)
