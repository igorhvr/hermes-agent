"""session/list finds editor threads the gateway owner stores as ``local`` (#143547 ACP-24)."""
from acp_adapter.catalog import catalog_sessions
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


def test_catalog_lists_gateway_owned_editor_threads_only(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        for sid, created in (('editor-thread', 'acp'), ('cli-chat', 'cli')):
            seed_session(db, sid, 'local', cwd=str(tmp_path))
            raw_holder(db)._execute_write(lambda conn, sid=sid, created=created: conn.execute(
                'UPDATE sessions SET created_source = ? WHERE id = ?', (created, sid)))
            seed_messages(db, sid, {'role': 'user', 'content': 'saved turn'})
    assert [row['session_id'] for row in catalog_sessions(tmp_path, str(tmp_path))] == ['editor-thread']


def test_catalog_lists_acp_receipt_row_whose_created_source_is_unset(tmp_path):
    """An older owner relabelled the row ``local`` and left the provenance ``unknown``: the receipt's
    own creation policy still proves it is an editor thread, so the picker must offer it."""
    import json

    from persistence.sqlite.conversation._store.local import POLICY_PREFIX

    receipt = {
        'profile_id': str(tmp_path), 'principal_id': 'principal', 'request_id': 'request',
        'session_id': 'relabelled-thread', 'route': 'agent:local:relabelled-thread',
        'entry': {'session_id': 'relabelled-thread'}, 'policy': {'source': 'acp'},
        'lineage': ['relabelled-thread'],
    }
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 'relabelled-thread', 'local', cwd=str(tmp_path))
        raw_holder(db)._execute_write(lambda conn: (
            conn.execute('UPDATE sessions SET created_source = ? WHERE id = ?', ('unknown', 'relabelled-thread')),
            conn.execute('INSERT INTO state_meta(key, value) VALUES(?, ?)', (
                POLICY_PREFIX + 'relabelled-thread', json.dumps(receipt)))))
        seed_messages(db, 'relabelled-thread', {'role': 'user', 'content': 'saved turn'})
    assert [row['session_id'] for row in catalog_sessions(tmp_path, str(tmp_path))] == ['relabelled-thread']
