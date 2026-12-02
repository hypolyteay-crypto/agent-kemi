import pytest

from agent_kemi.config import Settings
from agent_kemi.store import Store


def test_document_search_is_local_and_deduplicates(tmp_path):
    settings = Settings(data_dir=tmp_path)
    store = Store(settings)
    first = store.add_document("notes.md", "The northern garden grows thyme and rosemary.")
    duplicate = Store(settings).add_document("notes.md", "The northern garden grows thyme and rosemary.")

    assert first["already_indexed"] is False
    assert duplicate["already_indexed"] is True
    result = store.search_documents("rosemary")
    assert len(result) == 1
    assert result[0]["source"] == "notes.md"
    assert "rosemary" in result[0]["excerpt"]


def test_document_import_rejects_unsupported_and_oversized_files(tmp_path):
    store = Store(Settings(data_dir=tmp_path))

    with pytest.raises(ValueError, match="Only .txt and .md"):
        store.add_document("secrets.json", "do not index")
    with pytest.raises(ValueError, match="500 KB limit"):
        store.add_document("large.txt", "x" * 500_001)


def test_memory_is_persistent_but_only_after_explicit_approval(tmp_path):
    settings = Settings(data_dir=tmp_path)
    store = Store(settings)
    action = store.prepare_memory("The user prefers concise project updates.")

    assert store.search_memories("concise updates") == []
    outcome = store.approve_action(action["id"])
    reopened = Store(settings)

    assert outcome["status"] == "approved"
    assert "concise project updates" in reopened.search_memories("concise updates")[0]["content"]


def test_note_is_not_written_until_approved_and_stays_in_managed_folder(tmp_path):
    store = Store(Settings(data_dir=tmp_path))
    action = store.prepare_note("../../outside", "A short, reviewed note.")

    assert list(store.settings.notes_dir.iterdir()) == []
    assert ".." not in action["title"]
    result = store.approve_action(action["id"])

    note_path = store.settings.notes_dir / action["title"].removeprefix("Create note: ")
    assert result["status"] == "approved"
    assert note_path.parent == store.settings.notes_dir
    assert note_path.read_text(encoding="utf-8").strip() == "A short, reviewed note."


def test_rejected_note_has_no_filesystem_effect(tmp_path):
    store = Store(Settings(data_dir=tmp_path))
    action = store.prepare_note("idea", "Do not write this yet.")

    result = store.reject_action(action["id"])

    assert result["status"] == "rejected"
    assert list(store.settings.notes_dir.iterdir()) == []
    with pytest.raises(ValueError, match="already rejected"):
        store.approve_action(action["id"])


def test_pending_actions_survive_database_reopen(tmp_path):
    settings = Settings(data_dir=tmp_path)
    action = Store(settings).prepare_note("draft", "Review before writing.")

    pending = Store(settings).list_pending_actions()

    assert len(pending) == 1
    assert pending[0]["id"] == action["id"]
    assert pending[0]["status"] == "pending"
