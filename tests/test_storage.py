import pytest

from minigpt.storage import ChatStore


@pytest.fixture
def store(tmp_path):
    return ChatStore(tmp_path / "test.db")


def test_new_store_has_no_chats(store):
    assert store.list_chats() == []


def test_messages_are_saved_in_order(store):
    chat_id = store.create_chat("Python help")
    store.add_message(chat_id, "user", "What is a list?")
    store.add_message(chat_id, "assistant", "An ordered collection.", model="qwen3:1.7b",
                      stats={"tokens": 5, "seconds": 0.5})

    messages = store.get_messages(chat_id)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["model"] == "qwen3:1.7b"
    assert messages[1]["stats"] == {"tokens": 5, "seconds": 0.5}
    assert messages[0]["stats"] is None


def test_history_survives_reopening_the_database(tmp_path):
    path = tmp_path / "test.db"
    first = ChatStore(path)
    chat_id = first.create_chat("Saved chat")
    first.add_message(chat_id, "user", "hello")

    reopened = ChatStore(path)
    assert reopened.get_chat(chat_id)["title"] == "Saved chat"
    assert reopened.get_messages(chat_id)[0]["content"] == "hello"


def test_most_recently_used_chat_is_listed_first(store):
    older = store.create_chat("Older")
    newer = store.create_chat("Newer")
    store.add_message(older, "user", "bump")  # using a chat moves it to the top
    assert [c["id"] for c in store.list_chats()] == [older, newer]


def test_deleting_a_chat_removes_its_messages(store):
    chat_id = store.create_chat("Temp")
    store.add_message(chat_id, "user", "hi")
    store.delete_chat(chat_id)
    assert store.get_chat(chat_id) is None
    assert store.get_messages(chat_id) == []


def test_delete_message_for_regenerate(store):
    chat_id = store.create_chat("Regen")
    store.add_message(chat_id, "user", "hi")
    reply_id = store.add_message(chat_id, "assistant", "hello")
    store.delete_message(reply_id)
    assert [m["role"] for m in store.get_messages(chat_id)] == ["user"]


def test_rename_chat(store):
    chat_id = store.create_chat("Old name")
    store.rename_chat(chat_id, "New name")
    assert store.get_chat(chat_id)["title"] == "New name"


def test_invalid_role_is_rejected(store):
    chat_id = store.create_chat("Bad")
    with pytest.raises(Exception):
        store.add_message(chat_id, "robot", "not allowed")
