import pytest

SETTINGS = "/api/v1/settings"


def test_defaults_are_private(client):
    body = client.get(SETTINGS).json()
    assert body["allow_external_processing"] is False
    assert body["llm_provider"] == "ollama"
    assert body["memory_mode"] == "suggest"
    assert body["persist_conversations"] is True
    assert body["weekly_digest_enabled"] is False


def test_patch_changes_only_what_was_sent(client):
    response = client.patch(SETTINGS, json={"memory_mode": "off"})
    assert response.status_code == 200
    assert response.json()["memory_mode"] == "off"
    assert response.json()["persist_conversations"] is True


def test_retention_can_be_set_and_cleared(client):
    client.patch(SETTINGS, json={"conversation_retention_days": 30})
    assert client.get(SETTINGS).json()["conversation_retention_days"] == 30
    client.patch(SETTINGS, json={"conversation_retention_days": None})
    assert client.get(SETTINGS).json()["conversation_retention_days"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {"memory_mode": "always"},
        {"llm_provider": "gpt"},
        {"conversation_retention_days": 0},
        {"digest_period_days": 0},
        {"persist_conversations": None},
        {"unknown_setting": 1},
    ],
)
def test_bad_settings_are_rejected(client, payload):
    assert client.patch(SETTINGS, json=payload).status_code == 422