from sqlalchemy import func, select

from app.db.models import AgentAudit

PROPOSE = "/api/v1/agent/actions"


def test_propose_then_confirm_over_api(client):
    created = client.post(PROPOSE, json={"action_type": "add_note", "arguments": {"content": "api note text"}})
    assert created.status_code == 201
    proposal_id = created.json()["id"]
    assert created.json()["status"] == "pending"
    confirmed = client.post(f"{PROPOSE}/{proposal_id}/confirm")
    assert confirmed.status_code == 200 and confirmed.json()["status"] == "executed"
    assert client.post(f"{PROPOSE}/{proposal_id}/confirm").status_code == 409


def test_cancel_over_api(client):
    proposal_id = client.post(PROPOSE, json={"action_type": "add_note", "arguments": {"content": "x"}}).json()["id"]
    assert client.post(f"{PROPOSE}/{proposal_id}/cancel").json()["status"] == "cancelled"


def test_audit_records_runs_and_actions_without_question_text(client):
    from app.db.models import AgentAudit

    client.post("/api/v1/agent/run", json={"text": "my very private question"})
    proposal_id = client.post(PROPOSE, json={"action_type": "add_note", "arguments": {"content": "y"}}).json()["id"]
    client.post(f"{PROPOSE}/{proposal_id}/confirm")

    with client.app.state.session_factory() as session:
        rows = session.scalars(select(AgentAudit).order_by(AgentAudit.created_at)).all()
        events = [row.event for row in rows]
        assert {"run", "proposed", "executed"} <= set(events)
        for row in rows:
            assert "my very private question" not in str(row.detail or "")
            assert "my very private question" not in str(row.flags or "")

def test_actions_need_authentication(settings):
    from fastapi.testclient import TestClient

    from app.db.base import Base
    from app.main import create_app

    app = create_app(settings.model_copy(update={"dev_auth_enabled": False}))
    with TestClient(app, raise_server_exceptions=False) as anonymous:
        Base.metadata.create_all(app.state.engine)
        assert anonymous.post(PROPOSE, json={"action_type": "add_note", "arguments": {"content": "z"}}).status_code == 401