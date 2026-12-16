"""Authentication regression tests: login, token validation, protected routes."""
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from jose import jwt

from app.core.config import settings
from app.core.security.jwt import create_access_token

pytestmark = pytest.mark.asyncio

EMAIL = "alice@example.com"
PASSWORD = "correct-horse-battery"


def _secret() -> str:
    key = settings.JWT_SECRET_KEY
    return key.get_secret_value() if hasattr(key, "get_secret_value") else key


async def _signup(client, email=EMAIL, password=PASSWORD, **extra):
    return await client.post("/api/v1/auth/signup", json={"email": email, "password": password, **extra})


async def _login(client, email=EMAIL, password=PASSWORD):
    return await client.post("/api/v1/auth/login", json={"email": email, "password": password})


async def _token(client, email=EMAIL, password=PASSWORD) -> str:
    await _signup(client, email, password)
    return (await _login(client, email, password)).json()["access_token"]


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


class TestLogin:
    async def test_correct_password_logs_in(self, client):
        await _signup(client)
        res = await _login(client)
        assert res.status_code == 200
        assert res.json()["token_type"] == "bearer"
        assert res.json()["access_token"]

    async def test_wrong_password_is_rejected(self, client):
        await _signup(client)
        res = await _login(client, password="not-the-password")
        assert res.status_code == 401
        assert "access_token" not in res.json()

    @pytest.mark.parametrize("wrong", ["", " ", PASSWORD + "x", PASSWORD[:-1], PASSWORD.upper(), " " + PASSWORD])
    async def test_near_miss_passwords_are_rejected(self, client, wrong):
        await _signup(client)
        res = await _login(client, password=wrong)
        assert res.status_code in (401, 422)
        assert "access_token" not in res.json()

    async def test_unregistered_email_is_rejected(self, client):
        await _signup(client)
        res = await _login(client, email="nobody@example.com")
        assert res.status_code == 401

    async def test_error_does_not_reveal_whether_the_email_exists(self, client):
        await _signup(client)
        wrong_pw = await _login(client, password="wrong-password")
        unknown = await _login(client, email="nobody@example.com", password="wrong-password")
        assert wrong_pw.status_code == unknown.status_code == 401
        assert wrong_pw.json() == unknown.json()

    async def test_one_users_password_does_not_open_another_account(self, client):
        await _signup(client, "alice@example.com", "alice-password-1")
        await _signup(client, "bob@example.com", "bob-password-22")
        res = await _login(client, "alice@example.com", "bob-password-22")
        assert res.status_code == 401

    async def test_email_is_case_insensitive_but_password_is_not(self, client):
        await _signup(client)
        assert (await _login(client, email=EMAIL.upper())).status_code == 200
        assert (await _login(client, email=EMAIL.upper(), password=PASSWORD.upper())).status_code == 401

    async def test_inactive_user_cannot_log_in(self, client, test_db):
        await _signup(client)
        await test_db["users"].update_one({"email": EMAIL}, {"$set": {"is_active": False}})
        assert (await _login(client)).status_code == 401

    async def test_password_is_stored_hashed(self, client, test_db):
        await _signup(client)
        doc = await test_db["users"].find_one({"email": EMAIL})
        assert doc["hashed_password"].startswith("$argon2")
        assert PASSWORD not in doc["hashed_password"]

    async def test_signup_cannot_create_an_admin(self, client, test_db):
        await _signup(client, role="admin", is_active=True)
        doc = await test_db["users"].find_one({"email": EMAIL})
        assert doc["role"] == "patient"

    async def test_duplicate_signup_is_rejected_and_keeps_the_original_password(self, client):
        await _signup(client)
        res = await _signup(client, password="attacker-password")
        assert res.status_code == 400
        assert (await _login(client, password="attacker-password")).status_code == 401
        assert (await _login(client)).status_code == 200


class TestTokenValidation:
    async def test_me_requires_a_token(self, client):
        assert (await client.get("/api/v1/auth/me")).status_code == 401

    @pytest.mark.parametrize("header", ["Bearer", "Bearer ", "Bearer garbage", "Basic abc", "garbage"])
    async def test_malformed_authorization_headers_are_rejected(self, client, header):
        res = await client.get("/api/v1/auth/me", headers={"Authorization": header})
        assert res.status_code in (401, 403)

    async def test_valid_token_returns_the_matching_user(self, client):
        token = await _token(client)
        res = await client.get("/api/v1/auth/me", headers=_bearer(token))
        assert res.status_code == 200
        assert res.json()["email"] == EMAIL
        assert "hashed_password" not in res.json()

    async def test_token_signed_with_another_key_is_rejected(self, client):
        await _signup(client)
        user_id = (await client.get("/api/v1/auth/me", headers=_bearer(await _token(client)))).json()["id"]
        forged = jwt.encode(
            {"sub": user_id, "role": "patient", "type": "access",
             "iat": datetime.now(timezone.utc), "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
            "some-other-secret", algorithm="HS256",
        )
        assert (await client.get("/api/v1/auth/me", headers=_bearer(forged))).status_code == 401

    async def test_expired_token_is_rejected(self, client):
        await _signup(client)
        user_id = (await client.get("/api/v1/auth/me", headers=_bearer(await _token(client)))).json()["id"]
        expired = create_access_token(subject=user_id, role="patient", expires_delta=timedelta(seconds=-5))
        assert (await client.get("/api/v1/auth/me", headers=_bearer(expired))).status_code == 401

    async def test_token_with_alg_none_is_rejected(self, client):
        import base64, json
        b64 = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
        now = int(datetime.now(timezone.utc).timestamp())
        unsigned = f'{b64({"alg": "none", "typ": "JWT"})}.{b64({"sub": "x", "role": "admin", "iat": now, "exp": now + 600, "type": "access"})}.'
        assert (await client.get("/api/v1/auth/me", headers=_bearer(unsigned))).status_code == 401

    async def test_token_for_a_deleted_user_is_rejected(self, client, test_db):
        token = await _token(client)
        await test_db["users"].delete_many({})
        assert (await client.get("/api/v1/auth/me", headers=_bearer(token))).status_code == 401

    async def test_token_for_a_deactivated_user_is_rejected(self, client, test_db):
        token = await _token(client)
        await test_db["users"].update_one({"email": EMAIL}, {"$set": {"is_active": False}})
        assert (await client.get("/api/v1/auth/me", headers=_bearer(token))).status_code == 401

    async def test_role_in_token_cannot_be_used_to_escalate(self, client):
        """The role is read from the database, not from the token."""
        await _signup(client)
        user_id = (await client.get("/api/v1/auth/me", headers=_bearer(await _token(client)))).json()["id"]
        claimed_admin = create_access_token(subject=user_id, role="admin")
        res = await client.get("/api/v1/admin/dashboard", headers=_bearer(claimed_admin))
        assert res.status_code == 403


class TestProtectedRoutes:
    PRIVATE = [
        ("GET", "/api/v1/auth/me"),
        ("GET", "/api/v1/chat/conversations"),
        ("GET", "/api/v1/admin/dashboard"),
        ("GET", "/api/v1/admin/documents"),
    ]

    @pytest.mark.parametrize("method,path", PRIVATE)
    async def test_private_routes_need_a_token(self, client, method, path):
        assert (await client.request(method, path)).status_code == 401

    @pytest.mark.parametrize("method,path", PRIVATE)
    async def test_private_routes_reject_an_invalid_token(self, client, method, path):
        assert (await client.request(method, path, headers=_bearer("nope"))).status_code == 401

    @pytest.mark.parametrize("path", ["/api/v1/admin/dashboard", "/api/v1/admin/documents"])
    async def test_admin_routes_reject_patients(self, client, path):
        token = await _token(client)
        assert (await client.get(path, headers=_bearer(token))).status_code == 403

    async def test_public_routes_stay_public(self, client):
        assert (await client.get("/api/v1/doctors/public")).status_code == 200


@pytest_asyncio.fixture
async def indexes(test_db):
    """Create the production indexes (the app does this at startup; the test client skips startup)."""
    from app.services.auth import AuthService
    await AuthService(test_db).ensure_indexes()


class TestSignupIntegrity:
    async def test_two_simultaneous_signups_create_one_account(self, client, test_db, indexes):
        import asyncio
        a, b = await asyncio.gather(_signup(client), _signup(client, password="another-password"))
        assert sorted([a.status_code, b.status_code]) == [201, 400]
        assert await test_db["users"].count_documents({"email": EMAIL}) == 1

    async def test_database_refuses_a_duplicate_email(self, test_db, indexes):
        from pymongo.errors import DuplicateKeyError
        await test_db["users"].insert_one({"email": "dup@example.com", "hashed_password": "x", "role": "patient", "is_active": True})
        with pytest.raises(DuplicateKeyError):
            await test_db["users"].insert_one({"email": "dup@example.com", "hashed_password": "y", "role": "patient", "is_active": True})


class TestUnknownEmailTiming:
    async def test_unknown_email_still_runs_a_password_check(self, client, monkeypatch):
        """Both failure paths verify a hash, so response time does not reveal which emails exist."""
        from app.services import auth as auth_service
        calls = []
        real = auth_service.verify_password
        monkeypatch.setattr(auth_service, "verify_password", lambda p, h: calls.append(h) or real(p, h))
        res = await _login(client, email="ghost@example.com", password="whatever-123")
        assert res.status_code == 401
        assert len(calls) == 1


class TestLogout:
    async def test_logout_revokes_the_token(self, client, indexes):
        token = await _token(client)
        assert (await client.get("/api/v1/auth/me", headers=_bearer(token))).status_code == 200
        assert (await client.post("/api/v1/auth/logout", headers=_bearer(token))).status_code == 200
        for path in ("/api/v1/auth/me", "/api/v1/chat/conversations"):
            res = await client.get(path, headers=_bearer(token))
            assert res.status_code == 401, path

    async def test_logout_only_ends_the_presented_session(self, client, indexes):
        first = await _token(client)
        second = (await _login(client)).json()["access_token"]
        await client.post("/api/v1/auth/logout", headers=_bearer(first))
        assert (await client.get("/api/v1/auth/me", headers=_bearer(first))).status_code == 401
        assert (await client.get("/api/v1/auth/me", headers=_bearer(second))).status_code == 200

    async def test_logout_requires_authentication(self, client):
        assert (await client.post("/api/v1/auth/logout")).status_code == 401
        assert (await client.post("/api/v1/auth/logout", headers=_bearer("junk"))).status_code == 401

    async def test_a_new_login_works_after_logout(self, client, indexes):
        token = await _token(client)
        await client.post("/api/v1/auth/logout", headers=_bearer(token))
        fresh = (await _login(client)).json()["access_token"]
        assert (await client.get("/api/v1/auth/me", headers=_bearer(fresh))).status_code == 200

    async def test_revocation_record_expires_with_the_token(self, client, test_db, indexes):
        token = await _token(client)
        await client.post("/api/v1/auth/logout", headers=_bearer(token))
        rec = await test_db["revoked_tokens"].find_one({})
        assert rec and rec["jti"] and rec["expires_at"]
        indexes_info = await test_db["revoked_tokens"].index_information()
        assert any(i.get("expireAfterSeconds") == 0 for i in indexes_info.values())

    async def test_every_new_token_has_its_own_id(self, client):
        await _signup(client)
        a = (await _login(client)).json()["access_token"]
        b = (await _login(client)).json()["access_token"]
        claims = lambda t: jwt.get_unverified_claims(t)
        assert claims(a)["jti"] and claims(a)["jti"] != claims(b)["jti"]


class TestProfile:
    async def test_signup_stores_the_name_and_me_returns_it(self, client):
        res = await _signup(client, full_name="  Alice   Wonderland ")
        assert res.status_code == 201
        assert res.json()["full_name"] == "Alice Wonderland"
        me = (await client.get("/api/v1/auth/me", headers=_bearer((await _login(client)).json()["access_token"]))).json()
        assert me["full_name"] == "Alice Wonderland"
        assert me["email"] == EMAIL and me["role"] == "patient"

    async def test_name_is_optional_at_signup(self, client):
        res = await _signup(client)
        assert res.status_code == 201 and res.json()["full_name"] is None

    @pytest.mark.parametrize("bad", ["A", "x" * 101])
    async def test_signup_rejects_unreasonable_names(self, client, bad):
        assert (await _signup(client, full_name=bad)).status_code == 422

    async def test_me_returns_each_users_own_profile(self, client):
        await _signup(client, "alice@example.com", "alice-password-1", full_name="Alice")
        await _signup(client, "bob@example.com", "bob-password-22", full_name="Bob")
        ta = (await _login(client, "alice@example.com", "alice-password-1")).json()["access_token"]
        tb = (await _login(client, "bob@example.com", "bob-password-22")).json()["access_token"]
        assert (await client.get("/api/v1/auth/me", headers=_bearer(ta))).json()["full_name"] == "Alice"
        assert (await client.get("/api/v1/auth/me", headers=_bearer(tb))).json()["full_name"] == "Bob"

    async def test_update_persists_in_the_database(self, client, test_db):
        token = await _token(client)
        res = await client.patch("/api/v1/auth/me", json={"full_name": "  Alice B  "}, headers=_bearer(token))
        assert res.status_code == 200 and res.json()["full_name"] == "Alice B"
        assert (await test_db["users"].find_one({"email": EMAIL}))["full_name"] == "Alice B"
        assert (await client.get("/api/v1/auth/me", headers=_bearer(token))).json()["full_name"] == "Alice B"
        # a brand-new login sees it too
        again = (await _login(client)).json()["access_token"]
        assert (await client.get("/api/v1/auth/me", headers=_bearer(again))).json()["full_name"] == "Alice B"

    async def test_update_requires_authentication(self, client):
        assert (await client.patch("/api/v1/auth/me", json={"full_name": "Eve"})).status_code == 401

    async def test_update_cannot_touch_another_user(self, client, test_db):
        await _signup(client, "alice@example.com", "alice-password-1", full_name="Alice")
        await _signup(client, "bob@example.com", "bob-password-22", full_name="Bob")
        ta = (await _login(client, "alice@example.com", "alice-password-1")).json()["access_token"]
        bob_id = str((await test_db["users"].find_one({"email": "bob@example.com"}))["_id"])
        res = await client.patch("/api/v1/auth/me", json={"full_name": "Hacked", "id": bob_id}, headers=_bearer(ta))
        assert res.status_code == 422
        await client.patch("/api/v1/auth/me", json={"full_name": "Alice 2"}, headers=_bearer(ta))
        assert (await test_db["users"].find_one({"email": "bob@example.com"}))["full_name"] == "Bob"

    @pytest.mark.parametrize("body", [{"role": "admin"}, {"email": "evil@example.com"}, {"is_active": False},
                                      {"full_name": "Ok Name", "role": "admin"}, {"hashed_password": "x"}])
    async def test_update_rejects_privileged_fields(self, client, test_db, body):
        token = await _token(client)
        assert (await client.patch("/api/v1/auth/me", json=body, headers=_bearer(token))).status_code == 422
        doc = await test_db["users"].find_one({"email": EMAIL})
        assert doc["role"] == "patient" and doc["is_active"] is True

    @pytest.mark.parametrize("name", ["", "   ", "A", "x" * 101])
    async def test_update_rejects_invalid_names(self, client, name):
        token = await _token(client)
        assert (await client.patch("/api/v1/auth/me", json={"full_name": name}, headers=_bearer(token))).status_code == 422
