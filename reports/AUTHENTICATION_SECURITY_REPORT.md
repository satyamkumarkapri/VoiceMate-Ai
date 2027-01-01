# Authentication & Security Report

- **Public Registration**: Hardened in both UI (`RegisterPage.tsx`) and backend (`services/auth_service/main.py`: `ALLOW_SELF_ROLE_REGISTRATION=False` default) so public users can only register as `student`.
- **Password Hashing & JWT**: Argon2id password hashing + JWT access/refresh tokens verified in `tests/test_auth_and_gateway.py` (`4/4` passed against live MongoDB Atlas).
- **Access Controls & Isolation**: Verified in `tests/test_failure_and_security.py` (`7/7` passed: unauthenticated requests rejected, invalid uploads rejected, cross-user document retrieval blocked, and `SEED_DEMO_USERS=false` skips seeding).
