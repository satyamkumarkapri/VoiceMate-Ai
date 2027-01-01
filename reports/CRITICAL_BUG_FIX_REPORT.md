# Critical Bug Fix Report

## 1. `undefined is not an object (evaluating 's.avg_base_clarity.toFixed')`
- **Root Cause**: `frontend/src/pages/Module4OfflineStudio.tsx` checked `ex.avg_base_clarity !== null`, which evaluated to `true` when `avg_base_clarity` was `undefined` (missing on unrated comparison records), causing `.toFixed(2)` to throw a runtime `TypeError`.
- **Affected Files**: `frontend/src/utils/format.ts` (new), `frontend/src/pages/Module4OfflineStudio.tsx`.
- **Implemented Fix**: Added `isFiniteNumber()`, `safeFixed()`, and `safePercent()` helpers and updated `Module4OfflineStudio.tsx` to render `'Not yet rated'` when `avg_base_clarity` or `avg_finetuned_clarity` is `null`, `undefined`, or `NaN`.
- **Tests Performed & Result**: `npm run build` (`1807` modules, `0` errors) and `test_module4_comparisons_schema_safe` (`PASSED`).

## 2. Public Registration Role Escalation & Form UX
- **Root Cause**: `frontend/src/pages/RegisterPage.tsx` exposed a public `<select>` with `Student`, `Mentor`, and `Admin` options, and lacked a password visibility toggle.
- **Affected Files**: `frontend/src/pages/RegisterPage.tsx`, `services/auth_service/main.py` (backend enforcement), `tests/test_failure_and_security.py`.
- **Implemented Fix**: Removed the public role dropdown from `RegisterPage.tsx` (always registers `'student'`, with a clear notice that Mentor/Admin roles require administrator provisioning) and added an accessible Show/Hide Password toggle.
- **Tests Performed & Result**: `test_register_payload_role_escalation_blocked` (`PASSED`: sending `{"role": "admin"}` to `/api/v1/auth/register` returns `role == "student"`).
