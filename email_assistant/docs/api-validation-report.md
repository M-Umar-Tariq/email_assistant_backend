# API Testing & Backend Validation Report

Backend: `backend/email_assistant` · Django 4.2 + DRF 3.15 · MongoDB (PyMongo)
Method: automated pytest suite run against the real URL resolver, real views and real
decorators, with MongoDB replaced by `mongomock` and external clients (OpenAI, Cohere,
IMAP, SMTP, Qdrant) replaced by in-memory fakes. **Every result below comes from a test
that was executed.** Nothing is marked as passing because the code looked correct.

---

## A. Endpoint inventory

78 endpoints, discovered by walking Django's URL resolver (not written by hand), so the
inventory cannot drift from the routes. Grouped by controller:

| Controller | Routes |
|---|---|
| `email_actions` | 19 |
| `authentication` | 6 |
| `administration` | 6 |
| `mailboxes` | 6 |
| `inbox` | 6 |
| `analytics` | 5 |
| `email_intelligence` | 5 |
| `composer` | 4 |
| `outbox` | 3 |
| `meeting_suggestions` | 3 |
| `assistant` | 3 |
| `daily_briefing` | 2 |
| `calendar` | 2 |
| `assistant_actions` | 2 |
| `user_profile` | 2 |
| `settings` | 2 |
| `search` | 1 |
| `feedback` | 1 |

Counted from the resolver, grouped by the controller package that owns the route;
the total is 78.

Public (no token) — 4, and the test suite fails if a fifth appears:
`/api/auth/register/`, `/api/auth/login/`, `/api/auth/refresh/`, `/api/mailboxes/google/callback/`.
Admin-only — every `/api/admin/*` route.

## B. Per-endpoint results

Two layers, both executed:

**1. Contract layer — 429 generated cases, applied to all 78 endpoints.**
For each endpoint and each HTTP method:

| Check | Cases | Result |
|---|---|---|
| Anonymous request refused with 401 | 74 endpoints × methods | pass |
| Normal user refused from admin routes with 403 | 8 endpoints | pass |
| Unsupported method answers 405 as JSON | 66 endpoints | pass |
| Malformed JSON body answers 400, never 500 | 48 endpoints | pass |
| Wrong `Content-Type` answers 415 | 48 endpoints | pass |
| Rubbish / expired / foreign-signed / unsigned token refused | 66 endpoints | pass |
| No response contains a stack trace, URI, key name or file path | all | pass |

**2. Behaviour layer — 465 hand-written cases.** Every endpoint that does more than
return a constant has at least one test of its real behaviour with valid input,
invalid input, and a cross-user attempt. Breakdown by file:

| Area | Tests |
|---|---|
| `test_api_contract.py` (contract, above) | 429 |
| `test_security.py` | 45 |
| `test_agent_actions.py` | 45 |
| `test_settings_analytics.py` | 42 |
| `test_emails_listing.py` | 41 |
| `test_reliability.py` | 36 |
| `test_admin.py` | 33 |
| `test_sync.py` | 28 |
| `test_emails_actions.py` | 27 |
| `test_ai.py` | 27 |
| `test_auth.py` | 26 |
| `test_sending.py` | 21 |
| `test_mailboxes.py` | 22 |
| `test_calendar.py` | 22 |
| `test_parser.py` | 23 |
| `test_configuration.py` | 19 |
| `test_queries.py` | 8 |

**Totals: 844 passed, 50 skipped, 0 failed** (3m 39s).
The 50 skips are declared and visible: contract checks that would need a real valid
request to a destructive endpoint (`/api/emails/delete-all/`, `/api/auth/delete-account/`),
and GET-only endpoints skipped by the body-parsing checks.

**Interaction tests executed:** register → login → connect mailbox → sync → list inbox →
open email → archive → folder counts; send → appears in sent folder; sync twice →
no duplicates; delete mailbox → its emails and bodies go with it; delete account →
nothing of that user remains in any collection.

## C. Issues found, by severity

Four real defects, each reproduced by a failing test before the fix.

### High — 1

**H-1. A malformed JSON body reached handlers that ignore the body, and crashed later.**
Endpoints whose handler does not read `request.data` never triggered DRF's parser, so a
body of `{not valid json` passed authentication and was only noticed deeper in the stack —
returning 500 on 20 endpoints instead of 400.
*Fix:* `api/authentication.py` now has the body parsed inside the auth decorators once the
token is valid, so a broken body is always a clean 400.
*Subtlety found while fixing:* the first version rejected **empty** bodies too, which would
have broken the real web client (it POSTs with `Content-Type: application/json` and no
body). Guarded with `and request.body`.

### Medium — 2

**M-2. Agent actions accepted non-string query fields and crashed on them.**
`POST /api/agent/execute/` with `{"action": "search", "keywords": {"$ne": null}}` put a dict
straight into a MongoDB query (operator injection) or raised a `TypeError`.
*Fix:* `api/controllers/assistant_actions/services.py` coerces every query field through
`_text()` / `_QUERY_FIELDS` to a plain trimmed string; anything else becomes `""`.

**M-3. Attachment filenames were used unsanitised in a response header.**
A crafted filename containing `\r\n`, `/` or `\` went into `Content-Disposition` and into
storage — header injection, and a path-traversal-shaped name on download.
*Fix:* `safe_filename()` in `api/utils/attachment_text.py` (control characters and path
separators replaced, 200-character cap), applied both when parsing and when serving.

### Low — 1

**L-4. Error messages leaked DRF's internal key names.** `{"detail": "..."}` surfaced as
`"detail: Method \"GET\" not allowed."`
*Fix:* `_UNNAMED` in `api/exceptions.py` — `detail` and `non_field_errors` carry the message
itself, so they are not prefixed; real field names still are, which clients need.

### Not defects (verified, recorded so a change is noticed)

- Sending the same email twice sends two messages — not deduplicated, by design.
- Archiving the same email twice is a no-op 200; the second sync does not un-archive it.
- A second concurrent sync is told `already_syncing` rather than duplicating work.

## D. Fixes applied

| ID | Files | Regression test |
|---|---|---|
| H-1 | `api/authentication.py` | `test_api_contract.py::test_malformed_json_is_rejected_cleanly` (48 cases) |
| M-2 | `api/controllers/assistant_actions/services.py` | `test_security.py` — operator-injection cases |
| M-3 | `api/utils/attachment_text.py`, `api/controllers/inbox/view.py` | `test_security.py` — header-injection and filename cases |
| L-4 | `api/exceptions.py` | `test_api_contract.py::test_error_messages_do_not_name_internal_fields` |

## E. Remaining issues (not fixed)

1. **No rate limiting on `/api/auth/login/` or `/register/`.** Password hashing is the only
   brake. Needs a throttle backed by shared state — a deployment decision, not a code
   tweak, so it is flagged rather than guessed at.
2. **`DEBUG=True` in the production `.env`**, and `deploy.yml` does not force it off.
   The new startup check now turns several production misconfigurations into hard errors,
   but only once `DEBUG=False` is actually set.
3. **The keyword filter is a MongoDB `$regex` scan**, not an index lookup. Fine at current
   volume; documented in the backend README as the next thing to outgrow.
4. **583 emails of one user have empty bodies.** Historical: that Qdrant collection never
   held their content. A re-download path was offered and declined for now.
5. **The Google OAuth success path is untested end to end** — no client credentials
   locally. The state signing, expiry, error branches and token refresh *are* tested; the
   live redirect exchange is not. Stated rather than claimed.

## F. Statistics

- Endpoints discovered and covered: **78 / 78** (none untested)
- Automated cases: **894** (844 passed, 50 declared skips, 0 failed)
- Contract cases generated from the resolver: **429**
- Defects found: **4** (1 high, 2 medium, 1 low) — all fixed, all with regression tests
- Suite runtime: **3m 39s**
- Endpoints that returned 500 for any tested input, after the fixes: **0**
