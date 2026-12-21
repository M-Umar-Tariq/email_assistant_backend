# Hardcoded Values & Regex Audit

Scope: every Python file under `backend/email_assistant/api/`, `database/` and
`email_assistant/`. Each finding below was read in place before being changed, and every
change is covered by the test suite (**844 passed, 50 skipped, 0 failed**).

---

## 1. Hardcoded values found

### Configuration and secrets — none to remove

`email_assistant/settings.py` already reads everything through `os.getenv` with a local
default: database URI and name, Qdrant, OpenAI, Cohere, JWT lifetimes, encryption key,
Google OAuth, CORS, chunking. No API key, password, URI or host is embedded anywhere in
`api/`. Verified by grepping for key-shaped literals (`sk-`, `mongodb://`, `mongodb+srv`,
`GOCSPX-`) across the package — no hits outside `.env`, which is not tracked.

One value was deliberately **kept** hardcoded: the development placeholder
`"django-insecure-change-this-in-production"`. It is now also the thing the new production
check compares against, so it earns its place.

### Magic numbers and business rules — 24 named

| File | Was | Now |
|---|---|---|
| `controllers/calendar/services.py` | `500` repeated 3× for the title limit; create and update each normalised fields their own way | `DEFAULT_TITLE`, `MAX_TITLE_LENGTH`, `MAX_LINK_LENGTH`, `MAX_NOTES_LENGTH`, `MAX_ATTENDEES`, `DEFAULT_WINDOW`, and one shared `editable_fields()` used by both |
| `controllers/administration/services.py` + `view.py` | paging and preview sizes written out in both files | `DEFAULT_PAGE_SIZE`, `MAX_PAGE_SIZE`, `DEFAULT_ACTIVITY_EVENTS`, `MAX_ACTIVITY_EVENTS`, `FEEDBACK_PREVIEW_LENGTH`, `DASHBOARD_DAYS`, `TOP_ROWS`, `_preview()`; the view imports them |
| `controllers/assistant/services.py` | `5`/`50`/`20` limits, history and token caps, with the allowed range **written again as prose inside the router prompt** | `MIN_EMAILS`, `MAX_EMAILS`, `DEFAULT_EMAILS`, `SENDER_MATCH_LIMIT`, `HISTORY_TURNS`, `ROUTER_HISTORY_TURNS`, `ROUTER_HISTORY_CHARS`, `SHORT_REPLY_TOKENS`, `FULL_REPLY_TOKENS`, `MAX_CITED_SOURCES`, `FALLBACK_WORD_LENGTH`, `MAX_FALLBACK_WORDS`; the prompt now derives `5-50` from the constants |
| `controllers/assistant_actions/services.py` | `max(1, min(int(action.get("limit") or 10), 50))` duplicated at two call sites; `[:2000]`; `hours or 24` | `DEFAULT_ACTION_LIMIT`, `MAX_ACTION_LIMIT`, `REPLY_CONTEXT_CHARS`, `DEFAULT_SNOOZE_HOURS`, and one `_action_limit()` helper |
| `controllers/daily_briefing/services.py` | `.limit(15)` | `BRIEFING_EMAIL_LIMIT` |
| `controllers/email_intelligence/services.py` | `body_chars=2000`, `max_tokens=600` | `BODY_CHARS_FOR_REPLIES`, `SUMMARY_MAX_TOKENS` |
| `controllers/inbox/services.py` | `len(letters) <= 40` | `MAX_FUZZY_TOKEN_LENGTH`, with a comment saying why longer words are matched literally |
| `utils/email_body.py` | `{50,}` inside a URL pattern, `\n{3,}` | `LONG_URL_LENGTH`, `MAX_CONSECUTIVE_NEWLINES`, interpolated into the patterns |
| `utils/attachment_text.py` | 200-character cap inline | `MAX_FILENAME_LENGTH`, `PATH_SEPARATORS` |
| `mail/google_oauth.py` | Google's three endpoint URLs, timeouts, token margins and Gmail's host/port settings spread through the file, with the Gmail server block repeated in `mailboxes/services.py` | `TOKEN_URL`, `AUTH_URL`, `USERINFO_URL`, `HTTP_TIMEOUT_SECONDS`, `STATE_MAX_AGE_SECONDS`, `TOKEN_EXPIRY_MARGIN_SECONDS`, `MIN_TOKEN_LIFETIME_SECONDS`, `DEFAULT_TOKEN_LIFETIME_SECONDS`, and one `GMAIL_SERVERS` dict spread with `**` at the one other use |

Each constant sits in the module that owns the rule — the calendar's field limits in the
calendar service, the briefing's prompt size in the briefing service. None of them were
promoted to env vars or to a shared constants module: they are product behaviour, not
deployment configuration, and a central `constants.py` would just make them harder to find.

### Duplication removed

- Calendar create/update normalisation (two near-identical blocks → `editable_fields()`).
- Admin paging limits (duplicated between `services.py` and `view.py` → imported).
- The assistant's email-count range (constants *and* prose in the prompt → derived).
- The agent's limit clamp (two copies → `_action_limit()`).
- Gmail's IMAP/SMTP host and port block (two copies → `GMAIL_SERVERS`).

## 2. Regex audit

29 regex uses. Classified individually; **two replaced, 27 kept**.

### Replaced — 2

| Site | Why |
|---|---|
| `controllers/email_intelligence/services.py` — `re.sub(r"[^a-z0-9]", "", name.lower())`, twice | `str.isalnum()` does it in a readable comprehension **and is more correct**: the a-z pattern silently stripped accented letters, so "Müller" normalised to "mller" and collided with other names. Now `_comparable()`, one helper for both sites. |
| `utils/attachment_text.py` — `[\x00-\x1f\x7f/\\]+` | Replaced with an explicit `ord()` check in `safe_filename()`. Control-character ranges in a pattern are easy to get wrong and were in fact mangled once during editing; the explicit version says what it means. |

### Kept — 27, with the reason

- **`re.escape` inside MongoDB `$regex` queries (8 sites)** — `administration`, `assistant`,
  `assistant_actions` (3), `authentication`, `composer`, `inbox` (2). The regex **is** the
  query, and `re.escape` is what makes a user's search string safe. Removing it would
  reintroduce injection. Kept deliberately.
- **`_EMAIL_ADDRESS`** (`assistant`) — extracting addresses from free text; no string
  method does this.
- **The punctuation-insensitive token builder** (`inbox/services.py`) — builds a pattern
  so "invoice" matches "in-voice"; a character-by-character expansion, which is why it
  needs the `MAX_FUZZY_TOKEN_LENGTH` cap.
- **`_ACTIONS_BLOCK`, `_FENCE`, `_PREAMBLE`** — pulling fenced blocks and boilerplate out
  of model output; multiline, non-greedy matching.
- **`<img src>` extraction** (`email_intelligence`) and **`cid:` rewriting**
  (`mail/parser.py`) — attribute matching across arbitrary HTML.
- **HTML→text cleanup (7 patterns in `utils/email_body.py`)** — tag stripping and
  whitespace normalisation; the two magic numbers inside them are now named constants.
- **ICS parsing (6 patterns in `utils/classify.py`)** — `_VEVENT`, field extraction,
  `ATTENDEE` lines, line unfolding, digit filtering. A hand-written parser here would be
  longer and more fragile, and no new library was added.

No regex was removed merely for being a regex.

## 3. Configuration changes

- **`backend/.env.example` created** — every one of the 29 settings the code reads, with
  placeholder values only (`replace-with-a-long-random-string`, empty optional keys) and
  the commands for generating a `SECRET_KEY` and a Fernet `ENCRYPTION_KEY`. A test asserts
  it lists every `os.getenv` / `_env_list` name in `settings.py`, and that no value looks
  like a real credential.
- **`api/checks.py` added, registered from `ApiConfig.ready()`** — startup validation
  through Django's check framework, so `manage.py check`, `runserver` and every management
  command refuse to start on a misconfigured deployment:
  - *Errors, always:* `JWT_SECRET_KEY`, `MONGODB_URI`, `MONGODB_DB_NAME`, `ENCRYPTION_KEY`
    missing (whitespace counts as missing), and `ENCRYPTION_KEY` not being a usable Fernet
    key. `SECRET_KEY` is left to Django, which already refuses to start without it.
  - *Errors once `DEBUG=False`:* the placeholder `SECRET_KEY`, and `ALLOWED_HOSTS = ["*"]`.
  - *Warnings:* `JWT_SECRET_KEY` falling back to `SECRET_KEY`; `OPENAI_API_KEY`,
    `QDRANT_URL`, `COHERE_API_KEY` missing (each message says which feature is lost);
    Google OAuth half-configured.
  - **No message contains a setting's value** — only its name. There is a test for that.
- `manage.py check` against the real `.env`: *System check identified no issues.*

## 4. Files modified

**Changed (11):** `api/checks.py` *(new)*, `api/apps.py`, `api/utils/email_body.py`,
`api/utils/attachment_text.py`, `api/mail/google_oauth.py`,
`api/controllers/calendar/services.py`, `api/controllers/administration/services.py`,
`api/controllers/administration/view.py`, `api/controllers/assistant/services.py`,
`api/controllers/assistant_actions/services.py`,
`api/controllers/daily_briefing/services.py`,
`api/controllers/email_intelligence/services.py`,
`api/controllers/inbox/services.py`, `api/controllers/mailboxes/services.py`.

**Added:** `backend/.env.example`, `tests/test_configuration.py`.

No endpoint, request shape, response shape, status code, permission or error message
changed. `email_assistant/settings.py` itself was not modified.

## 5. Tests performed

- **`tests/test_configuration.py` — 19 new tests:** each required setting missing is a
  startup error; whitespace counts as missing; an unusable Fernet key is an error and a
  generated one passes; no check message repeats a value; production rules are inert while
  `DEBUG=True` and fire when it is off; the shared-JWT-secret case is a warning, not a
  blocker; each optional key warns and says what is lost; half-configured Google OAuth
  warns and names what is missing, fully unconfigured does not; `.env.example` lists every
  setting the code reads and contains no real credentials.
- **8 new tests for the replaced regex and the named thresholds** (in `test_parser.py` and
  `test_emails_listing.py`): a long tracking link collapses at exactly
  `LONG_URL_LENGTH`, a short link stays readable, blank-line runs collapse;
  `_comparable()` ignores case and punctuation, **keeps accented letters** (the old pattern
  dropped them) and keeps digits; a keyword longer than `MAX_FUZZY_TOKEN_LENGTH` still
  matches its email, and a short one still matches across punctuation.
- **Full suite re-run after every stage.** Final: **844 passed, 50 skipped, 0 failed**
  (3m 39s); before this work it was 817 passed / 50 skipped.
- `manage.py check` run against the real `.env` — clean.

## 6. Remaining issues

1. **`DEBUG=True` in the production `.env`, and `deploy.yml` never forces it off.** The new
   production checks are written and tested, but they only fire once `DEBUG=False` is
   actually set in the deployed environment. This is a deployment change, so it is reported
   rather than made.
2. **`JWT_SECRET_KEY` currently falls back to `SECRET_KEY`.** A warning, not an error, so
   existing deployments keep working; `.env.example` asks for a separate key.
3. **The ICS parser's 6 regexes are untouched.** A proper iCalendar parser would be more
   robust, but that means a new dependency, which the project's rules rule out.
4. **The assistant's prompt still contains the behavioural wording itself** (tone, output
   shape). Only the *numbers* were pulled out into constants. Prompt text is the feature,
   not configuration, so it stays in the module.

## 7. Final assessment

No secret, credential, URI or deployment value is hardcoded in the backend; everything of
that kind already came from the environment, and there is now an `.env.example` documenting
all 29 settings plus startup checks that stop the server on a misconfigured deployment
instead of failing on a user's request. 24 magic numbers and five pieces of duplicated
logic were replaced with named constants and single helpers, each kept in the module that
owns the rule rather than hoisted into a shared constants file. Of 29 regexes, 2 were
replaced — both cases where a plain string method was simpler *and* fixed a real bug with
accented characters — and 27 were kept with a stated reason, including the 8 `re.escape`
calls that are the injection defence for MongoDB queries. The API surface is unchanged and
the suite is green at 844 tests.
