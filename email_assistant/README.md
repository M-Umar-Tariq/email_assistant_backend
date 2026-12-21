# Smart Mail AI — backend

Django REST API. All data lives in MongoDB (accessed with PyMongo); Qdrant stores
embedding vectors for the AI assistant. There is no SQL database and no ORM.

## Running it

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python manage.py check
python manage.py runserver
```

`requirements.txt` pins runtime **and** test dependencies (pytest, mongomock, etc.) so one install is enough for the API and `python -m pytest`.

Configuration comes from `.env` (see `email_assistant/settings.py` for every variable).
On start-up the server runs idempotent maintenance: it creates indexes, backfills fields
added by newer versions, and clears sync locks left by a crash.

## Tests

```bash
python -m pytest
```

No network and no database required: MongoDB, Qdrant, OpenAI, Cohere, IMAP and
SMTP are all replaced by in-memory fakes (`tests/fakes.py`). The fakes stand in for the
*clients*, so the real parsing, batching and error handling still runs.

## Layout

```
api/
├── apps.py             start-up maintenance and environment checks
├── urls.py             where each controller is mounted
├── http.py             request helpers shared by every view
├── exceptions.py       every error rendered as JSON
├── checks.py           Django system checks for configuration
└── controllers/        one package per feature
    ├── authentication/ JWT tokens and account routes (`jwt.py`)
    ├── administration/
    ├── mailboxes/      connect, sync, IMAP, SMTP, OAuth, parser, scheduler
    ├── mail/           list, organise, send; email queries, store, bodies
    ├── assistant/      chat, actions, per-email AI, learned profile, LLM
    ├── compose/        draft, rewrite, proofread, contact history
    ├── calendar/       meetings and suggestions found in email
    ├── insights/       analytics charts and the daily briefing
    ├── settings/
    └── feedback/
```

A controller's HTTP surface is `view.py`, `services.py`, `dal.py` and one `urls.py`. A subsystem that is large enough to name on its own stays a separate module in that package (for example `mailboxes/sync.py`, `assistant/actions.py`, `mail/sending.py`). When one feature serves more than one URL prefix, every path is still listed in that single `urls.py`.

| Controller | Responsibility |
| --- | --- |
| `authentication` | register, log in, tokens, profile, delete account |
| `administration` | admin dashboard and user management |
| `mailboxes` | connect, edit, remove and sync a mailbox, including Google sign-in |
| `mail` | list, filter, open, organise and send email |
| `assistant` | conversational assistant, approved actions, per-email AI, learned profile |
| `compose` | drafting, rewriting, proofreading, contact history |
| `calendar` | calendar meetings and meeting suggestions found in email |
| `insights` | volume, senders, label charts and the daily briefing |
| `settings` | preferences, label rules, re-labelling |
| `feedback` | product feedback |

Several controllers share a URL prefix (everything about email is under `/api/emails/`),
so the client-facing API is unchanged by how the code is organised.

## How email is stored

`email_metadata` holds one document per conversation: headers, plain-text body, flags,
labels and the replies belonging to that conversation. It stays small (~3 KB per
document) so folder listings and counts are served from an index.

* `state` is a single field — `inbox`, `sent`, `archived`, `trashed` or `spam` — so an
  email is always in exactly one folder. Starring and snoozing are separate from it.
* HTML bodies live in `email_bodies`, read only when someone opens an email. They are by
  far the largest part of a message (often tens of kilobytes, since inline images are
  embedded) and are not needed to list mail.
* `email_attachments` holds attachment bytes, one document per attachment.
* `deleted_messages` records what the user permanently deleted, so a later sync does not
  import it again.

## Known limit

The inbox keyword filter runs a regular-expression scan so that partial words match
(searching "ebike" finds "E-Bike"). That scans the emails in the current folder: fine up
to a few thousand, slower beyond. Adding a MongoDB text index would make the filter
fast but would stop partial words from matching.
