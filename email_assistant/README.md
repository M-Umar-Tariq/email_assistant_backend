# Smart Mail AI — backend

Django REST API. All data lives in MongoDB (accessed with PyMongo); Qdrant stores only
embedding vectors for semantic search. There is no SQL database and no ORM.

## Running it

```bash
pip install -r requirements.txt       # add -r requirements-dev.txt for the tests
python manage.py check
python manage.py runserver
```

Configuration comes from `.env` (see `email_assistant/settings.py` for every variable).
On start-up the server runs idempotent maintenance: it creates indexes, backfills fields
added by newer versions, and clears sync locks left by a crash.

One-time migration for mailboxes synced by an older version:

```bash
python manage.py migrate_email_content
```

## Tests

```bash
python -m pytest
```

355 tests, no network and no database required: MongoDB, Qdrant, OpenAI, Cohere, IMAP and
SMTP are all replaced by in-memory fakes (`tests/fakes.py`). The fakes stand in for the
*clients*, so the real parsing, batching and error handling still runs.

## Layout

```
api/
├── authentication.py   JWT tokens, @jwt_required / @admin_required
├── http.py             request helpers and error responses
├── exceptions.py       every error rendered as JSON
├── urls.py             where each controller is mounted
├── controllers/        the HTTP surface — see below
├── emails/             shared email domain
│   ├── queries.py      the folder rules every listing and count uses
│   ├── store.py        find, flag, move, snooze and delete email
│   ├── serialization.py  email document -> API response
│   └── bodies.py        HTML bodies, kept out of the listing documents
├── mail/               talking to mail servers
│   ├── imap.py / smtp.py / google_oauth.py
│   ├── parser.py       raw message -> fields
│   ├── threads.py      conversation grouping
│   ├── sync.py         INBOX synchronisation
│   └── enrich.py       labels, priority, meetings and embeddings for new mail
└── utils/              llm, embedding, rerank, classify, vector_store, ai_context, …
```

Every controller holds exactly three files:

| File | Contains |
| --- | --- |
| `services.py` | business logic, database work, calls to external services |
| `view.py` | request handling, input validation, response shaping |
| `url.py` | that controller's routes |

| Controller | Responsibility |
| --- | --- |
| `authentication` | register, log in, tokens, profile, delete account |
| `mailboxes` | connect/edit/remove a mailbox, Google sign-in, run a sync |
| `inbox` | list, filter, count and open email; download attachments |
| `email_actions` | read/star flags, labels, folder moves, snooze, bulk actions, delete |
| `outbox` | send, reply and forward |
| `meeting_suggestions` | meetings detected in email, awaiting the user's approval |
| `calendar` | calendar meetings and conflict detection |
| `daily_briefing` | the dashboard summary |
| `analytics` | volume, senders and label charts |
| `assistant` | the conversational assistant (`/ai/ask/`, `/agent/chat/`) |
| `assistant_actions` | carrying out actions the user approved |
| `email_intelligence` | AI for one email: questions, instant replies, thread summary, inbox filter |
| `user_profile` | the profile learned from a user's mail |
| `composer` | drafting, rewriting, proofreading, contact history |
| `search` | semantic search |
| `settings` | preferences, label rules, re-labelling |
| `feedback` | product feedback |
| `administration` | admin dashboard and user management |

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
to a few thousand, slower beyond. Content search at scale is what `/api/search/`
(semantic search over Qdrant) is for. Adding a MongoDB text index would make the filter
fast but would stop partial words from matching.
