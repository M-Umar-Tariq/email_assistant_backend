"""In-memory stand-ins for the external services the backend talks to.

These replace the *clients* (OpenAI, Cohere, IMAP, SMTP), not our own functions, so the
tests still exercise the real parsing, batching and error handling in `api.utils` and
`api.mail`.
"""

import re
from email.message import EmailMessage
from email.utils import format_datetime
from types import SimpleNamespace

EMBEDDING_SIZE = 1536


# ── OpenAI ───────────────────────────────────────────────────────────────────

class FakeOpenAI:
    """Scripted chat completions and deterministic embeddings.

    `script` maps a substring of the system prompt to either a string or a callable
    `(system_prompt, user_message) -> str`. The first match wins; `calls` records
    everything for assertions.
    """

    def __init__(self):
        self.script: dict = {}
        self.calls: list[dict] = []
        self.embed_calls: list[list[str]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))
        self.embeddings = SimpleNamespace(create=self._embed_create)

    # -- chat --
    def _chat_create(self, model, messages, temperature=0.7, max_tokens=None, response_format=None, **_):
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if isinstance(user, list):  # vision request
            user = " ".join(part.get("text", "") for part in user if isinstance(part, dict))
        self.calls.append({"model": model, "system": system, "user": user, "messages": messages})
        content = self._reply_for(system, user, bool(response_format))
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def _reply_for(self, system: str, user: str, wants_json: bool) -> str:
        for marker, reply in self.script.items():
            if marker in system:
                return reply(system, user) if callable(reply) else reply
        return self._default_reply(system, user, wants_json)

    @staticmethod
    def _items_in(user_message: str) -> int:
        return len(re.findall(r"^\s*\[\d+\]", user_message, re.MULTILINE))

    def _default_reply(self, system: str, user: str, wants_json: bool) -> str:
        count = self._items_in(user)
        if "labeling assistant" in system:
            return "[" + ", ".join(["[]"] * count) + "]"
        if "priority classifier" in system:
            return "[" + ", ".join(['{"priority": "medium"}'] * count) + "]"
        if "extract concretely scheduled meetings" in system:
            return "[" + ", ".join(["null"] * count) + "]"
        if "You route messages" in system:
            return '{"intent": "email", "plan": {"mode": "recent", "limit": 10}}'
        if "search box into filters" in system:
            return '{"summary": "", "response": "Nothing to filter."}'
        if "summarise today" in system.lower():
            return '{"summaries": []}'
        if "understanding people" in system:
            return "{}"
        if "proofreader" in system:
            return "[]"
        if "3 short alternative replies" in system:
            return "[]"
        return "{}" if wants_json else "Test answer."

    # -- embeddings --
    def _embed_create(self, input, model, **_):
        texts = list(input)
        self.embed_calls.append(texts)
        return SimpleNamespace(data=[SimpleNamespace(embedding=embed(text)) for text in texts])


def embed(text: str) -> list[float]:
    """Bag-of-words hashing: texts sharing words end up close together."""
    vector = [0.0] * EMBEDDING_SIZE
    for word in re.findall(r"\w+", (text or "").lower()):
        vector[hash(word) % EMBEDDING_SIZE] += 1.0
    norm = sum(value * value for value in vector) ** 0.5 or 1.0
    return [value / norm for value in vector]


# ── Cohere ───────────────────────────────────────────────────────────────────

class FakeCohere:
    """Reranks by counting query words present in each document."""

    def __init__(self):
        self.calls: list[dict] = []

    def rerank(self, model, query, documents, top_n):
        self.calls.append({"query": query, "documents": documents, "top_n": top_n})
        words = set(re.findall(r"\w+", query.lower()))
        scored = []
        for index, document in enumerate(documents):
            found = set(re.findall(r"\w+", document.lower()))
            scored.append((index, len(words & found) / (len(words) or 1)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        results = [SimpleNamespace(index=i, relevance_score=s) for i, s in scored[:top_n]]
        return SimpleNamespace(results=results)


# ── IMAP ─────────────────────────────────────────────────────────────────────

class FakeFolder:
    def __init__(self, flags=()):
        self.flags = tuple(flags)
        self.messages: dict[int, list] = {}  # uid -> [raw bytes, set of flags]
        self.uid_next = 1


class FakeImapServer:
    """A tiny IMAP server: folders with special-use flags, messages, UIDs and flags."""

    GMAIL_FOLDERS = {
        "INBOX": (),
        "[Gmail]/Sent Mail": (b"\\Sent",),
        "[Gmail]/Trash": (b"\\Trash",),
        "[Gmail]/Spam": (b"\\Junk",),
        "[Gmail]/All Mail": (b"\\All",),
    }

    def __init__(self):
        self.reset()

    def reset(self, folders: dict | None = None) -> None:
        self.uidvalidity = 1
        self.password = "app-password"
        self.logins = 0
        self.fetch_calls: list[list[int]] = []
        self.folders = {name: FakeFolder(flags) for name, flags in (folders or self.GMAIL_FOLDERS).items()}

    def deliver(self, raw: bytes, folder: str = "INBOX", flags=()) -> int:
        target = self.folders[folder]
        uid = target.uid_next
        target.uid_next += 1
        target.messages[uid] = [raw, set(flags)]
        return uid

    def find(self, folder: str, message_id: str) -> int | None:
        pattern = re.compile(rb"^Message-ID:\s*" + re.escape(message_id.encode()), re.MULTILINE | re.IGNORECASE)
        for uid, (raw, _flags) in self.folders[folder].messages.items():
            if pattern.search(raw):
                return uid
        return None

    def flags_of(self, folder: str, message_id: str) -> set:
        uid = self.find(folder, message_id)
        return self.folders[folder].messages[uid][1] if uid else set()


class FakeIMAPClient:
    """Implements the subset of imapclient used by `api.mail.imap`."""

    server: FakeImapServer = None  # set by the test fixture

    def __init__(self, host, port=993, ssl=True, timeout=None):
        self.selected: FakeFolder | None = None
        self.selected_name = ""
        self.readonly = False

    def starttls(self):
        pass

    def login(self, username, password):
        if password != self.server.password:
            raise Exception("[AUTHENTICATIONFAILED] Invalid credentials (Failure)")
        self.server.logins += 1

    def oauth2_login(self, username, token):
        self.server.logins += 1

    def logout(self):
        pass

    def list_folders(self):
        return [(folder.flags, b"/", name) for name, folder in self.server.folders.items()]

    def select_folder(self, name, readonly=False):
        self.selected = self.server.folders[name]
        self.selected_name = name
        self.readonly = readonly
        return {
            b"UIDVALIDITY": self.server.uidvalidity,
            b"UIDNEXT": self.selected.uid_next,
            b"EXISTS": len(self.selected.messages),
        }

    def search(self, criteria):
        if criteria == ["ALL"]:
            return sorted(self.selected.messages)
        if criteria[:2] == ["HEADER", "Message-ID"]:
            uid = self.server.find(self.selected_name, criteria[2])
            return [uid] if uid else []
        raise NotImplementedError(criteria)

    def fetch(self, uids, items):
        self.server.fetch_calls.append(list(uids))
        result = {}
        for uid in uids:
            if uid not in self.selected.messages:
                continue
            raw, flags = self.selected.messages[uid]
            data = {b"FLAGS": tuple(flags)}
            if "BODY.PEEK[]" in items:
                data[b"BODY[]"] = raw
            if "RFC822.SIZE" in items:
                data[b"RFC822.SIZE"] = len(raw)
            result[uid] = data
        return result

    def add_flags(self, uids, flags):
        for uid in uids:
            self.selected.messages[uid][1].update(flags)

    def remove_flags(self, uids, flags):
        for uid in uids:
            self.selected.messages[uid][1].difference_update(flags)

    def move(self, uids, target):
        for uid in uids:
            raw, flags = self.selected.messages.pop(uid)
            self.server.deliver(raw, target, flags)

    def append(self, folder, raw, flags=()):
        self.server.deliver(raw if isinstance(raw, bytes) else raw.encode(), folder, flags)


# ── SMTP ─────────────────────────────────────────────────────────────────────

class FakeSMTPRegistry:
    def __init__(self):
        self.sent: list[EmailMessage] = []
        self.refuse: dict = {}
        self.password = "app-password"


class FakeSMTP:
    registry: FakeSMTPRegistry = None  # set by the test fixture

    def __init__(self, host, port, timeout=None):
        pass

    def starttls(self):
        pass

    def login(self, username, password):
        if password != self.registry.password:
            import smtplib

            raise smtplib.SMTPAuthenticationError(535, b"bad credentials")

    def docmd(self, *args):
        return 235, b"accepted"

    def send_message(self, msg):
        self.registry.sent.append(msg)
        return dict(self.registry.refuse)

    def quit(self):
        pass


# ── Message building ─────────────────────────────────────────────────────────

def make_message(message_id: str, sender: str, subject: str, body: str, date,
                 to: str = "me@example.com", cc: str | None = None, in_reply_to: str | None = None,
                 references: str | None = None, html: str | None = None,
                 attachments: list[tuple] = (), inline_images: list[tuple] = (),
                 ics: str | None = None, charset: str = "utf-8") -> bytes:
    """Build a raw message. `attachments`/`inline_images`: (filename, bytes, content_type[, cid])."""
    msg = EmailMessage()
    msg["Message-ID"] = message_id
    msg["From"] = sender
    msg["To"] = to
    if cc:
        msg["Cc"] = cc
    msg["Subject"] = subject
    msg["Date"] = format_datetime(date)
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
    if references or in_reply_to:
        msg["References"] = references or in_reply_to
    msg.set_content(body, charset=charset)
    if html:
        msg.add_alternative(html, subtype="html")
    for item in list(attachments) + list(inline_images):
        filename, data, content_type = item[0], item[1], item[2]
        cid = item[3] if len(item) > 3 else None
        maintype, _, subtype = content_type.partition("/")
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=filename)
        if cid:
            msg.get_payload()[-1].add_header("Content-ID", f"<{cid}>")
    if ics:
        msg.add_attachment(ics.encode(), maintype="text", subtype="calendar", filename="invite.ics")
    return msg.as_bytes()
