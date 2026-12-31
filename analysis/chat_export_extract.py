import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

try:
    from .claude_chat_extract import extract_claude_chats
except ImportError:
    from claude_chat_extract import extract_claude_chats


_PLATFORMS = {"chatgpt", "claude", "gemini"}


def _safe_filename_uuid(conversation_uuid: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", conversation_uuid):
        return conversation_uuid
    digest = hashlib.sha256(conversation_uuid.encode("utf-8")).hexdigest()
    return f"uuid-{digest[:24]}"


def _fallback_uuid(platform: str, chat: dict, index: int) -> str:
    identity = {
        "title": chat.get("title") or chat.get("name") or f"untitled_{index}",
        "created_at": chat.get("created_at") or chat.get("create_time"),
        "index": index,
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return f"{platform}-fallback-{digest[:24]}"


def _read_export(source: Path, platform: str):
    if zipfile.is_zipfile(source):
        with zipfile.ZipFile(source, "r") as archive:
            members = [
                info
                for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".json")
            ]
            candidates = {
                "claude": ("conversations.json",),
                "chatgpt": ("conversations.json", "conversation.json"),
                "gemini": (
                    "conversations.json",
                    "gemini_conversations.json",
                    "gemini apps/my activity.json",
                    "my activity.json",
                    "activity.json",
                ),
            }[platform]
            selected = None
            for name in candidates:
                matches = [
                    info
                    for info in members
                    if info.filename.replace("\\", "/").lower().endswith(name)
                ]
                if matches:
                    selected = matches[0]
                    break
            if selected is None and len(members) == 1:
                selected = members[0]
            if selected is None:
                raise ValueError(
                    f"{platform} export archive does not contain a recognized JSON conversation file"
                )
            contents = archive.read(selected)
    else:
        contents = source.read_bytes()
    return json.loads(contents.decode("utf-8-sig"))


def _as_conversations(payload):
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        raise ValueError("Conversation export must contain a JSON object or list")
    for key in ("conversations", "chats", "threads"):
        conversations = payload.get(key)
        if isinstance(conversations, list):
            return conversations
    if any(isinstance(payload.get(key), list) for key in ("messages", "mapping", "chat_messages", "turns")):
        return [payload]
    raise ValueError("Conversation export does not contain a recognized conversation list")


def _text(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(part for part in (_text(item) for item in value) if part)
    if isinstance(value, dict):
        for key in ("text", "parts", "content"):
            if key in value:
                return _text(value[key])
    return ""


def _timestamp(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        return value
    return None


def _message_role(value):
    if not isinstance(value, str):
        return None
    role = value.lower()
    if role in {"human", "user"}:
        return "user"
    if role in {"assistant", "model", "gemini"}:
        return "assistant"
    if role == "system":
        return "system"
    return None


def _normalized_message(message: dict, role=None):
    author = message.get("author")
    if isinstance(author, dict):
        author = author.get("role")
    role = _message_role(role or author or message.get("role") or message.get("sender"))
    if role is None:
        return None
    content = message.get("content")
    if content is None:
        content = message.get("text")
    return {
        "uuid": message.get("uuid") or message.get("id"),
        "role": role,
        "content": _text(content),
        "sent_at": _timestamp(
            message.get("sent_at")
            or message.get("created_at")
            or message.get("create_time")
            or message.get("timestamp")
        ),
    }


def _chatgpt_messages(chat):
    direct_messages = chat.get("messages")
    if isinstance(direct_messages, list):
        return [
            normalized
            for message in direct_messages
            if isinstance(message, dict)
            for normalized in [_normalized_message(message)]
            if normalized is not None
        ]

    mapping = chat.get("mapping")
    if not isinstance(mapping, dict):
        return []
    ordered = []
    for insertion_order, node in enumerate(mapping.values()):
        if not isinstance(node, dict) or not isinstance(node.get("message"), dict):
            continue
        message = node["message"]
        normalized = _normalized_message(message)
        if normalized is None:
            continue
        timestamp = message.get("create_time")
        try:
            sort_time = float(timestamp)
        except (TypeError, ValueError):
            sort_time = float("inf")
        ordered.append((sort_time, insertion_order, normalized))
    ordered.sort(key=lambda item: (item[0], item[1]))
    return [message for _, _, message in ordered]


def _gemini_activity_messages(chat):
    details = chat.get("details")
    detail_values = {}
    if isinstance(details, list):
        for detail in details:
            if isinstance(detail, dict) and isinstance(detail.get("name"), str):
                detail_values[detail["name"].strip().lower()] = detail.get("value")

    prompt = next(
        (
            value
            for key in ("prompt", "query", "user prompt", "user input")
            if (value := detail_values.get(key) or chat.get(key.replace(" ", "_")))
        ),
        None,
    )
    response = next(
        (
            value
            for key in ("response", "answer", "assistant response", "model response")
            if (value := detail_values.get(key) or chat.get(key.replace(" ", "_")))
        ),
        None,
    )
    title = chat.get("title")
    if prompt is None and isinstance(title, str) and title.lower().startswith("asked gemini:"):
        prompt = title.partition(":")[2].strip()

    messages = []
    if prompt is not None:
        messages.append(
            {
                "uuid": None,
                "role": "user",
                "content": _text(prompt),
                "sent_at": _timestamp(chat.get("time") or chat.get("created_at")),
            }
        )
    if response is not None:
        messages.append(
            {
                "uuid": None,
                "role": "assistant",
                "content": _text(response),
                "sent_at": _timestamp(chat.get("time") or chat.get("created_at")),
            }
        )
    return messages


def _normalize_conversation(chat: dict, platform: str, index: int):
    title = chat.get("title") or chat.get("name")
    if not isinstance(title, str):
        title = None
    conversation_uuid = next(
        (
            value
            for key in ("uuid", "conversation_id", "conversationId", "chat_id", "chatId", "id")
            if isinstance((value := chat.get(key)), str) and value.strip()
        ),
        None,
    )
    if platform == "chatgpt":
        messages = _chatgpt_messages(chat)
    elif platform == "gemini":
        raw_messages = next(
            (
                chat.get(key)
                for key in ("messages", "turns", "chat_messages")
                if isinstance(chat.get(key), list)
            ),
            None,
        )
        if raw_messages is not None:
            messages = [
                normalized
                for message in raw_messages
                if isinstance(message, dict)
                for normalized in [_normalized_message(message)]
                if normalized is not None
            ]
        else:
            messages = _gemini_activity_messages(chat)
    else:
        raise ValueError(f"Unsupported chat export format: {platform}")
    return {
        "export_format": f"mindtrace_{platform}_v1",
        "title": title,
        "uuid": conversation_uuid or _fallback_uuid(platform, chat, index),
        "created_at": _timestamp(
            chat.get("created_at") or chat.get("create_time") or chat.get("time")
        ),
        "messages": messages,
    }


def extract_chat_export(
    input_path: str | Path,
    out_dir: str | Path = "extracted_chats",
    platform: str = "claude",
) -> list[Path]:
    """Normalize a supported platform export from a ZIP archive or JSON file."""
    platform = platform.strip().lower()
    if platform not in _PLATFORMS:
        raise ValueError(f"Unsupported chat export format: {platform}")
    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(f"Chat export not found: {source}")
    if platform == "claude":
        return extract_claude_chats(source, out_dir)

    conversations = _as_conversations(_read_export(source, platform))
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files = []
    for index, chat in enumerate(conversations, 1):
        if not isinstance(chat, dict):
            continue
        normalized = _normalize_conversation(chat, platform, index)
        filename = _safe_filename_uuid(normalized["uuid"])
        output_file = output_dir / f"{filename}.json"
        output_file.write_text(
            json.dumps(normalized, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        saved_files.append(output_file)
    return saved_files
