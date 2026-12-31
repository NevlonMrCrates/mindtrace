import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from analysis.claude_chat_extract import extract_claude_chats
from analysis.extraction_class import ChatExtractor
import load_extracted_chats


class ExtractionTests(unittest.TestCase):
    def test_extracts_uuid_named_files_and_normalizes_roles(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            archive = temp / "export.zip"
            export = [
                {
                    "uuid": "chat-123",
                    "name": "Test chat",
                    "created_at": "2026-01-01T12:00:00Z",
                    "chat_messages": [
                        {
                            "uuid": "message-1",
                            "sender": "human",
                            "text": "Hello",
                            "created_at": "2026-01-01T12:01:00Z",
                        },
                        {
                            "uuid": "message-2",
                            "sender": "assistant",
                            "content": [
                                {"type": "text", "text": "Hello"},
                                {"type": "text", "text": "back"},
                            ],
                        },
                    ],
                }
            ]

            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("conversations.json", json.dumps(export))

            out_dir = temp / "extracted"
            saved = ChatExtractor().claude_extract(archive, out_dir)

            self.assertEqual([path.name for path in saved], ["chat-123.json"])
            chat = json.loads(saved[0].read_text(encoding="utf-8"))
            self.assertEqual(chat["messages"][0]["role"], "user")
            self.assertEqual(chat["messages"][1]["content"], "Hello\nback")
            self.assertEqual(chat["messages"][0]["sent_at"], "2026-01-01T12:01:00Z")

    def test_chatgpt_zip_export_normalizes_mapping_messages_in_timestamp_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            archive = temp / "chatgpt.zip"
            export = [
                {
                    "conversation_id": "chatgpt-123",
                    "title": "Mapping export",
                    "create_time": 1767268800,
                    "mapping": {
                        "assistant-node": {
                            "message": {
                                "id": "assistant-message",
                                "author": {"role": "assistant"},
                                "create_time": 1767268860,
                                "content": {"content_type": "text", "parts": ["Reply"]},
                            }
                        },
                        "user-node": {
                            "message": {
                                "id": "user-message",
                                "author": {"role": "user"},
                                "create_time": 1767268800,
                                "content": {"content_type": "text", "parts": ["Question"]},
                            }
                        },
                    },
                }
            ]
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("account/export/conversations.json", json.dumps(export))

            saved = ChatExtractor("chatgpt").extract(archive, temp / "extracted")
            chat = json.loads(saved[0].read_text(encoding="utf-8"))

            self.assertEqual(saved[0].name, "chatgpt-123.json")
            self.assertEqual([message["role"] for message in chat["messages"]], ["user", "assistant"])
            self.assertEqual([message["content"] for message in chat["messages"]], ["Question", "Reply"])
            self.assertEqual(chat["messages"][0]["uuid"], "user-message")
            self.assertEqual(chat["created_at"], "2026-01-01T12:00:00Z")

    def test_gemini_takeout_json_file_extracts_prompt_and_available_response(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source = temp / "My Activity.json"
            source.write_text(
                json.dumps(
                    [
                        {
                            "title": "Asked Gemini: Summarize this",
                            "time": "2026-03-01T09:30:00Z",
                            "details": [
                                {"name": "Prompt", "value": "Summarize this"},
                                {"name": "Response", "value": "A concise summary."},
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )

            saved = ChatExtractor("gemini").extract(source, temp / "extracted")
            chat = json.loads(saved[0].read_text(encoding="utf-8"))

            self.assertEqual(len(saved), 1)
            self.assertEqual(chat["title"], "Asked Gemini: Summarize this")
            self.assertEqual([message["role"] for message in chat["messages"]], ["user", "assistant"])
            self.assertEqual(
                [message["content"] for message in chat["messages"]],
                ["Summarize this", "A concise summary."],
            )
            self.assertEqual(chat["messages"][0]["sent_at"], "2026-03-01T09:30:00Z")


class FakeCursor:
    def __init__(self):
        self.executions = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def execute(self, sql, params):
        self.executions.append((sql, params))

    def fetchone(self):
        return (42,)


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def cursor(self):
        return self._cursor


class LoaderTests(unittest.TestCase):
    def test_loader_normalizes_utc_and_skips_empty_messages(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            (folder / "chat.json").write_text(
                json.dumps(
                    {
                        "title": "UTC test",
                        "messages": [
                            {
                                "role": "user",
                                "content": "   ",
                                "sent_at": "2026-01-01T12:00:00",
                            },
                            {
                                "role": "assistant",
                                "content": "Hello",
                                "sent_at": "2026-01-01T12:01:00+02:00",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            cursor = FakeCursor()
            connection = FakeConnection(cursor)
            with patch.object(load_extracted_chats, "get_connection", return_value=connection):
                counts = load_extracted_chats.load_folder(folder, upload_id=7)

            self.assertEqual(counts, (1, 1, 0))
            conversation_insert = cursor.executions[0][1]
            message_insert = cursor.executions[-1][1]
            self.assertEqual(conversation_insert[3], "mindtrace-file-chat")
            self.assertEqual(conversation_insert[4].tzinfo, load_extracted_chats.timezone.utc)
            self.assertEqual(message_insert[2], "Hello")
            self.assertEqual(message_insert[4], "mindtrace-import-1")
            self.assertEqual(message_insert[3].tzinfo, load_extracted_chats.timezone.utc)

    def test_loader_skips_bad_json_and_upserts_messages(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            (folder / "bad.json").write_text("{bad", encoding="utf-8")
            (folder / "chat.json").write_text(
                json.dumps(
                    {
                        "uuid": "chat-123",
                        "title": "Test",
                        "created_at": "2026-01-01T12:00:00Z",
                        "messages": [
                            {
                                "uuid": "message-1",
                                "role": "human",
                                "content": "Hello",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            cursor = FakeCursor()
            connection = FakeConnection(cursor)
            with patch.object(load_extracted_chats, "get_connection", return_value=connection):
                counts = load_extracted_chats.load_folder(folder, upload_id=7)

            self.assertEqual(counts, (1, 1, 1))
            message_insert = cursor.executions[-1]
            self.assertIn("ON CONFLICT (conversation_id, external_id)", message_insert[0])
            self.assertEqual(message_insert[1][1], "user")
            self.assertEqual(message_insert[1][2], "Hello")


if __name__ == "__main__":
    unittest.main()
