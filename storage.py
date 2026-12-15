"""图片索引存储层。

用一份独立的 SQLite 文件记录会话中出现过的图片元数据，不污染 AstrBot 主库。
所有阻塞的 sqlite 调用都通过 asyncio.to_thread 丢到线程池，避免卡住事件循环；
写操作通过线程锁串行化，避免群聊并发发图时触发 UNIQUE(umo, seq) 竞态冲突。

图片文件本身由 main.py 复制到插件数据目录后，把路径写进这里。
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_MIME_BY_SUFFIX = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    umo         TEXT    NOT NULL,
    seq         INTEGER NOT NULL,
    sender_id   TEXT    NOT NULL DEFAULT '',
    sender_name TEXT    NOT NULL DEFAULT '',
    file_path   TEXT    NOT NULL,
    file_hash   TEXT    NOT NULL DEFAULT '',
    caption     TEXT    NOT NULL DEFAULT '',
    mime_type   TEXT    NOT NULL DEFAULT 'image/jpeg',
    size        INTEGER NOT NULL DEFAULT 0,
    created_at  REAL    NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_images_umo_seq  ON images(umo, seq);
CREATE INDEX        IF NOT EXISTS idx_images_umo_time ON images(umo, created_at DESC);
CREATE INDEX        IF NOT EXISTS idx_images_time     ON images(created_at);
"""


@dataclass
class ImageRecord:
    """一条图片索引记录。"""

    id: int
    umo: str
    """会话标识，即 event.unified_msg_origin。"""

    seq: int
    """该会话内的图片序号，从 1 递增，供模型精确定位。"""

    sender_id: str
    file_path: str
    caption: str
    """同一次消息里伴随的文字，或紧随其后的补充文字，是关键词检索的主要依据。"""

    mime_type: str
    size: int
    created_at: float
    sender_name: str = ""
    file_hash: str = ""

    @property
    def time_str(self) -> str:
        return time.strftime("%m-%d %H:%M", time.localtime(self.created_at))

    @property
    def short_caption(self) -> str:
        cap = sanitize_caption(self.caption)
        if not cap:
            return "（无文字说明）"
        return cap if len(cap) <= 40 else cap[:40] + "…"

    @property
    def short_sender(self) -> str:
        name = sanitize_sender(self.sender_name)
        if not name:
            return ""
        return name if len(name) <= 16 else name[:16] + "…"


def guess_mime(path: str | Path) -> str:
    """按文件后缀猜 MIME 类型，猜不出按 jpeg 处理。"""
    return _MIME_BY_SUFFIX.get(Path(path).suffix.lower(), "image/jpeg")


# 消息链转成纯文本后，图片通常只剩下这类占位符；它们不是有效配文，
# 留在索引里只会让模型看到一屏「[图片]」，反而干扰判断。
_PLACEHOLDER_RE = re.compile(
    r"\[(?:图片|动画表情|表情|视频|文件|image|photo|sticker)\]", re.IGNORECASE
)
_CAPTION_MAX = 120
_SENDER_MAX = 32


def sanitize_caption(text: str) -> str:
    """清洗图片配文：去占位符、换行和控制字符，压缩空白并限长。

    配文来自用户消息，既会影响索引可读性，也可能被塞进提示词；
    统一在入库和展示两个环节调用，避免换行伪造索引行。
    """
    value = _PLACEHOLDER_RE.sub(" ", text or "")
    value = " ".join(value.split())
    return value[:_CAPTION_MAX]


def sanitize_sender(text: str) -> str:
    """清洗发送者昵称：压成单行并限长，避免注入换行。"""
    value = " ".join((text or "").split())
    return value[:_SENDER_MAX]


class ImageStore:
    """会话历史图片的元数据索引。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()

    # ------------------------------------------------------------------ 底层

    @contextmanager
    def _session(self):
        """取得一个连接，正常退出提交、异常回滚、最终关闭。"""
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _to_record(row: sqlite3.Row) -> ImageRecord:
        keys = row.keys()
        return ImageRecord(
            id=row["id"],
            umo=row["umo"],
            seq=row["seq"],
            sender_id=row["sender_id"],
            sender_name=row["sender_name"] if "sender_name" in keys else "",
            file_path=row["file_path"],
            file_hash=row["file_hash"] if "file_hash" in keys else "",
            caption=row["caption"],
            mime_type=row["mime_type"],
            size=row["size"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _filter_unreferenced_paths(
        conn: sqlite3.Connection, candidates: set[str]
    ) -> list[str]:
        """过滤掉仍被其他记录引用的文件路径，避免误删去重复用的物理文件。"""
        if not candidates:
            return []
        removable: list[str] = []
        for path in candidates:
            row = conn.execute(
                "SELECT 1 FROM images WHERE file_path = ? LIMIT 1", (path,)
            ).fetchone()
            if row is None:
                removable.append(path)
        return removable

    # -------------------------------------------------------- 同步实现（线程池）

    def _init_sync(self) -> None:
        with self._write_lock:
            with self._session() as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA)

                # 平滑迁移旧版数据库，补充新字段
                cols = {
                    r["name"]
                    for r in conn.execute("PRAGMA table_info(images)").fetchall()
                }
                if "sender_name" not in cols:
                    conn.execute(
                        "ALTER TABLE images ADD COLUMN sender_name TEXT NOT NULL DEFAULT ''"
                    )
                if "file_hash" not in cols:
                    conn.execute(
                        "ALTER TABLE images ADD COLUMN file_hash TEXT NOT NULL DEFAULT ''"
                    )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_images_hash ON images(file_hash)"
                )

    def _add_sync(
        self,
        umo: str,
        sender_id: str,
        file_path: str,
        caption: str,
        mime_type: str,
        size: int,
        sender_name: str = "",
        file_hash: str = "",
    ) -> int:
        with self._write_lock:
            with self._session() as conn:
                row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 AS s FROM images WHERE umo = ?",
                    (umo,),
                ).fetchone()
                seq = int(row["s"])
                conn.execute(
                    "INSERT INTO images"
                    " (umo, seq, sender_id, sender_name, file_path, file_hash,"
                    "  caption, mime_type, size, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        umo,
                        seq,
                        sender_id,
                        sanitize_sender(sender_name),
                        file_path,
                        file_hash,
                        caption,
                        mime_type,
                        size,
                        time.time(),
                    ),
                )
                return seq

    def _find_by_hash_sync(self, file_hash: str) -> str | None:
        if not file_hash:
            return None
        with self._session() as conn:
            rows = conn.execute(
                "SELECT file_path FROM images WHERE file_hash = ? ORDER BY id DESC LIMIT 5",
                (file_hash,),
            ).fetchall()
        for r in rows:
            p = r["file_path"]
            if p and Path(p).is_file():
                return p
        return None

    def _recent_duplicate_sync(
        self, umo: str, sender_id: str, file_hash: str, window_sec: float
    ) -> int | None:
        if not file_hash or window_sec <= 0:
            return None
        cutoff = time.time() - window_sec
        with self._session() as conn:
            row = conn.execute(
                "SELECT seq FROM images"
                " WHERE umo = ? AND sender_id = ? AND file_hash = ? AND created_at >= ?"
                " ORDER BY id DESC LIMIT 1",
                (umo, sender_id, file_hash, cutoff),
            ).fetchone()
        return int(row["seq"]) if row else None

    def _append_context_sync(
        self, umo: str, sender_id: str, text: str, window_sec: float
    ) -> int:
        """若同一发送者在 window_sec 秒内刚发过无配文图片，将紧随其后的纯文本补充为说明。"""
        clean = sanitize_caption(text)
        if not clean or not sender_id or window_sec <= 0:
            return 0
        cutoff = time.time() - window_sec
        with self._write_lock:
            with self._session() as conn:
                rows = conn.execute(
                    "SELECT id, caption FROM images"
                    " WHERE umo = ? AND sender_id = ? AND created_at >= ?"
                    " ORDER BY id DESC LIMIT 3",
                    (umo, sender_id, cutoff),
                ).fetchall()
                updated = 0
                for r in rows:
                    if not (r["caption"] or "").strip():
                        conn.execute(
                            "UPDATE images SET caption = ? WHERE id = ?",
                            (clean, r["id"]),
                        )
                        updated += 1
                    else:
                        # 遇到已有配文的记录即停，不跨越之前的图文消息
                        break
                return updated

    def _recent_sync(
        self,
        umo: str,
        limit: int,
        before_seq: int | None = None,
        sender_filter: str | None = None,
    ) -> list[ImageRecord]:
        sql = "SELECT * FROM images WHERE umo = ?"
        params: list = [umo]
        if before_seq is not None and before_seq > 0:
            sql += " AND seq < ?"
            params.append(before_seq)
        if sender_filter:
            like = f"%{sender_filter.strip().lower()}%"
            sql += " AND (LOWER(sender_name) LIKE ? OR LOWER(sender_id) LIKE ?)"
            params.extend([like, like])
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._session() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._to_record(r) for r in rows]

    def _get_by_seq_sync(self, umo: str, seq: int) -> ImageRecord | None:
        with self._session() as conn:
            row = conn.execute(
                "SELECT * FROM images WHERE umo = ? AND seq = ?", (umo, seq)
            ).fetchone()
        return self._to_record(row) if row else None

    def _search_sync(
        self,
        umo: str,
        tokens: list[str],
        limit: int,
        before_seq: int | None = None,
        sender_filter: str | None = None,
    ) -> list[ImageRecord]:
        """按关键词命中数给候选图片打分，命中越多越靠前。

        同时匹配配文与发送者昵称；只在最近若干条里找，避免全表扫描。
        """
        if not tokens:
            return []
        sql = "SELECT * FROM images WHERE umo = ?"
        params: list = [umo]
        if before_seq is not None and before_seq > 0:
            sql += " AND seq < ?"
            params.append(before_seq)
        if sender_filter:
            like = f"%{sender_filter.strip().lower()}%"
            sql += " AND (LOWER(sender_name) LIKE ? OR LOWER(sender_id) LIKE ?)"
            params.extend([like, like])
        sql += " ORDER BY id DESC LIMIT 300"

        with self._session() as conn:
            rows = conn.execute(sql, params).fetchall()

        scored: list[tuple[int, int, ImageRecord]] = []
        for r in rows:
            rec = self._to_record(r)
            haystack = f"{rec.caption} {rec.sender_name}".lower()
            hit = sum(1 for t in tokens if t in haystack)
            if hit:
                scored.append((hit, rec.id, rec))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [rec for _, _, rec in scored[:limit]]

    def _count_sync(self, umo: str | None = None) -> int:
        with self._session() as conn:
            if umo:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM images WHERE umo = ?", (umo,)
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM images").fetchone()
        return int(row["c"])

    def _all_file_paths_sync(self) -> set[str]:
        with self._session() as conn:
            rows = conn.execute("SELECT DISTINCT file_path FROM images").fetchall()
        return {str(Path(r["file_path"]).resolve()) for r in rows if r["file_path"]}

    def _cleanup_sync(self, max_per_session: int, max_days: float) -> list[str]:
        """清掉过期与超额的记录，返回不再被引用的磁盘文件路径。"""
        candidates: set[str] = set()
        with self._write_lock:
            with self._session() as conn:
                if max_days > 0:
                    cutoff = time.time() - max_days * 86400
                    rows = conn.execute(
                        "SELECT id, file_path FROM images WHERE created_at < ?",
                        (cutoff,),
                    ).fetchall()
                    for r in rows:
                        candidates.add(r["file_path"])
                        conn.execute("DELETE FROM images WHERE id = ?", (r["id"],))

                if max_per_session > 0:
                    umos = [
                        r[0]
                        for r in conn.execute(
                            "SELECT DISTINCT umo FROM images"
                        ).fetchall()
                    ]
                    for umo in umos:
                        rows = conn.execute(
                            "SELECT id, file_path FROM images WHERE umo = ?"
                            " ORDER BY id DESC LIMIT -1 OFFSET ?",
                            (umo, max_per_session),
                        ).fetchall()
                        for r in rows:
                            candidates.add(r["file_path"])
                            conn.execute("DELETE FROM images WHERE id = ?", (r["id"],))

                return self._filter_unreferenced_paths(conn, candidates)

    def _clear_session_sync(self, umo: str) -> list[str]:
        """删除某会话的全部记录，返回不再被引用的磁盘文件路径。"""
        with self._write_lock:
            with self._session() as conn:
                rows = conn.execute(
                    "SELECT file_path FROM images WHERE umo = ?", (umo,)
                ).fetchall()
                candidates = {r["file_path"] for r in rows if r["file_path"]}
                conn.execute("DELETE FROM images WHERE umo = ?", (umo,))
                return self._filter_unreferenced_paths(conn, candidates)

    # ---------------------------------------------------------------- 异步接口

    async def init(self) -> None:
        await asyncio.to_thread(self._init_sync)

    async def add(
        self,
        umo: str,
        sender_id: str,
        file_path: str,
        caption: str,
        mime_type: str,
        size: int,
        sender_name: str = "",
        file_hash: str = "",
    ) -> int:
        return await asyncio.to_thread(
            self._add_sync,
            umo,
            sender_id,
            file_path,
            caption,
            mime_type,
            size,
            sender_name,
            file_hash,
        )

    async def find_by_hash(self, file_hash: str) -> str | None:
        return await asyncio.to_thread(self._find_by_hash_sync, file_hash)

    async def recent_duplicate(
        self, umo: str, sender_id: str, file_hash: str, window_sec: float = 30.0
    ) -> int | None:
        return await asyncio.to_thread(
            self._recent_duplicate_sync, umo, sender_id, file_hash, window_sec
        )

    async def append_context_to_recent(
        self, umo: str, sender_id: str, text: str, window_sec: float = 30.0
    ) -> int:
        return await asyncio.to_thread(
            self._append_context_sync, umo, sender_id, text, window_sec
        )

    async def recent(
        self,
        umo: str,
        limit: int,
        before_seq: int | None = None,
        sender_filter: str | None = None,
    ) -> list[ImageRecord]:
        return await asyncio.to_thread(
            self._recent_sync, umo, limit, before_seq, sender_filter
        )

    async def get_by_seq(self, umo: str, seq: int) -> ImageRecord | None:
        return await asyncio.to_thread(self._get_by_seq_sync, umo, seq)

    async def search(
        self,
        umo: str,
        tokens: list[str],
        limit: int,
        before_seq: int | None = None,
        sender_filter: str | None = None,
    ) -> list[ImageRecord]:
        return await asyncio.to_thread(
            self._search_sync, umo, tokens, limit, before_seq, sender_filter
        )

    async def count(self, umo: str | None = None) -> int:
        return await asyncio.to_thread(self._count_sync, umo)

    async def all_file_paths(self) -> set[str]:
        return await asyncio.to_thread(self._all_file_paths_sync)

    async def cleanup(self, max_per_session: int, max_days: float) -> list[str]:
        return await asyncio.to_thread(self._cleanup_sync, max_per_session, max_days)

    async def clear_session(self, umo: str) -> list[str]:
        return await asyncio.to_thread(self._clear_session_sync, umo)
