"""按需回看会话历史图片的工具。

工作方式刻意分成两步：

1. 无参或 query 调用只返回**文本候选**（序号、时间、类型、说明），不加载图片；
2. 模型确认哪张与当前问题相关后，再用 seq/seqs 加载真实图片。

这样「判断相关性」发生在图片 token 产生之前；无关的问题不会因为一次
试探性调用而把无关图片塞进上下文。query 未命中时也绝不回退到最近一张。

原理：加载时工具返回 mcp.types.CallToolResult，其中携带 ImageContent（base64）。
AstrBot 的 tool_loop_agent_runner 会把这类图片落盘缓存，并紧接着追加一条
携带真实图片的 user 消息，因此模型在下一轮能真正「看到」这张图。

前置条件：当前会话使用的模型供应商需支持 image 模态，否则 runner 只保留
路径文本，模型看不到图像内容。

GIF 动图：直接吐原 GIF 多半不稳（多数模型只渲染第 1 帧），所以会先按
等间隔抽 N 帧拼成一张 contact sheet 静态预览图。需要 Pillow，没装时回退原图。
"""

from __future__ import annotations

import asyncio
import base64
import io
import math
import re
import time
from pathlib import Path
from typing import Any

import mcp
from pydantic import Field
from pydantic.dataclasses import dataclass

from astrbot.api import logger
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolExecResult
from astrbot.core.astr_agent_context import AstrAgentContext

from .storage import ImageRecord

_DESCRIPTION = (
    "回看本会话此前发送过的图片。"
    "不传 seq/seqs 时只返回候选文本（序号、时间、类型、说明），不加载图片；"
    "query 也只返回候选，不会直接发图。确认哪张相关后，再用 seq 或 seqs 取图。"
    "仅当当前回答确实依赖之前的图片时调用；与当前问题无关时请忽略，"
    "不要为了查看而加载；不确定就先列候选或询问用户，不要猜。"
    "当前消息自带的图片无需回看。GIF 会自动抽帧成预览图，可用 frame_count 调整帧数。"
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "seq": {
            "type": "integer",
            "description": "要加载的图片序号（候选里的 #N）。指定后会直接返回该图片。",
        },
        "seqs": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "一次加载多张图片做对比，最多 3 个序号。",
        },
        "query": {
            "type": "string",
            "description": "检索候选的关键词，匹配图片发送时的文字。只返回候选文本，不直接发图。",
        },
        "limit": {
            "type": "integer",
            "description": "候选列表最多返回几条（1-8），默认取插件配置。仅影响列表，不影响 seq 加载。",
            "default": 5,
        },
        "frame_count": {
            "type": "integer",
            "description": "GIF 抽帧数（1-16），仅对 GIF 生效；不传则取插件配置。",
            "default": 8,
        },
    },
    "required": [],
}

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM = re.compile(r"[a-z0-9]+")


def _rel_time(created_at: float) -> str:
    """把时间戳渲染成相对时间，方便模型判断「刚才 / 很久以前」。"""
    try:
        delta = max(0.0, time.time() - float(created_at))
    except (TypeError, ValueError, OSError):
        return ""
    if delta < 60:
        return "刚刚"
    if delta < 3600:
        return f"{int(delta // 60)} 分钟前"
    if delta < 86400:
        return f"{int(delta // 3600)} 小时前"
    if delta < 7 * 86400:
        return f"{int(delta // 86400)} 天前"
    return time.strftime("%m-%d", time.localtime(float(created_at)))


def _kind(mime: str) -> str:
    return "GIF" if (mime or "").lower() == "image/gif" else "图片"


# ============================================================================
# GIF 帧抽取 / contact sheet 拼图
# ============================================================================


def _extract_gif_frames(path: str | Path, count: int) -> list[Any]:
    """用 Pillow 从 GIF 中抽取 count 帧，按等间隔采样首尾都被采到。

    用 ImageSequence.Iterator 而不是裸 img.seek()，是为了正确处理 GIF
    的 disposal 模式（restore-to-background/previous 等），否则组合帧
    会出现半透明残影。
    必须 .copy() 才能脱离原 Image 的生命周期。
    """
    frames: list[Any] = []
    try:
        from PIL import Image, ImageSequence  # type: ignore
    except ImportError:
        return []

    try:
        with Image.open(str(path)) as img:
            n_total = int(getattr(img, "n_frames", 1) or 1)
            if n_total <= 0:
                return []

            if n_total <= count:
                target_set = set(range(n_total))
            else:
                # 等间隔采样：保证首末都被采到，中间尽量均匀
                step = (n_total - 1) / max(count - 1, 1)
                target_set = {int(round(i * step)) for i in range(count)}
                target_set = {i for i in target_set if 0 <= i < n_total}

            if not target_set:
                return []
            max_target = max(target_set)

            for idx, frame in enumerate(ImageSequence.Iterator(img)):
                if idx > max_target:
                    break
                if idx in target_set:
                    frames.append(frame.convert("RGB").copy())
    except Exception as e:
        logger.debug(f"[visual_recall] GIF 抽帧失败 {path}: {e}")
        return []

    return frames


def _pick_layout(n: int) -> tuple[int, int]:
    """根据帧数自动选 cols×rows 布局。列数 ≤4，倾向于尽量方正。"""
    if n <= 1:
        return (1, 1)
    cols = max(1, min(4, int(math.ceil(math.sqrt(n)))))
    rows = math.ceil(n / cols)
    return (cols, rows)


def _compose_contact_sheet(
    frames: list[Any],
    max_edge: int = 640,
    padding: int = 6,
    bg_color: tuple[int, int, int] = (245, 245, 245),
    label_color: tuple[int, int, int] = (220, 38, 38),
    label: bool = True,
) -> Any:
    """把若干帧拼成 contact sheet 静态预览图。

    每帧等比缩到 max_edge 内，按 cols×rows 网格铺开；左上角标 #K 即第 K 帧，
    方便模型引用具体帧（如「第 3 帧出现的那个字」）。
    """
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except ImportError:
        raise

    if not frames:
        raise ValueError("no frames to compose")

    scaled: list[tuple[Any, tuple[int, int]]] = []
    for f in frames:
        thumb = f.copy()
        thumb.thumbnail((max_edge, max_edge), Image.LANCZOS)
        scaled.append((thumb, thumb.size))

    cols, rows = _pick_layout(len(scaled))
    cell_w = max(s[1][0] for s in scaled)
    cell_h = max(s[1][1] for s in scaled)
    sheet_w = cols * cell_w + (cols + 1) * padding
    sheet_h = rows * cell_h + (rows + 1) * padding

    sheet = Image.new("RGB", (sheet_w, sheet_h), bg_color)
    draw = ImageDraw.Draw(sheet) if label else None

    # Pillow 10+ 才支持 load_default(size=)，老版本只能用 load_default()
    font: Any = None
    if draw is not None:
        try:
            font = ImageFont.load_default(size=14)
        except TypeError:
            try:
                font = ImageFont.load_default()
            except Exception:
                font = None

    for idx, (frame, size) in enumerate(scaled):
        r, c = divmod(idx, cols)
        cell_x = padding + c * (cell_w + padding)
        cell_y = padding + r * (cell_h + padding)
        cx = cell_x + (cell_w - size[0]) // 2
        cy = cell_y + (cell_h - size[1]) // 2
        sheet.paste(frame, (cx, cy))
        if draw is not None:
            tag = f"#{idx + 1}"
            try:
                draw.rectangle(
                    [cell_x + 2, cell_y + 2, cell_x + 36, cell_y + 20],
                    fill=(255, 255, 255),
                )
            except Exception:
                pass
            draw.text((cell_x + 5, cell_y + 2), tag, fill=label_color, font=font)

    return sheet


def _make_gif_contact_sheet_jpeg(
    path: str | Path, frame_count: int, max_edge: int
) -> bytes:
    """抽帧 + 拼图，返回 JPEG 字节。失败由调用方决定如何回退。"""
    frames = _extract_gif_frames(path, frame_count)
    if not frames:
        raise ValueError("no frames extracted")
    sheet = _compose_contact_sheet(frames, max_edge=max_edge, label=True)
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _gif_note_text(total: int, sampled: int, cols: int, rows: int) -> str:
    """生成告诉模型「这张是 GIF 抽帧预览」的文字说明。"""
    return (
        f"[GIF 抽帧预览] 原图共 {total} 帧，"
        f"已等间隔抽取 {sampled} 帧，按 {cols}×{rows} 网格拼成静态预览图，"
        "预览图每帧左上角的 #K 即原始 GIF 的第 K 帧。"
    )


def _tokenize(query: str) -> list[str]:
    """把查询切成匹配用的词元。

    中文没有空格，整词之外再补 2-gram，提高部分匹配的召回率。
    """
    q = (query or "").strip().lower()
    if not q:
        return []

    tokens: list[str] = []
    for part in _CJK.findall(q):
        tokens.append(part)
        if len(part) > 2:
            tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
    tokens.extend(_ALNUM.findall(q))

    seen: set[str] = set()
    ordered: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            ordered.append(t)
    return ordered


@dataclass
class RecallImageTool(FunctionTool[AstrAgentContext]):
    """让模型先看文本候选，再按需加载历史图片。"""

    name: str = "recall_image"
    description: str = _DESCRIPTION
    parameters: dict = Field(default_factory=lambda: dict(_PARAMETERS))

    # 以下字段不参与工具 schema，仅用于依赖注入
    store: Any = None
    conf: Any = None

    # ------------------------------------------------------------------ 工具逻辑

    async def call(
        self,
        context: ContextWrapper[AstrAgentContext],
        **kwargs,
    ) -> ToolExecResult:
        if not bool(self._conf("enabled", True)):
            return "视觉回看已在配置中关闭。"

        agent_ctx = context.context if context else None
        event = getattr(agent_ctx, "event", None)
        if event is None or self.store is None:
            return "当前环境无法定位会话，无法回看图片。"

        umo = str(getattr(event, "unified_msg_origin", "") or "")
        if not umo:
            return "当前会话标识缺失，无法回看图片。"

        try:
            seqs = self._normalize_seqs(kwargs.get("seq"), kwargs.get("seqs"))
            query = str(kwargs.get("query") or "").strip()
            limit = self._candidate_limit(kwargs.get("limit"))

            if seqs:
                return await self._load_by_seqs(
                    umo, seqs, kwargs.get("frame_count"), event
                )
            if query:
                return await self._search_text(umo, query, limit)
            return await self._list_text(umo, limit)
        except Exception as e:
            logger.warning(f"[visual_recall] recall_image 执行失败：{e}")
            if "no such table" in str(e):
                return "图片索引尚未就绪，请稍后再试。"
            return f"回看图片时出错：{e}"

    # -------------------------------------------------------------- 文本候选

    async def _list_text(self, umo: str, limit: int) -> str:
        records = await self.store.recent(umo, limit)
        if not records:
            return (
                "本会话没有历史图片。不要猜测，也不要尝试查看从未发送过的图片。"
                "若用户确实发过，可能早于插件安装时间或已被清理。"
            )
        total = await self._safe_count(umo, len(records))
        return self._format_candidates(records, total)

    async def _search_text(self, umo: str, query: str, limit: int) -> str:
        records = await self.store.search(umo, _tokenize(query), limit)
        total = await self._safe_count(umo, len(records))
        q_show = query if len(query) <= 40 else query[:40] + "…"

        if records:
            return self._format_candidates(
                records,
                total,
                header=f"匹配「{q_show}」的候选：",
                note=(
                    "这些只是文本候选，还没有加载图片。"
                    "如果都不是用户指的那张，可以换关键词，或先问用户是哪一张。"
                ),
            )

        recent = await self.store.recent(umo, min(3, limit))
        if not recent:
            return "本会话没有历史图片。"
        return self._format_candidates(
            recent,
            total,
            header=f"没有匹配「{q_show}」的图片；以下只是最近候选，不代表相关：",
            note="如果都不相关，请忽略并告知用户，不要加载，也不要猜。",
        )

    async def _safe_count(self, umo: str, fallback: int) -> int:
        try:
            return await self.store.count(umo)
        except Exception:
            return fallback

    def _format_candidates(
        self,
        records: list[ImageRecord],
        total: int,
        header: str | None = None,
        note: str | None = None,
    ) -> str:
        lines: list[str] = []
        if header:
            lines.append(header)
        elif total > len(records):
            lines.append(f"本会话共 {total} 张历史图片，最近 {len(records)} 张候选：")
        else:
            lines.append(f"本会话共 {total} 张历史图片，候选如下（按时间倒序）：")

        for rec in records:
            caption = rec.short_caption
            lines.append(
                f"#{rec.seq}  {_rel_time(rec.created_at)}  "
                f"{_kind(rec.mime_type)}  {caption}"
            )

        if note:
            lines.append(note)
        lines.append("确认相关后用 seq 取图；与当前问题无关请忽略，不要加载。")
        return "\n".join(lines)

    # -------------------------------------------------------------- 加载图片

    async def _load_by_seqs(
        self,
        umo: str,
        seqs: list[int],
        frame_count: Any,
        event: Any,
    ) -> ToolExecResult:
        records: list[ImageRecord] = []
        missing: list[int] = []
        for seq in seqs:
            rec = await self.store.get_by_seq(umo, seq)
            if rec is None:
                missing.append(seq)
            else:
                records.append(rec)

        if not records:
            seq_text = ", ".join(f"#{s}" for s in missing)
            return (
                f"没有找到序号 {seq_text} 的图片。"
                "可以先用无参调用列出候选，再选择 seq；不要凭空猜序号。"
            )

        content: list[Any] = []
        cap = self._image_limit()
        if len(records) > cap:
            content.append(
                mcp.types.TextContent(
                    type="text",
                    text=f"一次最多加载 {cap} 张，已截取前 {cap} 张。",
                )
            )
            records = records[:cap]

        current_seqs = self._current_seqs(event)

        for rec in records:
            label = (
                f"#{rec.seq}  {_rel_time(rec.created_at)}  "
                f"{_kind(rec.mime_type)}  {rec.short_caption}"
            )

            if rec.seq in current_seqs:
                content.append(
                    mcp.types.TextContent(
                        type="text",
                        text=f"{label}\n该图在当前消息中已可见，无需召回。",
                    )
                )
                continue

            path = Path(rec.file_path)
            if not path.exists():
                content.append(
                    mcp.types.TextContent(
                        type="text",
                        text=f"{label}\n图片文件已不在磁盘上（可能已被清理）。",
                    )
                )
                continue

            try:
                raw, mime, gif_processed, gif_meta = await asyncio.to_thread(
                    self._load_image, path, rec.mime_type, frame_count
                )
            except Exception as e:  # 单张失败不影响其余
                logger.warning(f"[visual_recall] 读取图片失败 {path}: {e}")
                content.append(
                    mcp.types.TextContent(
                        type="text", text=f"{label}\n读取失败：{e}"
                    )
                )
                continue

            if gif_processed and gif_meta is not None:
                content.append(
                    mcp.types.TextContent(
                        type="text",
                        text=_gif_note_text(
                            gif_meta["total"],
                            gif_meta["sampled"],
                            gif_meta["cols"],
                            gif_meta["rows"],
                        ),
                    )
                )

            content.append(mcp.types.TextContent(type="text", text=label))
            content.append(
                mcp.types.ImageContent(
                    type="image",
                    data=base64.b64encode(raw).decode("utf-8"),
                    mimeType=mime,
                )
            )

        if missing:
            seq_text = ", ".join(f"#{s}" for s in missing)
            content.append(
                mcp.types.TextContent(
                    type="text",
                    text=f"未找到序号 {seq_text}；可以无参调用列出候选。",
                )
            )

        if not content:
            return "找到了图片记录，但所有图片都无法读取。"
        return mcp.types.CallToolResult(content=content)  # type: ignore[arg-type]

    @staticmethod
    def _current_seqs(event: Any) -> set[int]:
        raw = getattr(event, "_visual_recall_seq_set", None) or ()
        result: set[int] = set()
        try:
            for value in raw:
                result.add(int(value))
        except (TypeError, ValueError):
            return set()
        return result

    def _load_image(
        self,
        path: Path,
        mime: str,
        frame_count: Any = None,
    ) -> tuple[bytes, str, bool, dict | None]:
        """读图、按需压缩或 GIF 抽帧，返回 (字节, mime, 是否走 GIF 抽帧, 元信息)。

        GIF 动图：根据 gif_as_contact_sheet 配置走 contact sheet 分支，
        Pillow 缺失或解码失败时回退到原图。
        其他格式：按 max_image_edge 等比压缩。
        """
        # ---- GIF 抽帧分支
        if (mime or "").lower() == "image/gif" and self._gif_as_contact_sheet():
            try:
                count = self._safe_frame_count(frame_count)
                edge = self._gif_max_edge()

                gif_meta = self._gif_meta(path, count)
                if gif_meta is None:
                    raise ValueError("gif meta unavailable")
                raw = _make_gif_contact_sheet_jpeg(path, count, edge)
                return raw, "image/jpeg", True, gif_meta
            except ImportError:
                logger.debug("[visual_recall] Pillow 未安装，GIF 回退到原图")
            except Exception as e:
                logger.warning(f"[visual_recall] GIF 抽帧失败，回退原图 {path}: {e}")

        # ---- 普通分支
        raw = path.read_bytes()
        max_edge = self._int_conf("max_image_edge", 1280)

        if max_edge <= 0:
            return raw, mime, False, None
        if len(raw) <= 800_000:
            try:
                from PIL import Image  # noqa: F401
            except ImportError:
                return raw, mime, False, None

        try:
            from PIL import Image

            img = Image.open(io.BytesIO(raw))
            if max(img.size) <= max_edge and len(raw) <= 800_000:
                return raw, mime, False, None

            img.thumbnail((max_edge, max_edge), Image.LANCZOS)
            buf = io.BytesIO()
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGB")
            img.save(buf, format="JPEG", quality=82)
            return buf.getvalue(), "image/jpeg", False, None
        except ImportError:
            return raw, mime, False, None
        except Exception as e:
            logger.debug(f"[visual_recall] 压缩失败，使用原图 {path}: {e}")
            return raw, mime, False, None

    @staticmethod
    def _gif_meta(path: Path, count: int) -> dict | None:
        """读取 GIF 头部信息，计算真正会被抽到的索引集合，给说明文案用。"""
        try:
            from PIL import Image
        except ImportError:
            return None
        try:
            with Image.open(str(path)) as img:
                n_total = int(getattr(img, "n_frames", 1) or 1)
        except Exception:
            return None
        if n_total <= 0:
            return None
        if n_total <= count:
            sampled = n_total
        else:
            step = (n_total - 1) / max(count - 1, 1)
            sampled = len({int(round(i * step)) for i in range(count)})
        cols, rows = _pick_layout(sampled)
        return {
            "total": n_total,
            "sampled": sampled,
            "cols": cols,
            "rows": rows,
        }

    # -------------------------------------------------------------------- 配置

    def _conf(self, key: str, default: Any) -> Any:
        if not self.conf:
            return default
        try:
            value = self.conf.get(key, default)
        except Exception:
            return default
        return default if value is None else value

    def _int_conf(self, key: str, default: int) -> int:
        try:
            return int(self._conf(key, default))
        except (TypeError, ValueError):
            return default

    def _normalize_seqs(self, seq: Any, seqs: Any) -> list[int]:
        raw: list[Any] = []
        if isinstance(seq, (list, tuple)):
            raw.extend(seq)
        elif seq is not None:
            raw.append(seq)
        if isinstance(seqs, (list, tuple)):
            raw.extend(seqs)
        elif seqs is not None:
            raw.append(seqs)

        result: list[int] = []
        for value in raw:
            try:
                number = int(str(value).strip().lstrip("#"))
            except (TypeError, ValueError):
                continue
            if number > 0 and number not in result:
                result.append(number)
        return result[:3]

    def _candidate_limit(self, raw: Any) -> int:
        default = self._conf("list_limit", None)
        if default is None:
            # 兼容 3.0 之前的老配置项
            default = self._conf("index_entries", 5)
        try:
            default = int(default)
        except (TypeError, ValueError):
            default = 5
        default = max(1, min(default, 8))
        if raw is None:
            return default
        try:
            want = int(raw)
        except (TypeError, ValueError):
            return default
        return max(1, min(want, 8))

    def _image_limit(self) -> int:
        cap = self._int_conf("max_images_per_call", 3)
        return max(1, min(cap, 3))

    def _gif_frame_count(self) -> int:
        return max(1, min(self._int_conf("gif_frame_count", 8), 16))

    def _safe_frame_count(self, raw: Any) -> int:
        if raw is None:
            return self._gif_frame_count()
        try:
            want = int(raw)
        except (TypeError, ValueError):
            return self._gif_frame_count()
        return max(1, min(want, 16))

    def _gif_max_edge(self) -> int:
        return max(64, min(self._int_conf("gif_max_edge", 640), 2048))

    def _gif_as_contact_sheet(self) -> bool:
        try:
            return bool(self._conf("gif_as_contact_sheet", True))
        except Exception:
            return True
