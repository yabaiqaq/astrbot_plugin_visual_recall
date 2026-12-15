"""按需回看会话历史图片的工具。

工作方式刻意分成两步：

1. 无参或 query 调用只返回**文本候选**（序号、时间、发送者、类型、说明），不加载图片；
   当候选大多缺少文字说明、仅靠文本难以辨认时，模型可传 preview=true 把多个候选
   拼成一张低清缩略图目录（仅消耗 1 张图 token），看清后再用 seq 加载高清原图。
2. 模型确认哪张与当前问题相关后，再用 seq/seqs 加载真实图片。

这样「判断相关性」发生在图片 token 产生之前；无关的问题不会因为一次
试探性调用而把无关图片塞进上下文。query 未命中时也绝不回退到最近一张。

原理：加载时工具返回 mcp.types.CallToolResult，其中携带 ImageContent（base64）。
AstrBot 的 tool_loop_agent_runner 会把这类图片落盘缓存，并紧接着追加一条
携带真实图片的 user 消息，因此模型在下一轮能真正「看到」这张图。

前置条件：当前会话使用的模型供应商需支持 image 模态，否则 runner 只保留
路径文本，模型看不到图像内容。

动图（GIF / 动态 WebP / APNG）：直接吐原图多半不稳（多数模型只渲染第 1 帧），
所以会先按等间隔抽 N 帧拼成一张 contact sheet 静态预览图，并在每格左上角
标注真实原始帧号（#K）。需要 Pillow，没装时回退原图。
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
    "不传 seq/seqs 时只返回候选文本（序号、时间、发送者、类型、说明），不加载图片；"
    "query 也只返回候选，不会直接发图。确认哪张相关后，再用 seq 或 seqs 取图。"
    "当候选大多没有文字说明难以分辨时，可传 preview=true 生成一张低清缩略图拼图目录，"
    "辨认后再用 seq 取高清原图；可用 before_seq 翻页查看更早候选，用 sender 按发送者筛选。"
    "仅当当前回答确实依赖之前的图片时调用；与当前问题无关时请忽略，"
    "不要为了查看而加载；不确定就先列候选或询问用户，不要猜。"
    "当前消息自带的图片无需回看。动图会自动抽帧成预览图，可用 frame_count 调整帧数。"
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
            "description": "一次加载多张图片做对比，最多按插件配置上限（默认 3 个序号）。",
        },
        "query": {
            "type": "string",
            "description": "检索候选的关键词，匹配图片说明与发送者昵称。只返回候选文本，不直接发图。",
        },
        "sender": {
            "type": "string",
            "description": "按发送者昵称或 ID 筛选候选（模糊匹配），常用于群聊定位某人发的图。",
        },
        "before_seq": {
            "type": "integer",
            "description": "翻页游标：只列出序号小于此值的更早历史候选。",
        },
        "preview": {
            "type": "boolean",
            "description": (
                "列候选时是否将候选图片拼成一张低清缩略图目录预览（默认 false）。"
                "仅当多张候选都缺少文字说明、无法仅凭文本判断时设为 true。"
            ),
        },
        "limit": {
            "type": "integer",
            "description": "候选列表最多返回几条（1-8），不传则取插件配置。仅影响列表，不影响 seq 加载。",
        },
        "frame_count": {
            "type": "integer",
            "description": "动图抽帧数（1-16），仅对动图生效；不传则取插件配置。",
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


def _format_record_line(rec: ImageRecord) -> str:
    parts = [f"#{rec.seq}", _rel_time(rec.created_at)]
    sender = rec.short_sender
    if sender:
        parts.append(f"[{sender}]")
    parts.append(_kind(rec.mime_type))
    parts.append(rec.short_caption)
    return "  ".join(parts)


# ============================================================================
# 图像处理：白底合成、EXIF 校正、动图抽帧、contact sheet 拼图
# ============================================================================


def _flatten_to_rgb(
    img: Any, bg_color: tuple[int, int, int] = (255, 255, 255)
) -> Any:
    """将任意模式图片安全转为 RGB；带透明通道的图合成到白底，避免变黑底黑字。"""
    from PIL import Image  # type: ignore

    if img.mode == "RGB":
        return img
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, bg_color)
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB")


def _extract_animated_frames(
    path: str | Path, count: int
) -> tuple[list[tuple[str, Any]], int]:
    """单次打开动图文件，等间隔抽取 count 帧并记录真实原始帧号（1-based）。

    支持 GIF / 动态 WebP / APNG 等所有 Pillow 可迭代的多帧图像。
    使用 ImageSequence.Iterator 处理 disposal 模式，并合成白底避免透明图发黑。
    返回 ([(label, rgb_image), ...], total_frames)。
    """
    frames: list[tuple[str, Any]] = []
    try:
        from PIL import Image, ImageSequence  # type: ignore
    except ImportError:
        return [], 0

    try:
        with Image.open(str(path)) as img:
            n_total = int(getattr(img, "n_frames", 1) or 1)
            if n_total <= 1:
                return [], n_total

            if n_total <= count:
                target_set = set(range(n_total))
            else:
                # 等间隔采样：保证首末都被采到，中间尽量均匀
                step = (n_total - 1) / max(count - 1, 1)
                target_set = {int(round(i * step)) for i in range(count)}
                target_set = {i for i in target_set if 0 <= i < n_total}

            if not target_set:
                return [], n_total
            max_target = max(target_set)

            for idx, frame in enumerate(ImageSequence.Iterator(img)):
                if idx > max_target:
                    break
                if idx in target_set:
                    frames.append((f"#{idx + 1}", _flatten_to_rgb(frame).copy()))
            return frames, n_total
    except Exception as e:
        logger.debug(f"[visual_recall] 动图抽帧失败 {path}: {e}")
        return [], 0


def _pick_layout(n: int) -> tuple[int, int]:
    """根据数量自动选 cols×rows 布局。列数 ≤4，倾向于尽量方正。"""
    if n <= 1:
        return (1, 1)
    cols = max(1, min(4, int(math.ceil(math.sqrt(n)))))
    rows = math.ceil(n / cols)
    return (cols, rows)


def _compose_contact_sheet(
    items: list[tuple[str, Any]],
    max_edge: int = 640,
    padding: int = 6,
    bg_color: tuple[int, int, int] = (245, 245, 245),
    label_color: tuple[int, int, int] = (220, 38, 38),
    label: bool = True,
) -> tuple[Any, int, int]:
    """把若干 (tag, PIL.Image) 拼成 contact sheet 静态预览图。

    每格等比缩到 max_edge 内，按 cols×rows 网格铺开；左上角绘制 tag（如真实帧号或 #seq），
    背景白框按实际文本尺寸动态计算，避免多位编号溢出。
    返回 (sheet_image, cols, rows)。
    """
    from PIL import Image, ImageDraw, ImageFont  # type: ignore

    if not items:
        raise ValueError("no frames to compose")

    scaled: list[tuple[str, Any, tuple[int, int]]] = []
    for tag, frame in items:
        thumb = frame.copy()
        thumb.thumbnail((max_edge, max_edge), Image.LANCZOS)
        scaled.append((tag, thumb, thumb.size))

    cols, rows = _pick_layout(len(scaled))
    cell_w = max(s[2][0] for s in scaled)
    cell_h = max(s[2][1] for s in scaled)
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

    for idx, (tag, frame, size) in enumerate(scaled):
        r, c = divmod(idx, cols)
        cell_x = padding + c * (cell_w + padding)
        cell_y = padding + r * (cell_h + padding)
        cx = cell_x + (cell_w - size[0]) // 2
        cy = cell_y + (cell_h - size[1]) // 2
        sheet.paste(frame, (cx, cy))
        if draw is not None and tag:
            text_x = cell_x + 5
            text_y = cell_y + 3
            try:
                bbox = draw.textbbox((text_x, text_y), tag, font=font)
                box = [
                    max(cell_x + 1, bbox[0] - 3),
                    max(cell_y + 1, bbox[1] - 2),
                    min(cell_x + cell_w - 1, bbox[2] + 3),
                    min(cell_y + cell_h - 1, bbox[3] + 2),
                ]
                draw.rectangle(box, fill=(255, 255, 255))
            except Exception:
                draw.rectangle(
                    [cell_x + 2, cell_y + 2, cell_x + 48, cell_y + 22],
                    fill=(255, 255, 255),
                )
            draw.text((text_x, text_y), tag, fill=label_color, font=font)

    return sheet, cols, rows


def _make_animated_contact_sheet_jpeg(
    path: str | Path, frame_count: int, max_edge: int
) -> tuple[bytes, dict] | None:
    """单次读取动图并完成抽帧与拼图。若不是多帧动图返回 None。"""
    items, n_total = _extract_animated_frames(path, frame_count)
    if n_total <= 1 or not items:
        return None
    sheet, cols, rows = _compose_contact_sheet(items, max_edge=max_edge, label=True)
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    meta = {
        "total": n_total,
        "sampled": len(items),
        "cols": cols,
        "rows": rows,
    }
    return buf.getvalue(), meta


def _make_candidates_preview_jpeg(
    records: list[ImageRecord], thumb_edge: int = 320
) -> tuple[bytes, list[int], int, int] | None:
    """将多个候选记录拼成一张低清缩略图目录，用于无配文场景的快速视觉筛选。"""
    from PIL import Image, ImageOps  # type: ignore

    items: list[tuple[str, Any]] = []
    included_seqs: list[int] = []
    for rec in records:
        p = Path(rec.file_path)
        if not p.is_file():
            continue
        try:
            with Image.open(str(p)) as img:
                try:
                    img.seek(0)
                except Exception:
                    pass
                frame = ImageOps.exif_transpose(img)
                rgb = _flatten_to_rgb(frame).copy()
            items.append((f"#{rec.seq}", rgb))
            included_seqs.append(rec.seq)
        except Exception as e:
            logger.debug(f"[visual_recall] 缩略图目录跳过 #{rec.seq}: {e}")
            continue

    if not items:
        return None
    sheet, cols, rows = _compose_contact_sheet(
        items, max_edge=thumb_edge, padding=8, label=True
    )
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=80)
    return buf.getvalue(), included_seqs, cols, rows


def _gif_note_text(total: int, sampled: int, cols: int, rows: int) -> str:
    """生成告诉模型「这张是动图抽帧预览」的文字说明。"""
    return (
        f"[动图抽帧预览] 原图共 {total} 帧，"
        f"已等间隔抽取 {sampled} 帧，按 {cols}×{rows} 网格拼成静态预览图，"
        "每格左上角的 #K 即原始动图的第 K 帧。"
    )


def _tokenize(query: str) -> list[str]:
    """把查询切成匹配用的词元。

    中文没有空格，整词之外再补 2-gram，提高部分匹配的召回率；
    纯 Emoji 或符号查询保留原文兜底。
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

    if not tokens:
        return [q]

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
            sender = str(kwargs.get("sender") or "").strip() or None
            before_seq = self._parse_positive_int(kwargs.get("before_seq"))
            preview = bool(kwargs.get("preview", False))
            limit = self._candidate_limit(kwargs.get("limit"))

            if seqs:
                return await self._load_by_seqs(
                    umo, seqs, kwargs.get("frame_count"), event
                )
            if query:
                return await self._search_candidates(
                    umo, query, limit, before_seq, sender, preview
                )
            return await self._list_candidates(
                umo, limit, before_seq, sender, preview
            )
        except Exception as e:
            logger.warning(f"[visual_recall] recall_image 执行失败：{e}")
            if "no such table" in str(e):
                return "图片索引尚未就绪，请稍后再试。"
            return f"回看图片时出错：{e}"

    # -------------------------------------------------------------- 文本/目录候选

    async def _list_candidates(
        self,
        umo: str,
        limit: int,
        before_seq: int | None,
        sender: str | None,
        preview: bool,
    ) -> ToolExecResult:
        records = await self.store.recent(
            umo, limit, before_seq=before_seq, sender_filter=sender
        )
        if not records:
            if before_seq is not None:
                return f"没有早于 #{before_seq} 的历史图片了。"
            if sender:
                return f"本会话没有找到发送者匹配「{sender}」的历史图片。"
            return (
                "本会话没有历史图片。不要猜测，也不要尝试查看从未发送过的图片。"
                "若用户确实发过，可能早于插件安装时间或已被清理。"
            )
        total = await self._safe_count(umo, len(records))
        header = None
        if sender and before_seq:
            header = f"发送者匹配「{sender}」且早于 #{before_seq} 的候选："
        elif sender:
            header = f"发送者匹配「{sender}」的候选："
        elif before_seq:
            header = f"早于 #{before_seq} 的历史图片候选："

        text = self._format_candidates(records, total, header=header)
        if preview:
            return await self._build_preview_result(records, text)
        return text

    async def _search_candidates(
        self,
        umo: str,
        query: str,
        limit: int,
        before_seq: int | None,
        sender: str | None,
        preview: bool,
    ) -> ToolExecResult:
        records = await self.store.search(
            umo,
            _tokenize(query),
            limit,
            before_seq=before_seq,
            sender_filter=sender,
        )
        total = await self._safe_count(umo, len(records))
        q_show = query if len(query) <= 40 else query[:40] + "…"

        if records:
            text = self._format_candidates(
                records,
                total,
                header=f"匹配「{q_show}」的候选：",
                note=(
                    "这些只是候选列表，还没有加载原图。"
                    "如果都不是用户指的那张，可以换关键词，或先问用户是哪一张。"
                ),
            )
            if preview:
                return await self._build_preview_result(records, text)
            return text

        recent = await self.store.recent(
            umo, min(3, limit), before_seq=before_seq, sender_filter=sender
        )
        if not recent:
            return f"没有匹配「{q_show}」的历史图片。"
        return self._format_candidates(
            recent,
            total,
            header=f"没有匹配「{q_show}」的图片；以下只是最近候选，不代表相关：",
            note="如果都不相关，请忽略并告知用户，不要加载，也不要猜。",
        )

    async def _build_preview_result(
        self, records: list[ImageRecord], text: str
    ) -> ToolExecResult:
        """为候选列表附加一张低清缩略图网格预览；Pillow 缺失时优雅回退纯文本。"""
        try:
            res = await asyncio.to_thread(_make_candidates_preview_jpeg, records[:9])
        except ImportError:
            return text + "\n（未安装 Pillow，无法生成缩略图预览，请凭文本候选选择 seq。）"
        except Exception as e:
            logger.debug(f"[visual_recall] 生成缩略图目录失败：{e}")
            return text

        if res is None:
            return text

        raw, included_seqs, cols, rows = res
        note = (
            f"[缩略图预览目录] 已将 {len(included_seqs)} 张候选拼为 {cols}×{rows} 低清网格，"
            "每格左上角的 #N 对应上方候选序号。辨认目标后请用 seq 加载高清原图。"
        )
        return mcp.types.CallToolResult(
            content=[
                mcp.types.TextContent(type="text", text=f"{text}\n\n{note}"),
                mcp.types.ImageContent(
                    type="image",
                    data=base64.b64encode(raw).decode("utf-8"),
                    mimeType="image/jpeg",
                ),
            ]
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
            lines.append(_format_record_line(rec))

        if note:
            lines.append(note)

        min_seq = min(r.seq for r in records)
        if min_seq > 1 and total > len(records):
            lines.append(f"如需查看更早图片，可传 before_seq={min_seq} 翻页。")
        lines.append(
            "确认相关后用 seq 取图；若多张无说明难以辨认，可传 preview=true 看缩略图目录；"
            "与当前问题无关请忽略，不要加载。"
        )
        return "\n".join(lines)

    # -------------------------------------------------------------- 加载图片

    async def _load_by_seqs(
        self,
        umo: str,
        seqs: list[int],
        frame_count: Any,
        event: Any,
    ) -> ToolExecResult:
        cap = self._image_limit()
        truncated_seqs: list[int] = []
        if len(seqs) > cap:
            truncated_seqs = seqs[cap:]
            seqs = seqs[:cap]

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
        if truncated_seqs:
            skipped = ", ".join(f"#{s}" for s in truncated_seqs)
            content.append(
                mcp.types.TextContent(
                    type="text",
                    text=f"一次最多加载 {cap} 张，已截取前 {cap} 张（跳过 {skipped}）。",
                )
            )

        current_seqs = self._current_seqs(event)

        for rec in records:
            label = _format_record_line(rec)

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
        """读图、按需压缩或动图抽帧，返回 (字节, mime, 是否走动图抽帧, 元信息)。

        多帧动图（GIF / 动态 WebP / APNG）：根据 gif_as_contact_sheet 配置走 contact sheet
        分支，Pillow 缺失或解码失败时回退到原图。
        静态图：校正 EXIF 方向，按 max_image_edge 等比压缩，透明图合成白底避免发黑。
        """
        mime_lower = (mime or "").lower()

        # ---- 动图抽帧分支（支持 GIF、动态 WebP、APNG）
        if self._gif_as_contact_sheet() and mime_lower in (
            "image/gif",
            "image/webp",
            "image/png",
        ):
            try:
                count = self._safe_frame_count(frame_count)
                edge = self._gif_max_edge()
                res = _make_animated_contact_sheet_jpeg(path, count, edge)
                if res is not None:
                    raw, gif_meta = res
                    return raw, "image/jpeg", True, gif_meta
            except ImportError:
                if mime_lower == "image/gif":
                    logger.debug("[visual_recall] Pillow 未安装，动图回退到原图")
            except Exception as e:
                logger.warning(f"[visual_recall] 动图抽帧失败，回退原图 {path}: {e}")

        # ---- 静态图分支
        raw = path.read_bytes()
        max_edge = self._int_conf("max_image_edge", 1280)

        if max_edge <= 0:
            return raw, mime, False, None

        try:
            from PIL import Image, ImageOps

            with Image.open(io.BytesIO(raw)) as img:
                transposed = ImageOps.exif_transpose(img)
                rotated = transposed is not img
                if (
                    not rotated
                    and max(transposed.size) <= max_edge
                    and len(raw) <= 800_000
                ):
                    return raw, mime, False, None

                work = transposed.copy() if not rotated else transposed
                if max(work.size) > max_edge:
                    work.thumbnail((max_edge, max_edge), Image.LANCZOS)
                work = _flatten_to_rgb(work)
                buf = io.BytesIO()
                work.save(buf, format="JPEG", quality=82)
                return buf.getvalue(), "image/jpeg", False, None
        except ImportError:
            return raw, mime, False, None
        except Exception as e:
            logger.debug(f"[visual_recall] 压缩失败，使用原图 {path}: {e}")
            return raw, mime, False, None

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

    @staticmethod
    def _parse_positive_int(raw: Any) -> int | None:
        if raw is None:
            return None
        try:
            val = int(str(raw).strip().lstrip("#"))
            return val if val > 0 else None
        except (TypeError, ValueError):
            return None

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
            number = self._parse_positive_int(value)
            if number is not None and number not in result:
                result.append(number)
        return result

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
