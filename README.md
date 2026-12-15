# visual_recall

让 AstrBot 里的 Agent **根据语境按需回看会话中出现过的历史图片**，无需引用图片，也不用在消息中附带图片，也不需要开启图片上下文。

适用场景：用户在群里连发多张图片后，中间插入几轮文字对话，模型想引用前面某张图时无需让用户重发。与当前话题无关的旧图会被忽略，不会每轮都把图片塞进上下文。

## 核心设计：先看候选，再决定是否加载图片

3.0 起把「判断相关性」放在图片 token 产生之前，分两步：

1. **列候选（纯文本）**：模型无参调用 `recall_image`，或只传 `query` 关键词，插件只返回一小段文字候选——序号、相对时间、类型、配文摘要。**这一阶段不加载任何图片**。
2. **按序号取图**：模型确认某张图与当前问题相关后，再用 `seq` / `seqs` 加载真实图片。未确认相关就不加载；`query` 没命中时也只提示「没找到」，绝不回退到最近一张直接发图。

这样无关问题最多花掉几十个文本 token，而不是几千个视觉 token。对话里没有图片、或问题与历史图片无关时，模型会直接忽略这个工具。

## 工作原理

1. **捕获留档**：监听全部消息，按文件头魔数识别真实图片格式（避免无后缀临时文件导致格式误判），同步复制至插件数据目录并写入 SQLite 索引（含发送者昵称与内容哈希）。支持捕获引用消息中的图片、短时连发同图去重、物理文件哈希复用；若同一用户先发无配文图、紧接着在 30 秒内补充纯文本，会自动关联为该图说明。

2. **告知存在图片**：`on_agent_begin` 钩子只注入**一行固定提示**「本会话存在此前发送过的图片」，不含图片清单、数量、时间和用户配文（若本会话只有当前消息自带的图则不注入）。内容跨轮稳定，有利于 prompt cache；也避免用户写的配文进入高权限的 system 角色。Agent 模式不会触发 `on_llm_request`，因此这里是唯一合适的注入点。

3. **两步召回（含缩略图目录）**：模型需要时调用 `recall_image`。无参 / `query` / `sender` / `before_seq` 返回文本候选；当多张候选无文字说明难以分辨时，可传 `preview=true` 拼成一张低清缩略图目录预览（仅消耗 1 张图 token）；确认后用 `seq` / `seqs` 返回携带 base64 的 `CallToolResult`。AstrBot 的 `tool_loop_agent_runner.py` 会缓存图片，并追加一条携带真实图片的 user 消息，模型才真正「看到」图片，而不是只拿到文件路径。

4. **当前消息去重**：如果模型要看的图就在当前这条消息里，工具只回一句「该图已可见，无需召回」，不重复消耗视觉 token。

5. **动图自动抽帧与图像兼容**：识别到多帧动图（GIF / 动态 WebP / APNG）时，按等间隔抽若干帧（默认 8 帧），拼成 `cols×rows` 的 contact sheet 静态预览图，每格左上角标 `#K` 表示**真实原始帧号**。透明通道图片（PNG/WebP/GIF 表情包）自动合成白底避免黑底黑字；手机照片自动按 EXIF 校正方向。需要 Pillow，未安装时回退原图。加载时可用 `frame_count` 临时调整帧数。

## 前置条件

1. **主模型供应商必须支持视觉**（硬条件）。runner 会检查 provider 的 `modalities`，不含 `image` 时只保留图片路径文字，模型看不到图像内容。

2. **AstrBot 版本够新**。本插件按 master 源码实现，依赖 `add_llm_tools`（v4.5.1+）、`on_agent_begin` 钩子，以及 runner 中「把工具返回的图片回注给 LLM」的逻辑（`tool_image_cache`）。版本过旧时工具能调通，但模型看不到图。

3. **Pillow 需要安装**（根目录已附带 `requirements.txt`）。AstrBot 在安装 / 加载插件时会自动执行 `pip install -r requirements.txt`，**无需手动操作**。自动安装失败时手动执行：

   ```bash
   pip install "Pillow>=10.0.0"
   # 或进入插件目录后：
   # pip install -r requirements.txt
   ```

   Pillow 缺失时的降级行为：图片压缩与 GIF 自动抽帧失效。`recall_image` 仍可用，GIF 回退成原文件（多数模型只渲染第 1 帧），静态图按原图返回、不压缩。

## 安装

在 AstrBot 控制台「插件市场 → 已安装 → 上传插件」上传即可（AstrBot 会自动读取 `requirements.txt` 安装 Pillow）。如果提示 AstrBot 版本不匹配，说明版本低于 4.17.0，需要先升级。

目录结构：

```
astrbot_plugin_visual_recall/
├── metadata.yaml        AstrBot 据此识别插件（必需）
├── main.py              捕获、静态提示、清理、调试命令
├── tools.py             recall_image 工具（候选优先 + 按需加载）
├── storage.py           SQLite 索引与配文净化
├── _conf_schema.json    配置项
└── requirements.txt     Python 依赖（Pillow），安装时自动 pip 安装
```

## 配置

| 配置项 | 默认 | 说明 |
| --- | --- | --- |
| `enabled` | true | 总开关。关闭后不注册工具、不捕获图片 |
| `inject_index` | true | 是否注入那一行「本会话有历史图片」提示。关掉后模型基本不会再主动召回 |
| `list_limit` | 5 | 文本候选最多列几条（1-8） |
| `max_images_per_call` | 3 | 单次真正加载图片的上限（1-3） |
| `max_image_edge` | 1280 | 召回图片最大边长，超出等比压缩，0 关闭 |
| `gif_as_contact_sheet` | true | GIF 是否自动抽帧拼成预览图 |
| `gif_frame_count` | 8 | GIF 默认抽帧数（1-16） |
| `gif_max_edge` | 640 | GIF 预览图每帧的最大边长 |
| `max_store_mb` | 15 | 单张超过此大小不入索引 |
| `max_images_per_session` | 60 | 每会话最多保留多少张 |
| `keep_days` | 7 | 记录保留天数 |

`index_entries` 已弃用；如果旧配置里没有 `list_limit`，会回退读取它的值。运行中修改 `enabled` 需要重载插件。

## 工具与参数

| 工具 | 说明 |
| --- | --- |
| `recall_image` | 回看本会话历史图片；先文本候选，确认后再按序号加载 |

参数：

| 参数 | 说明 |
| --- | --- |
| `seq` | 加载单张图片，序号来自候选里的 `#N` |
| `seqs` | 一次加载多张做对比，上限由 `max_images_per_call` 控制（默认 3 个） |
| `query` | 按配文与发送者昵称检索，**只返回候选文本**，不直接发图 |
| `sender` | 按发送者昵称或 ID 模糊筛选（常用于群聊定位某人发的图） |
| `before_seq` | 游标翻页：列出序号小于此值的更早候选 |
| `preview` | 设为 `true` 时将候选拼为一张低清缩略图网格目录（适合无配文图片快速定位） |
| `limit` | 候选条数（1-8），默认取 `list_limit` |
| `frame_count` | 动图抽帧数（1-16），仅对动图生效，默认取 `gif_frame_count` |

## 指令

| 指令 | 说明 |
| --- | --- |
| `/vimg` | 查看本会话最近 10 张索引（调试用） |
| `/vimg #N` | 回发序号 `#N` 的原图与元信息 |
| `/vimg 关键词` | 按关键词搜索本会话已索引图片 |
| `/vimg_clear` | 清空当前会话的索引与图片文件（群聊仅限管理员） |

## 使用

1. 无需引用图片、无需附带图片，模型会根据语境决定是否回看。

   <img title="" src="docs/examples/1.jpg" alt="" width="1379">

2. 模型可先列候选，再按序号 / 时间 / 说明定位并加载。

   <img title="" src="docs/examples/2.jpg" alt="" width="330" data-align="inline"><img title="" src="docs/examples/3.jpg" alt="" width="282"><img title="" src="docs/examples/4.jpg" alt="" width="479" data-align="left">

自测流程：

1. 在会话里发一张图，附带一句文字（比如「这是柜门」）。
2. 发送 `/vimg`，应看到索引列表，例如 `#1 09-03 14:22 这是柜门`。
3. 隔一轮后问关于这张图的问题，例如「刚才那张柜门是什么颜色」。
4. 观察日志：模型应先用无参或 `query` 调用拿候选，再调用 `seq` 取图；回答能描述图片内容即链路打通。

## 从 2.x 升级

- 两个工具合并为一个 `recall_image`；`recall_gif_frames` 已移除，GIF 用 `recall_image` + `frame_count` 即可。
- 每轮完整清单改为一行固定提示，候选改由工具按需返回。
- `query` 未命中不再回退最近图片，只返回候选文本。
- 新增 `list_limit`；`max_images_per_call` 上限收紧到 3。
- 插件启动时会强制清理一次过期记录，避免闲置会话永远注入提示。

## 补充说明

- 只能看到**本插件安装之后**发送的图片，更早的历史图片没有索引。
- 索引按会话隔离（`unified_msg_origin`），群 A 的图不会出现在群 B。
- 关键词检索匹配的是图片发送时**伴随的文字**。发图时没配文字就只能靠序号定位。
- 每次真正加载图片都会把图送进上下文，消耗视觉 token；图片多或体积大时把 `max_image_edge` 调小。
- 图片文件占用磁盘，由 `max_images_per_session` 和 `keep_days` 控制，清理每小时最多触发一次（启动时额外触发一次）。
- **主模型必须支持视觉，否则会失效。**
- **GIF 默认抽帧成接触印片**（按 `gif_frame_count` 等间隔采样，按 `cols×rows` 网格拼接）。想直接看原 GIF 就把 `gif_as_contact_sheet` 设为 `false`；需要更多 / 更少帧时在工具调用里传 `frame_count`。抽帧与拼图依赖 Pillow。
