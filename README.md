# hymt3-rt

A small C++20/HIP runtime for Tencent Hy-MT3-1.8B (Q4_K_M GGUF) on the AMD Radeon 890M.<br>
Use it with Immersive Translate to translate whole webpages locally through an OpenAI-compatible API.

一开始只是想花个周末，让家里的核显给**沉浸式翻译**当后端。这样看外文网页时，原文就能留在本机。折腾着折腾着，服务一直开着，我们也每天都在用。

我们把两样东西写死了。硬件是 **AMD Ryzen AI 9 HX 370 / Radeon 890M**（`gfx1150`，RDNA 3.5 核显，16 CU / Wave32，2 MB L2，LPDDR5X UMA），模型是 **`tencent/Hy-MT3-1.8B` 的 `Q4_K_M` GGUF**。

用 `llama.cpp` 翻一句话已经挺快了。可一点「翻译网页」，几十个短段落就一起涌进来。每个请求开头都是同一大段系统提示词，真正要翻的可能只有几个字，还夹着行内 HTML 标签和占位符。能不能让整页都早点翻完？

既然机器和模型都固定了，我们干脆用 C++20 和 HIP 自己写了一套。权重按 890M 的读取顺序重排，共用的提示词前缀按页缓存，剩下的段落凑成一批交给核显。拿 32 个网页请求回放，16 并发下，原来用 `llama.cpp` Vulkan 要等 21 秒左右，现在是 14 秒左右。

推理核心、分词器和 HTTP 服务编在一起，可执行文件约 **550 KB**。它直接链接 HIP runtime，除系统库和 HIP 外零依赖，省去了 `llama.cpp` 和 `ggml`。

代价是放弃了通用 LLM 服务器的灵活性。模型维度和每组权重的量化格式都固定在代码里。其他 RDNA 3 / 3.5 芯片可以在编译时用 `make ARCH=...` 指定自己的目标架构，兼容性和性能得自己试。

## 跑起来

准备一台能用 ROCm/HIP 的 Linux 机器，装好 `hipcc`、`make` 和 `curl`。在仓库根目录执行下面的命令，下载腾讯官方的量化文件。请用这一份，同名的第三方 `Q4_K_M` 可能给不同层用了不同的量化格式。

```bash
mkdir -p "$HOME/models" cache
curl -fL --retry 3 \
  -o "$HOME/models/Hy-MT3-1.8B-Q4_K_M.gguf" \
  https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf
```

默认编译目标是 `gfx1150`。如果用 TheRock，把 `/opt/rocm` 换成包含 `bin/hipcc` 的 ROCm 安装目录。

```bash
ROCM_PATH=/opt/rocm make

./hymt3-rt \
  --model "$HOME/models/Hy-MT3-1.8B-Q4_K_M.gguf" \
  --cache cache/hymt3-q4km-tile16.bin \
  --host 127.0.0.1 \
  --port 8082 \
  --max-batch 16
```

第一次启动会把权重无损重排成 Tile-16 布局，写到 `--cache` 指定的文件里。下次启动会复用它。原始 GGUF 也要留着，分词器还得从里面读词表。

看到 `listening on` 后，另开一个终端，试试翻译一段带链接的文字。

```bash
curl -fsS http://127.0.0.1:8082/health
curl -fsS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hy-mt3-1.8b",
    "messages": [
      {"role": "system", "content": "翻译成简体中文，保留 HTML 标签和属性，只输出译文。"},
      {"role": "user", "content": "Read the <a href=\"/docs\">guide</a> before you start."}
    ],
    "temperature": 0,
    "max_tokens": 128
  }'
curl -fsS http://127.0.0.1:8082/metrics
```

`/health` 应返回 `{"status":"ok"}`，译文在 `choices[0].message.content` 里。把翻译请求再发一次，看看 `usage.prompt_tokens_details.cached_tokens`，就能知道这次复用了多少个输入 token。

## 接入沉浸式翻译

在扩展的「设置 → 翻译服务」里选 **OpenAI**，启用自定义 API，填入完整的 Chat Completions 地址。下面假设浏览器和服务跑在同一台机器上。

| 设置 | 填什么 |
| --- | --- |
| 自定义 URL，直连 | `http://127.0.0.1:8082/v1/chat/completions` |
| 自定义 URL，走可选网关 | `http://127.0.0.1:18082/v1/chat/completions` |
| 自定义模型 | `hy-mt3-1.8b`，和 `GET /v1/models` 一致。服务端接受任意模型名，实际加载哪个模型由 `--model` 决定 |
| API Key | 填 `local` 或任意非空占位符，服务端不校验密钥 |
| 请求并发数 | **16–24**，可以先试 16，长网页再试 24 |

保存后选中这个服务，打开一篇外文网页，点「翻译网页」。想确认请求确实到了本机，可以再看一次 `/metrics` 里的 `hymt3_rt_requests_completed`。

**浏览器开到 24 并发，服务端依然用 `--max-batch 16`。** 这里的并发数指同时在途的请求数，和扩展里的「每秒最大请求数」是两个概念。

多送几段过来，核显就能用 WMMA 把多段的矩阵运算合在一起做。生成译文（decode）时一次最多跑 16 路。当 16 路都占满、而且队列里能凑出至少 2 路待处理输入时（token 预算和 KV 缓存有余量），调度器会提前接纳最多 8 个请求合批做 prefill；两轮前瞻之间，正在翻译的段落也会先推进 decode，不会被饿死。

这套调度策略在测试里叫 `ahead_fair`，默认就启用。在 659 个网页请求的 24 并发回放里，它把吞吐从 7.705 提到了 8.508 请求/秒，单请求 p95 延迟降了近一成；低并发（4 并发）下则保持原有行为，没有回退。

### 什么时候加网关

平时可以直连。如果经常一口气翻好几个标签页，或者扩展省略了 `max_tokens`，可以在仓库根目录再开一个终端，启动 [Python 标准库网关](gateway/gateway.py)，然后把扩展的 URL 换成上表的 `18082` 地址。

```bash
python3 gateway/gateway.py
```

网关默认同时放行 24 个请求，最多排队 256 个。队列满了或等了 120 秒还没轮到，就返回 HTTP 429。用 `curl -fsS http://127.0.0.1:18082/healthz` 可以看正在处理和排队的请求数。

直连时省略输出长度参数，服务端默认最多生成 256 个 token。网关会给既没填 `max_tokens` 也没填 `max_completion_tokens` 的请求按原文字符数估算上限，范围是 128–512 个 token。这样短句偶尔开始重复时能早点停下来，把位置让给下一段，长段落也能多留些空间。

遇到带行内 HTML 占位标签（如 `<span id=6>`、`<span>`、`<a>`）的非流式请求时，网关也会顺手修补 1.8B 小模型偶发的标签小毛病——比如把引号吞进标签（`<span id=6">`）、句尾多补 `</span>`、漏写 `>` 或丢掉开头 `<span>`。需要纯透传时设 `HYGW_TAG_REPAIR=0` 即可关闭，`/healthz` 里的 `tag_repairs` 会统计累计修复次数。

### 用 systemd 常驻（可选）

[示例服务](examples/) 假设仓库在 `~/hymt3-rt`，模型和缓存放在上面的路径。仓库放在别处的话，先改好服务文件里的 `%h/hymt3-rt`。用 Ctrl+C 停掉前台进程，腾出端口，再从仓库根目录运行。

```bash
mkdir -p ~/.config/systemd/user
cp examples/hymt3-rt.service examples/hymt3-gateway.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now hymt3-rt.service

# 需要网关时再执行这一行
systemctl --user enable --now hymt3-gateway.service
```

## 在 890M 上实测有多快

单路 decode 是 **63.3 tok/s**，同机 `llama.cpp` Vulkan `dot2` 是 43.2 tok/s。翻整页时，我们更关心最后一段什么时候返回。

**32 个网页翻译请求，冷缓存回放。** 统一用 16 并发、FIFO、贪心解码和完整词表。

| 引擎 | 吞吐（QPS） | 全部完成耗时 |
| --- | ---: | ---: |
| `llama.cpp` Vulkan 原版 | 1.45–1.47 | 21.8–22.1 秒 |
| `llama.cpp` Vulkan `dot2` | 1.52–1.53 | 20.9–21.0 秒 |
| `hymt3-rt` | **2.23–2.25** | **14.2–14.4 秒** |

**另取 659 个沉浸式翻译的真实请求回放。** 这次把并发固定在 24，只改调度方式，看看提前处理下一批段落能省多少时间。

| FIFO 调度方式 | 吞吐（QPS） | 单请求 p95 延迟 |
| --- | ---: | ---: |
| 只用 16 个槽位 | 7.705 | 4.961 秒 |
| `ahead_fair`，16 路 decode + 最多 8 路前瞻 | **8.508** | **4.483 秒** |

日常用沉浸式翻译连续跑了 **3 天**，约 950 个请求全部返回 HTTP 200，零错误、零重启。前缀缓存命中率为 **78–86%**。

为什么把 decode 加宽到 24 路反而更慢？我们在[架构笔记](docs/ARCHITECTURE.md)里记录了这些实验，也写了 WMMA kernel、HIP Graph 和分页 KV 缓存的实现细节。
