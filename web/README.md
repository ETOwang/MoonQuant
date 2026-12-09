# 在浏览器 Worker 中调用 MoonLM

在项目根目录运行 `bash web/build.sh`，再用 `python3 -m http.server 8000 --bind 127.0.0.1 --directory web` 提供静态文件。在同源页面创建 `new Worker('./worker.js', {type: 'module'})`。模型从用户选取的本地 File 分块写入 Wasm 内存，不会通过 HTTP 上传。

1. 发送 `{type: 'load', file}`，等待 `ready`。加载耗时从分配文件缓冲区起算，包含读取与解析，不含 Wasm 编译。
2. 发送 `{type: 'generate', prompt, limit: 16, kernel: 'simd'}`。每个 `token` 消息带有 token ID 和可安全追加的 UTF-8 文本。选择 `scalar` 可在同一 Wasm 产物中对照。
3. `done` 返回生成数、首 token 毫秒数、首 token 之后的吞吐，以及当前 Wasm 线性内存容量（不等于浏览器峰值内存）。不足两个 token 时不计算吞吐。错误通过 `error.message` 返回；调用方可用 `worker.terminate()` 立即停止并释放模型。

打开 http://127.0.0.1:8000/ ，选择模型后输入提示词并开始生成。切换内核时不需重新加载文件；“停止并卸载”会终止 Worker 并释放它持有的模型。
