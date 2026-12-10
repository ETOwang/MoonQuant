# 在浏览器里对比三种推理后端

从源码运行时，先在根目录执行 `bash web/build.sh`，再用 `python3 -m http.server 8000 --bind 127.0.0.1 --directory web` 启动。下载演示包时，解压后进入目录，直接运行 `python3 -m http.server 8000 --bind 127.0.0.1`。打开 <http://127.0.0.1:8000/>，选取本机 GGUF 文件后，点击“对比三种后端”，依次运行 Wasm SIMD、Wasm 标量和原版 MoonLM JS。页面保留各后端的首 token 延迟与解码吞吐，并逐项核对生成的 token ID；修改提示词或长度会清空旧对照。若只想生成一次，选定后端再点“开始生成”。模型和提示词不会上传。

切换两种 Wasm 内核时，Worker 复用已驻留的模型；切换至 JS 时会释放 Wasm Worker，再从同一个本地文件加载。任何时候都可以“停止并卸载”。

## 在别的页面调用 Worker

Wasm 使用 `worker.js`，原版 JS 使用 `upstream-worker.js`。两者接受同样的消息：

1. 发送 `{type: 'load', file}`，等待 `ready`。加载耗时包含读取与解析，不含 Wasm 或 JS 模块的编译。
2. 发送 `{type: 'generate', prompt, limit: 16, kernel: 'simd'}`。Wasm Worker 支持 `simd`、`scalar`；JS Worker 使用上游默认内核。每个 `token` 消息带有 token ID 和可以直接追加的 UTF-8 文本。
3. `done` 返回 `tokens`、`firstMs`、`decodeTps`。不足两个 token 时没有解码吞吐；Wasm 还返回线性内存容量 `wasmMiB`。浏览器进程的峰值内存由[独立基准脚本](../bench/README.md)采集。错误通过 `type: 'error'` 消息返回，用 `worker.terminate()` 停止并释放模型。
