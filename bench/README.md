# 只替换输出层，浏览器解码能快多少？

在 Intel Core Ultra 5 245K、Linux x86-64、无头 Chrome 155.0.8059.84 上，SmolLM2-135M-Instruct 的 SIMD 输出层跑到 **19.19 token/s**。同一 Wasm 产物切换到 MoonQuant 标量输出层是 **6.59 token/s**，未改动的 MoonLM JS 是 **11.86 token/s**。三条路径在每轮都生成了相同的 8 个 token。

| 单 Worker、贪心生成 | 模型加载（单次） | 首 token（中位数） | 后续解码（中位数） |
| --- | ---: | ---: | ---: |
| 上游 MoonLM JS | 213 ms | 417 ms | 11.86 token/s |
| Wasm + MoonQuant 标量输出层 | 212 ms | 752 ms | 6.59 token/s |
| Wasm + MoonQuant SIMD 输出层 | 220 ms | 264 ms | 19.19 token/s |

**如何解释：** 两条 Wasm 路径的其余层相同，解码吞吐相差 2.91 倍。与上游 JS 相比，SIMD 路径的整模型吞吐是 1.62 倍；这项比较同时改变了编译后端，不能把差异全部归因于输出层。这里仅测了一个模型、一条短提示词和一台机器。

## 复现这组数字

- [模型文件](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf)：144,811,360 字节。提示词为 `The capital of France is`，贪心生成 8 个 token。
- [MoonLM 基线](https://github.com/soehi/moonlm/tree/a95787ab1e81d93c3cbe2f751ee8bf9ab43021a6) 直接从固定提交构建；两条 Wasm 路径通过同一个 release 产物运行。工具链为 `moonc v1.0.0-rc2+ca74ebe6d`。
- 每种实现独立加载一次，预热一轮、计时三轮。加载含本地文件读取与模型解析，不含 JS/Wasm 的编译。首 token 从生成开始计时；解码速率按 `(生成数 − 1) / 首 token 至生成完成的秒数` 计算。Wasm 各轮结束时的线性内存容量为 292.375 MiB，不代表浏览器进程的峰值内存。

准备 MoonBit、Node.js 22 和本机 Google Chrome，在仓库根目录运行：

```sh
bash web/build.sh
bash bench/build-js.sh
npm install --prefix .integration/runner playwright@1.66.0-alpha-2026-11-18
NODE_PATH="$PWD/.integration/runner/node_modules" node bench/browser.cjs /path/to/SmolLM2-135M-Instruct-Q8_0.gguf > results.json
```

脚本只在回环地址提供静态代码；模型由本地文件选择器读入。若后端生成的 token ID 不一致，脚本以非零状态退出。[原始结果](results/chrome-smollm2.json) 包含每轮计时和完整 ID 序列。
