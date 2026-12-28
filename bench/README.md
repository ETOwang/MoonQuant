# 211 个 Q8_0 投影接入后的浏览器实测

在 Intel Core Ultra 5 245K、Linux x86-64、无头 Chrome 155.0.8059.84 上，SmolLM2-135M-Instruct 用 SIMD 跑到 **31.11 token/s**；原版 MoonLM JS 为 **11.44 token/s**。三个后端每轮生成的 8 个 token ID 相同。

| 单 Worker、贪心生成 | 模型加载（单次） | 首 token（中位数） | 后续解码（中位数） | Chrome 峰值 RSS |
| --- | ---: | ---: | ---: | ---: |
| 原版 MoonLM JS | 235 ms | 437 ms | 11.44 token/s | 1241 MiB |
| Wasm + MoonQuant 标量 | 210 ms | 2558 ms | 1.94 token/s | 1195 MiB |
| Wasm + MoonQuant SIMD | 218 ms | 159 ms | 31.11 token/s | 1163 MiB |

SIMD 相对原版 JS 的整模型解码吞吐为 2.72 倍，这项比较同时改变了编译后端。Wasm 标量是高精度参考路径，不能当作经过性能优化的部署基线。旧版只替换输出层的[原始数据](results/chrome-smollm2.json)仍可用于对照集成进度，两批数据并非同一次测量。

## 数值与内存口径

- native 和 Wasm 各对 4 个固定 token 位置比较全部 49,152 个 logits。标量与原版逐项一致。SIMD 最大绝对误差为 `9.16e-5`，最大单位置 RMS 误差为 `2.25e-5`；每个位置最高分 token 均一致。
- 所有测量均为单 Worker、单线程推理，未启用多线程调度。每种后端启动新的 Chrome 实例，使用独立 Worker 加载一个模型。预热一轮、计时三轮；加载含本地文件读取与解析，不含 JS/Wasm 编译。首 token 从生成开始计时；解码速率为 `(生成数 − 1) / 首 token 到生成完成的秒数`。
- 从装载至生成结束每隔约 50 ms 汇总 Chrome 进程树的 RSS，取最高样本。它包括浏览器基础开销，共享页可能重复计入，采样也可能错过瞬时峰值。对应空闲 RSS 为 909、908、900 MiB；两个 Wasm 模式各轮结束的线性内存容量均为 292.375 MiB。这些量都不等同于模型独占内存。

## 复现

[固定模型文件](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf)为 144,811,360 字节。测试提示词是 `The capital of France is`，最多生成 8 个 token，线程数为单线程（每条后端一个 Worker）。原始实测使用的工具链为 `moonc v1.0.0-rc2+ca74ebe6d`；当前源码已在 `moonc v1.0.0-rc3+59b6157b9` 下通过内核测试与构建验证，其中标量内核把激活的浮点转换移到循环外，并用有符号 int8 查表替代逐项转换，数值结果不变；上表数据未重新测量。JS 基线从[上游固定提交](https://github.com/soehi/moonlm/tree/a95787ab1e81d93c3cbe2f751ee8bf9ab43021a6)原样构建，两条 Wasm 路径使用同一个 release 产物。

准备 Linux、MoonBit、Node.js 22 和 Google Chrome，在根目录运行：

```sh
bash web/build.sh
npm install --prefix .integration/runner playwright@1.66.0-alpha-2026-11-18
NODE_PATH="$PWD/.integration/runner/node_modules" node bench/browser.cjs /path/to/SmolLM2-135M-Instruct-Q8_0.gguf > results.json
```

模型由本地文件选择器读入。任一后端生成的 token ID 不一致时，脚本以非零状态退出。[原始浏览器结果](results/chrome-smollm2-full.json) · [逐位置 logits（native）](results/parity-native.txt) · [逐位置 logits（Wasm）](results/parity-wasm.txt)
