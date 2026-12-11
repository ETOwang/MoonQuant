# 第三方来源

| 项目 | 在 MoonQuant 中的用途 | 许可证 |
| --- | --- | --- |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | 查阅 GGUF、`Q8_0` 布局及数值参考；不嵌入其内核源码。 | [MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) |
| [soehi/gguf 0.1.3](https://mooncakes.io/docs/soehi/gguf) | 作为独立依赖解析 GGUF；其解量化函数也用作投影对照。 | [Apache-2.0](https://github.com/soehi/gguf/blob/main/LICENSE) |
| [soehi/moonlm](https://github.com/soehi/moonlm/tree/a95787ab1e81d93c3cbe2f751ee8bf9ab43021a6) | 提供分词、模型前向及采样。原始 JS 构建用作基线；Wasm 集成应用本仓库的投影补丁。 | [Apache-2.0](https://github.com/soehi/moonlm/blob/a95787ab1e81d93c3cbe2f751ee8bf9ab43021a6/LICENSE) · [上游 NOTICE](https://github.com/soehi/moonlm/blob/a95787ab1e81d93c3cbe2f751ee8bf9ab43021a6/NOTICE) |
| [Unicode Character Database 15.1.0](https://www.unicode.org/Public/15.1.0/ucd/ReadMe.txt) | © 2023 Unicode®, Inc. MoonLM 通过 Python 的 Unicode 数据生成字母、数字和空白区间；这些分词数据内嵌于离线演示的 `decoder.wasm` 和 `upstream.js`。 | [Unicode License v3（Unicode-3.0）](third-party/unicode/LICENSE.txt) · [官方许可原文](https://www.unicode.org/license.txt) |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | 验证用模型，[GGUF 转换](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf)由 bartowski 提供。模型文件由使用者自行下载，仓库不附带权重。 | [Apache-2.0（模型卡）](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |

MoonQuant 的 MoonBit 内核、适配代码和性能验证由本项目维护，许可证见 [LICENSE](LICENSE)。
