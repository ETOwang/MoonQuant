# MoonLM 输出层适配

在 MoonQuant 根目录运行 `bash integration/prepare.sh`。它检出[固定版本的 MoonLM](https://github.com/soehi/moonlm/tree/a95787ab1e81d93c3cbe2f751ee8bf9ab43021a6)，在本地应用输出投影补丁，并生成 MoonBit 工作区。MoonLM 原有的 `model.forward(token, pos)` 仍走上游实现。传入 `output_projection~` 时，只有最终归一化后的输出投影改走传入的内核，注意力、KV cache 和其余层保持一致。

```moonbit
let project = @moonquant_integration.output_projection(model, Simd)
model.forward(token, pos, output_projection=project)
```

`project` 在模型加载后构建一次，可供后续 token 复用。权重取自 MoonLM 选定的输出层，因此也支持复用词嵌入权重的模型。

在生成的工作区中运行 `moon build ../integration/parity --release --target native`，再执行 `_build/native/release/build/etowang/moonquant_integration/parity/parity.exe /path/to/model.gguf`。该工具用固定 token 序列逐位置比较上游和 SIMD 的全部 logits、最高分 token 及前两名分差。
