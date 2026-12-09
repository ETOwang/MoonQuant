# 在 MoonLM 中替换 Q8_0 投影

在根目录运行 `bash integration/prepare.sh`。脚本检出[固定版本的 MoonLM](https://github.com/soehi/moonlm/tree/a95787ab1e81d93c3cbe2f751ee8bf9ab43021a6)，在独立的本地检出目录套用补丁。上游调用 `model.forward(token, pos)` 仍走原来的实现。适配源码也已发布在 [MoonLM fork 的 moonquant-integration 分支](https://github.com/ETOwang/moonquant-moonlm/tree/c0beea9a48b1e682bc3b4922541c571f96b475b6)。

```moonbit
let weights = @moonquant_integration.ProjectionSet::bind(model)
let project = weights.with_kernel(Simd)
model.forward(token, pos, matrix_projection=project)
```

模型装入后绑定一次，之后的 token 复用同一份权重切片。适配范围包括注意力 Q/K/V/O、前馈 gate/up/down 和最终 logits 投影，支持绑定词嵌入的输出层。非 `Q8_0` 投影、词嵌入取行、归一化、注意力、KV cache、分词和采样仍由 MoonLM 处理。如果只想对照输出层，原 `output_projection=` 接口仍可单独使用。

## 对照全部 logits

```sh
cd .integration
moon build ../integration/parity --release --target native
_build/native/release/build/etowang/moonquant_integration/parity/parity.exe /path/to/model.gguf
moon build ../integration/parity --release --target wasm
moonrun _build/wasm/release/build/etowang/moonquant_integration/parity/parity.wasm /path/to/model.gguf
```

工具分别对照标量和 SIMD，在 4 个固定 token 位置报告所有 logits 的最大绝对误差和均方根误差，核对最高分 token 并记录前两名分差。
