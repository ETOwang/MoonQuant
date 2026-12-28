# MoonQuant

MoonQuant 是纯 MoonBit 的 GGUF `Q8_0` 矩阵向量乘法库。推理引擎把已解析的权重切片交给它，就能计算一层投影 `output = W × input`。标量与 SIMD 内核都直接读取原始压缩块，不复制整层权重，也不需要 C/C++ FFI。

首版聚焦 `Q8_0` 的单线程解码；GGUF 解析、分词、注意力、KV cache 与采样由 `soehi/gguf` 和 MoonLM 提供。其他量化格式、WebGPU、训练和多线程调度不在首版范围内。

## 在浏览器里跑一个真实模型

安装 MoonBit 1.0 RC3 或更高版本后，在仓库根目录运行（首次需要更新 Mooncakes 索引）：

```sh
moon update
bash web/build.sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

打开 [本地推理台](http://127.0.0.1:8000/)，选择 [SmolLM2-135M-Instruct-Q8_0.gguf](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/blob/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf)，输入提示词并生成。模型留在本机的 Worker，同一份已加载的权重可以切换标量与 SIMD；点击“对比三种后端”可同时查看原版 MoonLM JS 与两种 Wasm 内核的实测结果，以及生成 token ID 是否一致。MoonLM 负责分词与模型前向，MoonQuant 计算所有符合条件的 `Q8_0` 投影。[对照数据与复现方式](bench/README.md) · [Worker 接口](web/README.md) · [MoonLM 适配](integration/README.md)

## 跑一个 32 列的投影

使用 MoonBit 1.0 RC3 或更高版本（验证版本：`moonc v1.0.0-rc3+59b6157b9`）。在仓库根目录运行：

```sh
moon run examples/matvec --target wasm
```

示例只构造一个块：缩放因子为 0.5，前两个权重为 4 和 −2，激活为 3 和 1，其余为零。输出应为 **5**，即 `0.5 × (4 × 3 − 2 × 1)`。完整代码见 [examples/matvec/main.mbt](examples/matvec/main.mbt)。

## 接入已解析的张量

在调用方的 `moon.mod` 中加入依赖 `"etowang/moonquant@0.1.0"`（也可运行 `moon add etowang/moonquant@0.1.0`），并在 `moon.pkg` 中导入 `"etowang/moonquant"`。如果加载器已经持有模型字节和张量起止位置，可以保留矩阵并在每次解码时复用：

```moonbit
let matrix = @moonquant.Q8Matrix::new(model_bytes[start:end], rows~, cols~)
matrix.matvec(input, output)
```

- `rows` 是输出维度，`cols` 是输入维度（GGUF 的最快变化维度）。两者必须大于零，`cols` 必须是 32 的倍数。
- 切片恰好包含 `rows × (cols / 32) × 34` 字节，不含对齐填充。行内每块以 2 字节小端 FP16 缩放因子开头，随后是 32 个有符号 int8 权重。
- 输入和输出是不同的 `FixedArray[Float]`，长度分别为 `cols` 和 `rows`。输出由调用方复用，每次完整覆盖；尺寸不符或输入输出共用缓冲区会抛出 `ShapeError`。
- 默认使用 `Simd`：每次调用把输入按四个浮点数分组一次，各行复用；每块在 FP32 向量中累加，再以双精度缩放、累加到行结果。传入 `kernel=Scalar` 可用双精度标量点积对照；两者的舍入顺序不同。
- 对同一输入做多个同列数的投影（例如注意力 Q/K/V）时，可用 `matrix.pack_input(input)` 打包一次并在各矩阵间复用，再调用 `matrix.matvec_packed(packed, output)`；它固定使用 `Simd` 内核，并校验打包宽度与输出长度。窗口版本为 `pack_input_at` 和 `matvec_packed_at`。`Q8Matrix::rows()`、`Q8Matrix::cols()` 与 `PackedInput::cols()` 可查询形状。

如果输入和输出是大缓冲区中的窗口，使用 `matrix.matvec_at(input, input_start, output, output_start)`。两个窗口可以共用底层缓冲区，但不能重叠。已有 `soehi/gguf` 的解析结果时，也可以用 `etowang/moonquant/tensor` 包的 `bind(file, name)` 直接按张量名获取矩阵。

## 验证

[GitHub Actions](https://github.com/ETOwang/MoonQuant/actions/workflows/verify.yml) 使用固定版本的 SmolLM2 GGUF 运行完整验证。成功的运行附有 `moonquant-offline-demo` 演示包：解压后用本地静态服务器打开，模型仍由使用者在本机选择。

本地只运行内核和解析适配测试：


```sh
moon test --target wasm
moon test --target native
```

准备 Node.js 22 和 Chrome 后，可一次运行真实模型的内核对照、逐位置 logits 对照和浏览器交互检查：

```sh
npm install --prefix .integration/runner playwright@1.66.0-alpha-2026-11-18
NODE_PATH="$PWD/.integration/runner/node_modules" bash integration/verify.sh /path/to/SmolLM2-135M-Instruct-Q8_0.gguf
```

只想检查真实输出层时，可运行 `moon run tools/projection --release --target native -- /path/to/model.gguf token_embd.weight`。对于使用绑定词嵌入的 SmolLM2，这就是输出层。工具逐行独立解量化并比较结果，报告最大绝对误差、均方根误差和单层耗时。整模型逐位置 logits 对照见 [MoonLM 适配说明](integration/README.md)。

格式参考：[ggml 的 Q8_0 块定义](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)。本项目使用 [Apache-2.0](LICENSE) 许可证，依赖和模型来源见 [第三方说明](NOTICE.md)。
