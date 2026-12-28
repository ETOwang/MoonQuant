# MoonQuant

纯 MoonBit 的 GGUF `Q8_0` 矩阵向量乘法库，计算 `output = W × input`。标量与 SIMD 内核直接读取压缩权重，不复制整层权重，不使用 C/C++ FFI。

首版支持 `Q8_0` 单线程解码；模型解析、分词、注意力、KV cache 和采样由调用方或 `soehi/gguf`、MoonLM 提供。其他量化格式、WebGPU、训练和多线程调度不在首版范围内。

需要 MoonBit 1.0 RC3 或更高版本（验证版本：`moonc v1.0.0-rc3+59b6157b9`）。

## 示例

```sh
moon run examples/matvec --target wasm
```

输出为 `5`：缩放因子为 0.5，前两个权重为 4 和 -2，前两个激活为 3 和 1，即 `0.5 × (4 × 3 + (-2) × 1)`。代码见 [examples/matvec/main.mbt](examples/matvec/main.mbt)。

## 使用

在 `moon.mod` 中添加依赖 `"etowang/moonquant@0.1.0"`（或运行 `moon add etowang/moonquant@0.1.0`），在 `moon.pkg` 中导入 `"etowang/moonquant"`。

```moonbit
let matrix = @moonquant.Q8Matrix::new(model_bytes[start:end], rows~, cols~)
matrix.matvec(input, output)
```

- `rows` 是输出维度，`cols` 是输入维度；两者必须大于 0，`cols` 必须是 32 的倍数。
- 权重切片长度必须等于 `rows × (cols / 32) × 34` 字节，不含 GGUF 对齐填充。每块为 2 字节小端 FP16 缩放因子加 32 个有符号 int8 权重。
- `input` 和 `output` 是长度分别为 `cols`、`rows` 的不同 `FixedArray[Float]`；尺寸不符或共用缓冲区时抛出 `ShapeError`。
- 默认使用 `Simd`，传入 `kernel=Scalar` 使用标量参考实现。
- 同一输入需要复用时可调用 `pack_input` / `matvec_packed`，窗口版本为 `pack_input_at` / `matvec_packed_at`。
- 窗口投影使用 `matvec_at(input, input_start, output, output_start)`；输入输出窗口不能重叠。
- 使用 `soehi/gguf` 时，可用 `etowang/moonquant/tensor` 包的 `bind(file, name)` 按张量名获取矩阵。

## 浏览器演示

```sh
moon update
bash web/build.sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

打开 `http://127.0.0.1:8000/`，选择本机 GGUF 文件后可运行 Wasm SIMD、Wasm 标量和原版 MoonLM JS，并核对生成的 token ID。模型与提示词只在本机处理。参见 [web/README.md](web/README.md)、[integration/README.md](integration/README.md) 和 [bench/README.md](bench/README.md)。

## 验证

```sh
moon test --target wasm
moon test --target native
```

完整验证需要 Node.js 22、Chrome 和固定版本的 SmolLM2 GGUF：

```sh
moon update
npm install --prefix .integration/runner playwright@1.66.0-alpha-2026-11-18
NODE_PATH="$PWD/.integration/runner/node_modules" bash integration/verify.sh /path/to/SmolLM2-135M-Instruct-Q8_0.gguf
```

GitHub Actions 在 [.github/workflows/verify.yml](.github/workflows/verify.yml) 中运行格式检查、检查、构建、测试、浏览器验证和 logits 对照，并生成 `moonquant-offline-demo` 离线演示包。

单独检查输出层：

```sh
moon run tools/projection --release --target native -- /path/to/model.gguf token_embd.weight
```

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。第三方来源与许可证见 [NOTICE.md](NOTICE.md)。
