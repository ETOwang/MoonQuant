name = "etowang/moonquant"

version = "0.1.0"

readme = "README.md"

repository = "https://github.com/ETOwang/MoonQuant"

license = "Apache-2.0"

description = "Packed GGUF Q8_0 matrix-vector kernels for MoonBit"

keywords = [ "moonbit", "gguf", "q8_0", "matvec", "simd", "inference" ]

preferred_target = "wasm"

supported_targets = "+wasm +native"

import {
  "soehi/gguf@0.1.3",
}
