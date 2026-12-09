///|
async fn main {
  guard @env.args() is [_, path, name] else {
    fail("usage: projection MODEL.gguf TENSOR")
  }
  let data = @fs.read_binary(path[:])
  let file = match @gguf.parse(data) {
    Ok(f) => f
    Err(e) => fail(e.message())
  }
  let matrix = @binding.bind(file, name)
  let index = file.index_of_tensor(name).unwrap()
  let t = file.tensors[index]
  let cols = t.dims[0].to_int()
  let rows = t.dims[1].to_int()
  let span = file.tensor_span(index).unwrap()
  let x = FixedArray::makei(cols, i => {
    Float::from_double((i * 73 % 251 - 125).to_double() / 101.0)
  })
  // Independent oracle: expand just one row at a time using the GGUF reader.
  let row : FixedArray[Float] = FixedArray::make(cols, 0)
  let reference = FixedArray::makei(rows, r => {
    let base = span.start + r * (span.byte_len / rows)
    @tensor.dequant_into(
      data,
      base.to_int64(),
      t.ggml_type(),
      cols.to_int64(),
      row,
      0,
    ).unwrap()
    let mut sum = 0.0
    for i in 0..<cols {
      sum += row[i].to_double() * x[i].to_double()
    }
    Float::from_double(sum)
  })
  let out : FixedArray[Float] = FixedArray::make(rows, 0)
  println("\{name}: \{rows} x \{cols}")
  for
    (label, kernel) in [
      ("scalar", @moonquant.Scalar),
      ("simd", @moonquant.Simd),
    ] {
    matrix.matvec(x, out, kernel~)
    let mut squares = 0.0
    let mut maximum = 0.0
    for r in 0..<rows {
      let error = (reference[r].to_double() - out[r].to_double()).abs()
      guard error <= 1.0e-4 * (1.0 + reference[r].to_double().abs()) else {
        fail("\{label} mismatch at row \{r}: \{error}")
      }
      maximum = maximum.max(error)
      squares += error * error
    }
    let times = Array::makei(7, _ => {
      let start = @bench.monotonic_clock_start()
      matrix.matvec(x, out, kernel~)
      @bench.monotonic_clock_end(start) / 1000.0
    })
    times.sort()
    println(
      "\{label}: max_abs=\{maximum} rms=\{(squares / rows.to_double()).sqrt()} median_ms=\{times[3]}",
    )
  }
}
