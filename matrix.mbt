///|
#derive(Eq, Debug)
pub(all) enum Kernel {
  Scalar
  Simd
}

///|
#derive(Eq, Debug)
pub(all) suberror ShapeError {
  InvalidShape(rows~ : Int32, cols~ : Int32)
  WeightLength(expected~ : Int64, actual~ : Int32)
  InputLength(expected~ : Int32, actual~ : Int32)
  OutputLength(expected~ : Int32, actual~ : Int32)
  PackedWidth(expected~ : Int32, actual~ : Int32)
  InputWindow(start~ : Int32, width~ : Int32, capacity~ : Int32)
  OutputWindow(start~ : Int32, width~ : Int32, capacity~ : Int32)
  AliasedBuffers
}

///|
/// A row-major matrix backed by the caller's immutable Q8_0 tensor bytes.
struct Q8Matrix {
  weights : BytesView
  rows : Int32
  cols : Int32
}

///|
/// Input activations packed into SIMD groups once, then reused across
/// matrices with the same column count.
struct PackedInput {
  values : FixedArray[V128]
  cols : Int32
}

///|
/// Number of output rows.
pub fn Q8Matrix::rows(self : Q8Matrix) -> Int32 {
  self.rows
}

///|
/// Number of input columns, always a positive multiple of 32.
pub fn Q8Matrix::cols(self : Q8Matrix) -> Int32 {
  self.cols
}

///|
/// Number of input columns packed into this value.
pub fn PackedInput::cols(self : PackedInput) -> Int32 {
  self.cols
}

///|
/// Bind an exact tensor slice (without GGUF alignment padding), without copying it.
pub fn Q8Matrix::new(
  weights : BytesView,
  rows~ : Int32,
  cols~ : Int32,
) -> Q8Matrix raise ShapeError {
  guard rows > 0 && cols > 0 && cols % 32 == 0 else {
    raise InvalidShape(rows~, cols~)
  }
  let blocks = rows.to_int64() * (cols / 32).to_int64()
  let needed = blocks * 34L
  guard weights.length().to_int64() == needed else {
    raise WeightLength(expected=needed, actual=weights.length())
  }
  { weights, rows, cols, }
}

///|
/// Write W × input into output. Buffers must be distinct and match the matrix shape.
pub fn Q8Matrix::matvec(
  self : Q8Matrix,
  input : FixedArray[Float],
  output : FixedArray[Float],
  kernel~ : Kernel = Simd,
) -> Unit raise ShapeError {
  guard input.length() == self.cols else {
    raise InputLength(expected=self.cols, actual=input.length())
  }
  guard output.length() == self.rows else {
    raise OutputLength(expected=self.rows, actual=output.length())
  }
  guard !physical_equal(input, output) else { raise AliasedBuffers }
  self.project(input, 0, output, 0, kernel)
}

///|
/// Pack a full-length input for reuse by `matvec_packed`.
pub fn Q8Matrix::pack_input(
  self : Q8Matrix,
  input : FixedArray[Float],
) -> PackedInput raise ShapeError {
  guard input.length() == self.cols else {
    raise InputLength(expected=self.cols, actual=input.length())
  }
  { values: pack_groups(input[:]), cols: self.cols, }
}

///|
/// Pack an input window for reuse by `matvec_packed`.
pub fn Q8Matrix::pack_input_at(
  self : Q8Matrix,
  input : FixedArray[Float],
  input_start : Int32,
) -> PackedInput raise ShapeError {
  guard input_start >= 0 && input_start <= input.length() - self.cols else {
    raise InputWindow(
      start=input_start,
      width=self.cols,
      capacity=input.length(),
    )
  }
  {
    values: pack_groups(input[input_start:input_start + self.cols]),
    cols: self.cols,
  }
}

///|
/// Write W × packed into output using the SIMD kernel.
pub fn Q8Matrix::matvec_packed(
  self : Q8Matrix,
  packed : PackedInput,
  output : FixedArray[Float],
) -> Unit raise ShapeError {
  guard packed.cols == self.cols else {
    raise PackedWidth(expected=self.cols, actual=packed.cols)
  }
  guard output.length() == self.rows else {
    raise OutputLength(expected=self.rows, actual=output.length())
  }
  self.project_packed(packed, output, 0)
}

///|
/// Write W × packed into an output window using the SIMD kernel.
pub fn Q8Matrix::matvec_packed_at(
  self : Q8Matrix,
  packed : PackedInput,
  output : FixedArray[Float],
  output_start : Int32,
) -> Unit raise ShapeError {
  guard packed.cols == self.cols else {
    raise PackedWidth(expected=self.cols, actual=packed.cols)
  }
  guard output_start >= 0 && output_start <= output.length() - self.rows else {
    raise OutputWindow(
      start=output_start,
      width=self.rows,
      capacity=output.length(),
    )
  }
  self.project_packed(packed, output, output_start)
}

///|
/// Project between windows in scratch buffers. Disjoint windows may share storage.
pub fn Q8Matrix::matvec_at(
  self : Q8Matrix,
  input : FixedArray[Float],
  input_start : Int32,
  output : FixedArray[Float],
  output_start : Int32,
  kernel~ : Kernel = Simd,
) -> Unit raise ShapeError {
  guard input_start >= 0 && input_start <= input.length() - self.cols else {
    raise InputWindow(
      start=input_start,
      width=self.cols,
      capacity=input.length(),
    )
  }
  guard output_start >= 0 && output_start <= output.length() - self.rows else {
    raise OutputWindow(
      start=output_start,
      width=self.rows,
      capacity=output.length(),
    )
  }
  guard !(physical_equal(input, output) &&
    input_start < output_start + self.rows &&
    output_start < input_start + self.cols) else {
    raise AliasedBuffers
  }
  self.project(input, input_start, output, output_start, kernel)
}

///|
fn Q8Matrix::project(
  self : Q8Matrix,
  input : FixedArray[Float],
  input_start : Int32,
  output : FixedArray[Float],
  output_start : Int32,
  kernel : Kernel,
) -> Unit {
  match kernel {
    Simd => {
      let packed = {
        values: pack_groups(input[input_start:input_start + self.cols]),
        cols: self.cols,
      }
      self.project_packed(packed, output, output_start)
    }
    Scalar => self.project_scalar(input, input_start, output, output_start)
  }
}

///|
fn Q8Matrix::project_packed(
  self : Q8Matrix,
  packed : PackedInput,
  output : FixedArray[Float],
  output_start : Int32,
) -> Unit {
  let data = self.weights.data()
  let mut offset = self.weights.start_offset()
  for row in 0..<self.rows {
    let mut total = 0.0
    for col = 0; col < self.cols; col = col + 32 {
      let dot = simd_dot(data, offset + 2, packed.values, col / 4)
      total += block_scale(data, offset) * dot
      offset += 34
    }
    output[output_start + row] = Float::from_double(total)
  }
}

///|
fn Q8Matrix::project_scalar(
  self : Q8Matrix,
  input : FixedArray[Float],
  input_start : Int32,
  output : FixedArray[Float],
  output_start : Int32,
) -> Unit {
  let data = self.weights.data()
  // Convert the activation window once per call instead of once per weight.
  let x = FixedArray::makei(self.cols, i => input[input_start + i].to_double())
  let mut offset = self.weights.start_offset()
  for row in 0..<self.rows {
    let mut total = 0.0
    for col = 0; col < self.cols; col = col + 32 {
      let mut sum = 0.0
      for lane in 0..<32 {
        let byte = data[offset + 2 + lane].to_int()
        sum += signed_q8[byte] * x[col + lane]
      }
      total += block_scale(data, offset) * sum
      offset += 34
    }
    output[output_start + row] = Float::from_double(total)
  }
}

///|
let signed_q8 : FixedArray[Double] = FixedArray::makei(256, i => {
  if i < 128 {
    i.to_double()
  } else {
    (i - 256).to_double()
  }
})

///|
fn block_scale(data : Bytes, offset : Int32) -> Double {
  let bits = data.unsafe_read_uint16_le(offset).to_int()
  let exponent = (bits >> 10) & 31
  let fraction = bits & 1023
  let sign = (bits & 0x8000) << 16
  if exponent == 0 {
    let unit = if sign == 0 { 1.0 / 16777216.0 } else { -1.0 / 16777216.0 }
    return fraction.to_double() * unit
  }
  let biased = if exponent == 31 { 255 } else { exponent + 112 }
  Float::reinterpret_from_int(sign | (biased << 23) | (fraction << 13)).to_double()
}
