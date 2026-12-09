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
  let vectors = match kernel {
    Scalar => None
    Simd => Some(pack_input(input[input_start:input_start + self.cols]))
  }
  let data = self.weights.data()
  let mut offset = self.weights.start_offset()
  for row in 0..<self.rows {
    let mut total = 0.0
    for col = 0; col < self.cols; col = col + 32 {
      let dot = match vectors {
        Some(packed) => simd_dot(data, offset + 2, packed, col / 4)
        None => {
          let mut sum = 0.0
          for lane in 0..<32 {
            let byte = data[offset + 2 + lane].to_int()
            let quant = if byte < 128 { byte } else { byte - 256 }
            sum += quant.to_double() *
              input[input_start + col + lane].to_double()
          }
          sum
        }
      }
      total += block_scale(data, offset) * dot
      offset += 34
    }
    output[output_start + row] = Float::from_double(total)
  }
}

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
