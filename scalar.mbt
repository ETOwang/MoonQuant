///|
fn block_scale(data : Bytes, offset : Int32) -> Double {
  let bits = data.unsafe_read_uint16_le(offset).to_int()
  let exponent = (bits >> 10) & 31
  let fraction = bits & 1023
  let sign = (bits & 0x8000) << 16
  if exponent == 0 {
    let value = fraction.to_double() / 16777216.0
    if sign == 0 {
      value
    } else {
      -value
    }
  } else {
    let biased = if exponent == 31 { 255 } else { exponent + 112 }
    Float::reinterpret_from_int(sign | (biased << 23) | (fraction << 13)).to_double()
  }
}

///|
fn Q8Matrix::scalar(
  self : Q8Matrix,
  input : FixedArray[Float],
  output : FixedArray[Float],
) -> Unit {
  let data = self.weights.data()
  let mut offset = self.weights.start_offset()
  for row in 0..<self.rows {
    let mut total = 0.0
    for block in 0..<(self.cols / BLOCK_VALUES) {
      let mut dot = 0.0
      for lane in 0..<BLOCK_VALUES {
        let byte = data[offset + 2 + lane].to_int()
        let quant = if byte < 128 { byte } else { byte - 256 }
        dot += quant.to_double() *
          input[block * BLOCK_VALUES + lane].to_double()
      }
      total += block_scale(data, offset) * dot
      offset += BLOCK_BYTES
    }
    output[row] = Float::from_double(total)
  }
}
