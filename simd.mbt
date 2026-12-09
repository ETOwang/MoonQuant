///|
#warnings("-alert_experimental")
fn Q8Matrix::simd(
  self : Q8Matrix,
  input : FixedArray[Float],
  output : FixedArray[Float],
) -> Unit {
  let activations = FixedArray::makei(self.cols / 4, group => {
    let start = group * 4
    @simd.f32x4_const(
      input[start],
      input[start + 1],
      input[start + 2],
      input[start + 3],
    )
  })
  let data = self.weights.data()
  let mut offset = self.weights.start_offset()
  for row in 0..<self.rows {
    let mut total = 0.0
    for block in 0..<(self.cols / BLOCK_VALUES) {
      let mut low_sum = @simd.f32x4_splat(0)
      let mut high_sum = @simd.f32x4_splat(0)
      for group in 0..<4 {
        let word = data.unsafe_read_uint64_le(offset + 2 + group * 8)
        let lanes = @simd.i16x8_extend_low_i8x16_s(@simd.i64x2_splat(word))
        let low = @simd.f32x4_convert_i32x4_s(
          @simd.i32x4_extend_low_i16x8_s(lanes),
        )
        let high = @simd.f32x4_convert_i32x4_s(
          @simd.i32x4_extend_high_i16x8_s(lanes),
        )
        let index = block * 8 + group * 2
        low_sum = @simd.f32x4_add(
          low_sum,
          @simd.f32x4_mul(low, activations[index]),
        )
        high_sum = @simd.f32x4_add(
          high_sum,
          @simd.f32x4_mul(high, activations[index + 1]),
        )
      }
      let sum = @simd.f32x4_add(low_sum, high_sum)
      let dot = @simd.f32x4_extract_lane(sum, 0).to_double() +
        @simd.f32x4_extract_lane(sum, 1).to_double() +
        @simd.f32x4_extract_lane(sum, 2).to_double() +
        @simd.f32x4_extract_lane(sum, 3).to_double()
      total += block_scale(data, offset) * dot
      offset += BLOCK_BYTES
    }
    output[row] = Float::from_double(total)
  }
}
