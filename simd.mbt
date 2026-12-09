///|
#warnings("-alert_experimental")
fn pack_input(input : FixedArray[Float]) -> FixedArray[V128] {
  FixedArray::makei(input.length() / 4, group => {
    let col = group * 4
    @simd.f32x4_const(
      input[col],
      input[col + 1],
      input[col + 2],
      input[col + 3],
    )
  })
}

///|
#warnings("-alert_experimental")
fn simd_dot(
  data : Bytes,
  start : Int32,
  packed : FixedArray[V128],
  first : Int32,
) -> Double {
  let mut low = @simd.f32x4_splat(0)
  let mut high = @simd.f32x4_splat(0)
  for group in 0..<4 {
    let word = data.unsafe_read_uint64_le(start + group * 8)
    let lanes = @simd.i16x8_extend_low_i8x16_s(@simd.i64x2_splat(word))
    let index = first + group * 2
    low = add_product(low, @simd.i32x4_extend_low_i16x8_s(lanes), packed[index])
    high = add_product(
      high,
      @simd.i32x4_extend_high_i16x8_s(lanes),
      packed[index + 1],
    )
  }
  let sum = @simd.f32x4_add(low, high)
  @simd.f32x4_extract_lane(sum, 0).to_double() +
  @simd.f32x4_extract_lane(sum, 1).to_double() +
  @simd.f32x4_extract_lane(sum, 2).to_double() +
  @simd.f32x4_extract_lane(sum, 3).to_double()
}

///|
#warnings("-alert_experimental")
fn add_product(sum : V128, ints : V128, input : V128) -> V128 {
  let weights = @simd.f32x4_convert_i32x4_s(ints)
  @simd.f32x4_add(sum, @simd.f32x4_mul(weights, input))
}
