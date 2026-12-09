///|
test "bind a named tensor from a GGUF v3 directory" {
  let rows : Bytes = b"\x01\x00\x00\x00\x00\x00\x00\x00"
  let cols : Bytes = b"\x20\x00\x00\x00\x00\x00\x00\x00"
  let header = b"GGUF\x03\x00\x00\x00" + rows + Bytes::make(8, 0)
  let entry = rows + b"w\x02\x00\x00\x00" + cols + rows
  let layout = Bytes::make(8 + 31, 0) // offset and padding to byte 96
  let payload = b"\x00\x38" + Bytes::make(32, 1)
  let file = @gguf.parse(
    header + entry + b"\x08\x00\x00\x00" + layout + payload,
  ).unwrap()
  let w = @tensor.bind(file, "w")
  let y : FixedArray[Float] = [0]
  w.matvec(FixedArray::make(32, 1), y)
  assert_eq(y[0], 16)
  @test.assert_raise(() => @tensor.bind(file, "unlisted"))
  let f32 = @gguf.parse(
    header + entry + Bytes::make(4, 0) + layout + Bytes::make(128, 0),
  ).unwrap()
  @test.assert_raise(() => @tensor.bind(f32, "w"))
}
