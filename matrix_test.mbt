///|
test "all signed lanes in two rows and two blocks per row" {
  let scales = [0x3800, 0xbc00, 0x4000, 0x0001]
  let weights = Bytes::makei(4 * 34, index => {
    let block = index / 34
    match index % 34 {
      0 => scales[block].to_byte()
      1 => (scales[block] >> 8).to_byte()
      offset => ((offset - 2) * 7 + block * 37 + 127).to_byte()
    }
  })
  let backing = b"pad" + weights + b"!"
  let matrix = @moonquant.Q8Matrix::new(backing[3:139], rows=2, cols=64)
  let factors = [0.5, -1.0, 2.0, 1.0 / 16777216.0]
  let input : FixedArray[Float] = FixedArray::make(64, 0)
  let output : FixedArray[Float] = [9, 9]
  for col in 0..<64 {
    input[col] = 1
    for kernel in [@moonquant.Scalar, @moonquant.Simd] {
      matrix.matvec(input, output, kernel~)
      for row in 0..<2 {
        let block = row * 2 + col / 32
        let quant = (col % 32 * 7 + block * 37 + 127 + 128) % 256 - 128
        assert_eq(output[row].to_double(), factors[block] * quant.to_double())
      }
    }
    input[col] = 0
  }
}

///|
test "dense signed dot sums both blocks with independent scales" {
  let ones = Bytes::make(31, 1)
  let weights = b"\x00\x38\x80" + ones + b"\x00\xc0\x7f" + ones
  let matrix = @moonquant.Q8Matrix::new(weights[:], rows=1, cols=64)
  let input = FixedArray::makei(64, index => Float::from_int(index + 1))
  let output : FixedArray[Float] = [0]
  for kernel in [@moonquant.Scalar, @moonquant.Simd] {
    matrix.matvec(input, output, kernel~)
    assert_eq(output[0], 0.5 * (528 - 129) - 2 * (1552 + 126 * 33))
  }
}

///|
test "shapes must be positive, block-aligned and fit the supplied range" {
  let data = Bytes::make(35, 0)
  for (rows, cols) in [(0, 32), (1, 0), (-1, 32), (1, 31)] {
    let err = @test.expect_error(() => {
      @moonquant.Q8Matrix::new(data[:], rows~, cols~)
    })
    assert_eq(err, InvalidShape(rows~, cols~))
  }
  for (size, rows) in [(33, 1), (35, 1), (35, 2147483647)] {
    let err = @test.expect_error(() => {
      @moonquant.Q8Matrix::new(data[:size], rows~, cols=32)
    })
    assert_eq(err, WeightLength(expected=rows.to_int64() * 34L, actual=size))
  }
}

///|
test "wrong buffer lengths or aliasing leave the destination untouched" {
  let data = Bytes::make(32 * 34, 0)
  let matrix = @moonquant.Q8Matrix::new(data[:], rows=32, cols=32)
  let full : FixedArray[Float] = FixedArray::make(32, 7)
  let short : FixedArray[Float] = [9]
  assert_eq(
    @test.expect_error(() => matrix.matvec(short, full)),
    InputLength(expected=32, actual=1),
  )
  assert_eq(
    @test.expect_error(() => matrix.matvec(full, short)),
    OutputLength(expected=32, actual=1),
  )
  assert_eq(@test.expect_error(() => matrix.matvec(full, full)), AliasedBuffers)
  assert_eq(short[0], 9)
  for value in full {
    assert_eq(value, 7)
  }
}

///|
test "project disjoint windows in one scratch buffer without modifying neighbours" {
  let matrix = @moonquant.Q8Matrix::new(
    (b"\x00\x3c" + Bytes::make(32, 1))[:],
    rows=1,
    cols=32,
  )
  for kernel in [@moonquant.Scalar, @moonquant.Simd] {
    let scratch : FixedArray[Float] = FixedArray::make(36, 2)
    matrix.matvec_at(scratch, 1, scratch, 33, kernel~)
    assert_eq(scratch[33], 64)
    assert_eq(scratch[34], 2)
    assert_eq(
      @test.expect_error(() => matrix.matvec_at(scratch, 1, scratch, 32)),
      AliasedBuffers,
    )
    assert_eq(
      @test.expect_error(() => matrix.matvec_at(scratch, 2147483647, scratch, 0)),
      InputWindow(start=2147483647, width=32, capacity=36),
    )
    assert_eq(
      @test.expect_error(() => matrix.matvec_at(scratch, 0, scratch, -1)),
      OutputWindow(start=-1, width=1, capacity=36),
    )
    assert_eq(scratch[32], 2)
  }
}
