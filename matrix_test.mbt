///|
test "all signed lanes in two rows and two blocks per row" {
  let scales = [0x3800, 0xbc00, 0x4000, 0x0001]
  let backing = Bytes::makei(3 + 4 * 34 + 1, index => {
    if index < 3 || index == 139 {
      return 0xff
    }
    let block = (index - 3) / 34
    match (index - 3) % 34 {
      0 => scales[block].to_byte()
      1 => (scales[block] >> 8).to_byte()
      offset => ((offset - 2) * 7 + block * 37 + 127).to_byte()
    }
  })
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
  let weights = Bytes::makei(68, index => {
    match index {
      0 | 34 => 0
      1 => 0x38
      35 => 0xc0
      2 => 0x80
      36 => 0x7f
      _ => 1
    }
  })
  let matrix = @moonquant.Q8Matrix::new(weights[:], rows=1, cols=64)
  let input = FixedArray::makei(64, index => Float::from_int(index + 1))
  let output : FixedArray[Float] = [0]
  for kernel in [@moonquant.Scalar, @moonquant.Simd] {
    matrix.matvec(input, output, kernel~)
    assert_eq(output[0], 0.5 * (528 - 129) - 2 * (1552 + 126 * 33))
  }
}

///|
fn[T] expect_error(
  expected : @moonquant.ShapeError,
  run : () -> T raise @moonquant.ShapeError,
) -> Unit raise {
  try run() catch {
    actual => assert_true(actual == expected)
  } noraise {
    _ => fail("expected ShapeError")
  }
}

///|
test "shapes must be positive, block-aligned and fit the supplied range" {
  let data = Bytes::make(35, 0)
  for (rows, cols) in [(0, 32), (1, 0), (-1, 32), (1, 31)] {
    expect_error(InvalidShape(rows~, cols~), () => {
      @moonquant.Q8Matrix::new(data[:], rows~, cols~)
    })
  }
  for size in [33, 35] {
    expect_error(WeightLength(expected=34L, actual=size), () => {
      @moonquant.Q8Matrix::new(data[:size], rows=1, cols=32)
    })
  }
  expect_error(WeightLength(expected=2147483647L * 34L, actual=35), () => {
    @moonquant.Q8Matrix::new(data[:], rows=2147483647, cols=32)
  })
}

///|
test "wrong buffer lengths or aliasing leave the destination untouched" {
  let data = Bytes::make(32 * 34, 0)
  let matrix = @moonquant.Q8Matrix::new(data[:], rows=32, cols=32)
  let full : FixedArray[Float] = FixedArray::make(32, 7)
  let short : FixedArray[Float] = [9]
  expect_error(InputLength(expected=32, actual=1), () => {
    matrix.matvec(short, full)
  })
  expect_error(OutputLength(expected=32, actual=1), () => {
    matrix.matvec(full, short)
  })
  expect_error(AliasedBuffers, () => matrix.matvec(full, full))
  assert_eq(short[0], 9)
  for value in full {
    assert_eq(value, 7)
  }
}
