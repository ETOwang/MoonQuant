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

///|
fn sample_q8(rows~ : Int32, cols~ : Int32, seed~ : Int32) -> Bytes {
  let blocks = rows * (cols / 32)
  Bytes::makei(blocks * 34, index => {
    let block = index / 34
    match index % 34 {
      0 => 0x00 // scale 0x3800 = 0.5
      1 => 0x38
      offset => ((block * 29 + offset * 13 + seed) % 256).to_byte()
    }
  })
}

///|
test "shape accessors expose validated dimensions" {
  let data = sample_q8(rows=2, cols=64, seed=1)
  let matrix = @moonquant.Q8Matrix::new(data[:], rows=2, cols=64)
  assert_eq(matrix.rows(), 2)
  assert_eq(matrix.cols(), 64)
}

///|
test "fp16 block scales cover zero, subnormal, signed and extreme values" {
  let scales : Array[Int32] = [
    0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x7bff, 0xfbff,
  ]
  let factors : Array[Double] = [
    0.0,
    0.0,
    1.0 / 16777216.0,
    1023.0 / 16777216.0,
    1.0 / 16384.0,
    1.0,
    -1.0,
    65504.0,
    -65504.0,
  ]
  let weights = Bytes::makei(scales.length() * 34, index => {
    let row = index / 34
    match index % 34 {
      0 => scales[row].to_byte()
      1 => (scales[row] >> 8).to_byte()
      _ => 1
    }
  })
  let matrix = @moonquant.Q8Matrix::new(
    weights[:],
    rows=scales.length(),
    cols=32,
  )
  let input : FixedArray[Float] = FixedArray::make(32, 1.0)
  let output : FixedArray[Float] = FixedArray::make(scales.length(), 0.0)
  for kernel in [@moonquant.Scalar, @moonquant.Simd] {
    matrix.matvec(input, output, kernel~)
    for row in 0..<scales.length() {
      let expected = Float::from_double(32.0 * factors[row]).to_double()
      assert_eq(output[row].to_double(), expected)
    }
  }
}

///|
test "non-finite fp16 block scales propagate through both kernels" {
  let scales : Array[Int32] = [0x7c00, 0xfc00, 0x7e00]
  let weights = Bytes::makei(scales.length() * 34, index => {
    let row = index / 34
    match index % 34 {
      0 => scales[row].to_byte()
      1 => (scales[row] >> 8).to_byte()
      _ => 1
    }
  })
  let matrix = @moonquant.Q8Matrix::new(
    weights[:],
    rows=scales.length(),
    cols=32,
  )
  let input : FixedArray[Float] = FixedArray::make(32, 1.0)
  let output : FixedArray[Float] = FixedArray::make(scales.length(), 0.0)
  for kernel in [@moonquant.Scalar, @moonquant.Simd] {
    matrix.matvec(input, output, kernel~)
    assert_true(output[0].to_double() > 1.0e300)
    assert_true(output[1].to_double() < -1.0e300)
    let nan = output[2].to_double()
    assert_true(nan != nan)
  }
}

///|
test "scalar and SIMD match a direct dequantized dot product" {
  let shapes = [(1, 32), (2, 64), (3, 96), (2, 128)]
  let scale_bits : Array[Int32] = [
    0x3800, 0xbc00, 0x3c00, 0x3400, 0x4000, 0xb400,
  ]
  let scale_values : Array[Double] = [0.5, -1.0, 1.0, 0.25, 2.0, -0.25]
  for (rows, cols) in shapes {
    let blocks_per_row = cols / 32
    let total_blocks = rows * blocks_per_row
    let weights = Bytes::makei(total_blocks * 34, index => {
      let block = index / 34
      let scale = scale_bits[block % scale_bits.length()]
      match index % 34 {
        0 => scale.to_byte()
        1 => (scale >> 8).to_byte()
        offset => ((block * 41 + offset * 19 + 5) % 256).to_byte()
      }
    })
    let backing = b"prefix!" + weights + b"tail"
    let matrix = @moonquant.Q8Matrix::new(
      backing[7:7 + weights.length()],
      rows~,
      cols~,
    )
    let input = FixedArray::makei(cols, i => {
      Float::from_double(((i * 11 + 3) % 17 - 8).to_double() / 8.0)
    })
    let reference : FixedArray[Float] = FixedArray::make(rows, 0.0)
    for row in 0..<rows {
      let mut total = 0.0
      for block in 0..<blocks_per_row {
        let index = row * blocks_per_row + block
        let scale = scale_values[index % scale_values.length()]
        let base = index * 34 + 2
        for lane in 0..<32 {
          let byte = weights[base + lane].to_int()
          let quant = if byte < 128 { byte } else { byte - 256 }
          total += quant.to_double() *
            scale *
            input[block * 32 + lane].to_double()
        }
      }
      reference[row] = Float::from_double(total)
    }
    let output : FixedArray[Float] = FixedArray::make(rows, 0.0)
    for kernel in [@moonquant.Scalar, @moonquant.Simd] {
      matrix.matvec(input, output, kernel~)
      for row in 0..<rows {
        let expected = reference[row].to_double()
        let actual = output[row].to_double()
        assert_true(
          (actual - expected).abs() <= 1.0e-4 * (1.0 + expected.abs()),
        )
      }
    }
  }
}

///|
test "packed input is reusable across matrices and copies input values" {
  let a_data = sample_q8(rows=2, cols=64, seed=3)
  let b_data = sample_q8(rows=1, cols=64, seed=50)
  let a = @moonquant.Q8Matrix::new(a_data[:], rows=2, cols=64)
  let b = @moonquant.Q8Matrix::new(b_data[:], rows=1, cols=64)
  let input = FixedArray::makei(64, i => {
    Float::from_double(((i * 7 + 1) % 13 - 6).to_double() / 4.0)
  })
  let expected_a : FixedArray[Float] = FixedArray::make(2, 0.0)
  let expected_b : FixedArray[Float] = FixedArray::make(1, 0.0)
  a.matvec(input, expected_a)
  b.matvec(input, expected_b)
  let packed = a.pack_input(input)
  assert_eq(packed.cols(), 64)
  // Packing copies its input, so later edits to the source cannot affect it.
  for i in 0..<64 {
    input[i] = 1000.0
  }
  let actual_a : FixedArray[Float] = FixedArray::make(2, 0.0)
  let actual_b : FixedArray[Float] = FixedArray::make(1, 0.0)
  a.matvec_packed(packed, actual_a)
  b.matvec_packed(packed, actual_b)
  for row in 0..<2 {
    assert_eq(actual_a[row], expected_a[row])
  }
  assert_eq(actual_b[0], expected_b[0])
  let short : FixedArray[Float] = FixedArray::make(1, 0.0)
  assert_eq(
    @test.expect_error(() => a.matvec_packed(packed, short)),
    OutputLength(expected=2, actual=1),
  )
  let narrow_data = sample_q8(rows=1, cols=32, seed=9)
  let narrow = @moonquant.Q8Matrix::new(narrow_data[:], rows=1, cols=32)
  assert_eq(
    @test.expect_error(() => narrow.matvec_packed(packed, short)),
    PackedWidth(expected=32, actual=64),
  )
  assert_eq(
    @test.expect_error(() => a.pack_input(FixedArray::make(32, 0.0))),
    InputLength(expected=64, actual=32),
  )
}

///|
test "packed input windows ignore surrounding scratch values" {
  let data = sample_q8(rows=2, cols=64, seed=11)
  let matrix = @moonquant.Q8Matrix::new(data[:], rows=2, cols=64)
  let scratch : FixedArray[Float] = FixedArray::make(100, 7.0)
  for i in 0..<64 {
    scratch[10 + i] = Float::from_double(
      ((i * 5 + 2) % 9 - 4).to_double() / 4.0,
    )
  }
  let input = FixedArray::makei(64, i => scratch[10 + i])
  let expected : FixedArray[Float] = FixedArray::make(2, 0.0)
  matrix.matvec(input, expected)
  let packed = matrix.pack_input_at(scratch, 10)
  for i in 10..<100 {
    scratch[i] = -99.0
  }
  matrix.matvec_packed_at(packed, scratch, 74)
  for row in 0..<2 {
    assert_eq(scratch[74 + row], expected[row])
  }
  assert_eq(scratch[9], 7.0)
  assert_eq(scratch[73], -99.0)
  assert_eq(scratch[76], -99.0)
  assert_eq(
    @test.expect_error(() => matrix.pack_input_at(scratch, 37)),
    InputWindow(start=37, width=64, capacity=100),
  )
  assert_eq(
    @test.expect_error(() => matrix.matvec_packed_at(packed, scratch, 99)),
    OutputWindow(start=99, width=2, capacity=100),
  )
  assert_eq(
    @test.expect_error(() => matrix.matvec_packed_at(packed, scratch, -1)),
    OutputWindow(start=-1, width=2, capacity=100),
  )
}

///|
test "window helpers reject out-of-range starts and accept exact boundaries" {
  let matrix = @moonquant.Q8Matrix::new(
    (b"\x00\x38" + Bytes::make(32, 1))[:],
    rows=1,
    cols=32,
  )
  let input : FixedArray[Float] = FixedArray::make(32, 1.0)
  let output : FixedArray[Float] = [0]
  matrix.matvec_at(input, 0, output, 0)
  assert_eq(output[0], 16)
  assert_eq(
    @test.expect_error(() => matrix.matvec_at(input, -1, output, 0)),
    InputWindow(start=-1, width=32, capacity=32),
  )
  assert_eq(
    @test.expect_error(() => matrix.matvec_at(input, 1, output, 0)),
    InputWindow(start=1, width=32, capacity=32),
  )
  assert_eq(
    @test.expect_error(() => matrix.matvec_at(input, 0, output, -1)),
    OutputWindow(start=-1, width=1, capacity=1),
  )
  assert_eq(
    @test.expect_error(() => matrix.matvec_at(input, 0, output, 1)),
    OutputWindow(start=1, width=1, capacity=1),
  )
  let packed = matrix.pack_input_at(input, 0)
  let actual : FixedArray[Float] = [0]
  matrix.matvec_packed_at(packed, actual, 0)
  assert_eq(actual[0], 16)
  assert_eq(
    @test.expect_error(() => matrix.pack_input_at(input, -1)),
    InputWindow(start=-1, width=32, capacity=32),
  )
  assert_eq(
    @test.expect_error(() => matrix.pack_input_at(input, 1)),
    InputWindow(start=1, width=32, capacity=32),
  )
}

///|
test "scalar lookup handles every signed int8 value" {
  let weights = Bytes::makei(8 * 34, index => {
    match index % 34 {
      0 => 0x00
      1 => 0x3c // 1.0
      offset => ((index / 34 * 32 + offset - 2) % 256).to_byte()
    }
  })
  let matrix = @moonquant.Q8Matrix::new(weights[:], rows=8, cols=32)
  let input : FixedArray[Float] = FixedArray::make(32, 1.0)
  let output : FixedArray[Float] = FixedArray::make(8, 0.0)
  for kernel in [@moonquant.Scalar, @moonquant.Simd] {
    matrix.matvec(input, output, kernel~)
    for row in 0..<8 {
      let mut expected = 0.0
      for lane in 0..<32 {
        let byte = row * 32 + lane
        let quant = if byte < 128 { byte } else { byte - 256 }
        expected += quant.to_double()
      }
      assert_eq(output[row].to_double(), expected)
    }
  }
}
