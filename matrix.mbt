///|
const BLOCK_VALUES = 32

///|
const BLOCK_BYTES = 34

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
  guard rows > 0 && cols > 0 && cols % BLOCK_VALUES == 0 else {
    raise InvalidShape(rows~, cols~)
  }
  let needed = rows.to_int64() *
    (cols / BLOCK_VALUES).to_int64() *
    BLOCK_BYTES.to_int64()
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
  match kernel {
    Scalar => self.scalar(input, output)
    Simd => self.simd(input, output)
  }
}
