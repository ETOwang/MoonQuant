///|
fn main {
  let weights = Bytes::makei(34, index => {
    match index {
      0 => 0
      1 => 0x38
      2 => 4
      3 => 0xfe
      _ => 0
    }
  })
  let matrix = @moonquant.Q8Matrix::new(weights[:], rows=1, cols=32)
  let input : FixedArray[Float] = FixedArray::make(32, 0)
  input[0] = 3
  input[1] = 1
  let output : FixedArray[Float] = [0]
  matrix.matvec(input, output)
  println(output[0])
}
