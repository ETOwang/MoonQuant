///|
/// Bind the head selected by MoonLM, including tied embeddings. The closure
/// holds a validated weight view and writes directly into MoonLM's logit buffer.
pub fn output_projection(
  model : @model.Model,
  kernel : @moonquant.Kernel,
) -> ((FixedArray[Float], FixedArray[Float]) -> Result[Unit, @model.ModelError]) raise {
  let head = model.output
  guard head.ty.id == 8 else {
    fail("\{head.name}: expected Q8_0, got \{head.ty.name}")
  }
  let weights = head.data[head.base:head.base + head.payload_len()]
  let matrix = @moonquant.Q8Matrix::new(weights, rows=head.rows, cols=head.cols)
  (x, y) => {
    try matrix.matvec(x, y, kernel~) catch {
      error =>
        Err(@model.TensorRead(name=head.name, reason=@debug.to_string(error)))
    } noraise {
      _ => Ok(())
    }
  }
}
