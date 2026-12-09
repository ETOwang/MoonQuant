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
  let matrix = bind_matrix(head)
  (x, y) => project(matrix, head.name, x, y, kernel)
}

///|
/// Bind every Q8_0 projection once. MoonLM keeps non-Q8_0 matrices on its own kernels.
struct ProjectionSet {
  matrices : Map[String, @moonquant.Q8Matrix]
}

///|
pub fn ProjectionSet::bind(
  model : @model.Model,
) -> ProjectionSet raise @moonquant.ShapeError {
  let matrices : Map[String, @moonquant.Q8Matrix] = Map([])
  fn bind(weight : @model.Matrix) -> Unit raise @moonquant.ShapeError {
    if weight.ty.id == 8 {
      matrices[weight.name] = bind_matrix(weight)
    }
  }
  bind(model.output)
  for layer in model.layers {
    bind(layer.wq)
    bind(layer.wk)
    bind(layer.wv)
    bind(layer.wo)
    bind(layer.w_gate)
    bind(layer.w_up)
    bind(layer.w_down)
  }
  { matrices, }
}

///|
pub fn ProjectionSet::count(self : ProjectionSet) -> Int32 {
  self.matrices.length()
}

///|
pub fn ProjectionSet::with_kernel(
  self : ProjectionSet,
  kernel : @moonquant.Kernel,
) -> (@model.Matrix, FixedArray[Float], FixedArray[Float]) -> Result[
  Unit,
  @model.ModelError,
] {
  (weight, x, y) => {
    match self.matrices.get(weight.name) {
      Some(matrix) => project(matrix, weight.name, x, y, kernel)
      None => Err(@model.MissingTensor(name=weight.name))
    }
  }
}

///|
fn bind_matrix(
  weight : @model.Matrix,
) -> @moonquant.Q8Matrix raise @moonquant.ShapeError {
  let bytes = weight.data[weight.base:weight.base + weight.payload_len()]
  @moonquant.Q8Matrix::new(bytes, rows=weight.rows, cols=weight.cols)
}

///|
fn project(
  matrix : @moonquant.Q8Matrix,
  name : String,
  x : FixedArray[Float],
  y : FixedArray[Float],
  kernel : @moonquant.Kernel,
) -> Result[Unit, @model.ModelError] {
  try matrix.matvec(x, y, kernel~) catch {
    error => Err(@model.TensorRead(name~, reason=@debug.to_string(error)))
  } noraise {
    _ => Ok(())
  }
}
