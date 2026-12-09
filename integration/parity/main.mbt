///|
async fn main {
  guard @env.args() is [_, path] else { fail("usage: parity MODEL.gguf") }
  let file = match @gguf.parse(@fs.read_binary(path[:])) {
    Ok(f) => f
    Err(e) => fail(e.message())
  }
  let reference = @model.Model::load(file).unwrap()
  let candidate = @model.Model::load(file).unwrap()
  let projections = @integration.ProjectionSet::bind(candidate)
  guard projections.count() > 0 else { fail("no Q8_0 projections to compare") }
  println("Q8_0 projections: \{projections.count()}")
  for
    (label, kernel) in [
      ("scalar", @moonquant.Scalar),
      ("simd", @moonquant.Simd),
    ] {
    reference.cache.reset()
    candidate.cache.reset()
    let project = projections.with_kernel(kernel)
    compare(reference, candidate, project, label)
  }
}

///|
fn compare(
  reference : @model.Model,
  candidate : @model.Model,
  project : (@model.Matrix, FixedArray[Float], FixedArray[Float]) -> Result[
    Unit,
    @model.ModelError,
  ],
  label : String,
) -> Unit raise {
  for pos, token in [1, 150, 42, 17] {
    reference.forward(token, pos).unwrap()
    candidate.forward(token, pos, matrix_projection=project).unwrap()
    reference.cache.len = pos + 1
    candidate.cache.len = pos + 1
    let a = reference.logits()
    let b = candidate.logits()
    let mut best = 0
    let mut got = 0
    let mut second = -1.0 / 0.0
    let mut maximum = 0.0
    let mut squares = 0.0
    for i in 0..<a.length() {
      if a[i] > a[best] {
        second = a[best].to_double()
        best = i
      } else if i != best {
        second = second.max(a[i].to_double())
      }
      if b[i] > b[got] {
        got = i
      }
      let delta = (a[i].to_double() - b[i].to_double()).abs()
      guard delta <= 1.0e-4 * (1.0 + a[i].to_double().abs()) else {
        fail("logit mismatch at position \{pos}, id \{i}: \{delta}")
      }
      maximum = maximum.max(delta)
      squares += delta * delta
    }
    let gap = a[best].to_double() - second
    println(
      "\{label} pos=\{pos} max_abs=\{maximum} rms=\{(squares / a.length().to_double()).sqrt()} reference_top=\{best} candidate_top=\{got} margin=\{gap}",
    )
    guard best == got else { fail("greedy token mismatch at position \{pos}") }
  }
}
