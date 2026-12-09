///|
/// A loaded model and tokenizer reused across independent greedy generations.
struct Decoder {
  model : @model.Model
  tokenizer : @tokenizer.Tokenizer
  projections : ProjectionSet
}

///|
pub fn Decoder::load(bytes : Bytes) -> Decoder raise {
  let file = match @gguf.parse_materializing_metadata(bytes) {
    Ok(f) => f
    Err(e) => fail(e.message())
  }
  let tokenizer = match @tokenizer.load(file) {
    Ok(t) => t
    Err(e) => fail(e.message())
  }
  let model = match @model.Model::load(file) {
    Ok(m) => m
    Err(e) => fail(e.message())
  }
  guard tokenizer.vocab_size() <= model.config.vocab_size else {
    fail("tokenizer exceeds embedding vocabulary")
  }
  let projections = ProjectionSet::bind(model)
  guard projections.count() > 0 else {
    fail("the model has no Q8_0 projections")
  }
  { model, tokenizer, projections, }
}

///|
/// Start a fresh prompt. Emit each generated token and its completed UTF-8 text.
pub fn Decoder::generate(
  self : Decoder,
  prompt : String,
  limit : Int32,
  kernel : @moonquant.Kernel,
  emit : (Int32, String) -> Unit,
) -> Unit raise {
  let tokens = self.tokenizer.encode(prompt)
  let n = tokens.length()
  guard n > 0 && n <= self.model.config.context_length else {
    fail("prompt length outside model context: \{n}")
  }
  guard limit > 0 else { fail("token limit must be positive") }
  self.model.cache.reset()
  let project = self.projections.with_kernel(kernel)
  let stream = self.tokenizer.stream_decoder()
  let rng = @sampler.Rng::new(42UL)
  let mut token = tokens[0]
  for pos in 0..<self.model.config.context_length {
    match self.model.forward(token, pos, matrix_projection=project) {
      Err(e) => fail(e.message())
      Ok(_) => ()
    }
    self.model.cache.len = pos + 1
    if pos + 1 < n {
      token = tokens[pos + 1]
      continue
    }
    token = match @sampler.sample(self.model.logits(), Greedy, rng) {
      Ok(id) => id
      Err(e) => fail(e.message())
    }
    if self.tokenizer.is_eos(token) {
      match stream.finish() {
        Err(e) => fail(e.message())
        Ok(_) => return
      }
    }
    match stream.push(token) {
      Ok(text) => emit(token, text)
      Err(e) => fail(e.message())
    }
    if pos - n + 2 == limit {
      break
    }
  }
}
