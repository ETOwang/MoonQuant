///|
/// Bind a named tensor from an already parsed GGUF. GGUF dimensions are [cols, rows].
pub fn bind(file : @gguf.GgufFile, name : String) -> @moonquant.Q8Matrix raise {
  guard file.index_of_tensor(name) is Some(index) else {
    fail("missing tensor: \{name}")
  }
  let tensor = file.tensors[index]
  guard tensor.type_id == 8U else {
    fail("\{name}: expected Q8_0, got type \{tensor.type_id}")
  }
  guard tensor.dims is [cols, rows] &&
    rows <= 2147483647UL &&
    cols <= 2147483647UL else {
    fail("\{name}: expected a two-dimensional matrix with Int32 dimensions")
  }
  let span_result = file.tensor_span(index)
  match span_result {
    Err(error) => fail(error.message())
    Ok(span) =>
      @moonquant.Q8Matrix::new(
        file.buffer()[span.start:span.start + span.byte_len],
        rows=rows.to_int(),
        cols=cols.to_int(),
      )
  }
}
