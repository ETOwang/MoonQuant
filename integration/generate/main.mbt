///|
async fn main {
  guard @env.args() is [_, path, prompt, count] else {
    fail("usage: generate MODEL.gguf PROMPT TOKEN_LIMIT")
  }
  let limit = @string.parse_int(count[:])
  let decoder = @integration.Decoder::load(@fs.read_binary(path[:]))
  let text = StringBuilder::new()
  decoder.generate(prompt, limit, Simd, (id, piece) => {
    println("token=\{id}")
    text.write_string(piece)
  })
  println(text.to_string())
}
