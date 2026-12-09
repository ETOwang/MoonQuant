///|
/// Ordinary Wasm: a Bytes reference points to its payload. The host may write
/// only the freshly staged buffer, before load/generate consumes it.
#borrow(bytes)
extern "wasm" fn address(bytes : Bytes) -> Int32 =
  #|(func (param i32) (result i32) local.get 0)

///|
fn emit(id : Int32, pointer : Int32, length : Int32) -> Unit = "host" "emit"

///|
let staged : Ref[Bytes] = Ref(b"")

// Keep the current chunk alive across the synchronous host callback; a raw
// Wasm address is not a MoonBit ownership reference.

///|
let outgoing : Ref[Bytes] = Ref(b"")

///|
fn send(id : Int32, text : String) -> Unit {
  outgoing.val = @utf8.encode(text[:])
  emit(id, address(outgoing.val), outgoing.val.length())
}

///|
let current : Ref[@integration.Decoder?] = Ref(None)

///|
#export_name("reserve")
pub fn reserve(length : Int32) -> Int32 {
  staged.val = Bytes::make(length, 0)
  address(staged.val)
}

///|
fn report(error : Error) -> Int32 {
  send(-1, error.to_string())
  -1
}

///|
#export_name("load_model")
pub fn load_model() -> Int32 {
  let bytes = staged.val
  staged.val = b""
  try @integration.Decoder::load(bytes) catch {
    e => report(e)
  } noraise {
    decoder => {
      current.val = Some(decoder)
      0
    }
  }
}

///|
#export_name("generate")
pub fn generate(limit : Int32, simd : Bool) -> Int32 {
  let prompt = staged.val
  staged.val = b""
  guard current.val is Some(decoder) else { return -1 }
  try {
    let text = @utf8.decode(prompt[:])
    decoder.generate(text, limit, if simd { Simd } else { Scalar }, (id, piece) => {
      send(id, piece)
    })
    0
  } catch {
    e => report(e)
  }
}
