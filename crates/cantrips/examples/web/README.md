# Cantrips in a web page

A compressor and a limiter running in an AudioWorklet, with sliders and meters. There is no bundler and no JavaScript
package. From the repository's root:

```sh
rustup target add wasm32-unknown-unknown
cargo build --release -p cantrips --example web --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/examples/web.wasm crates/cantrips/examples/web/
python3 -m http.server 8080 --bind 127.0.0.1 --directory crates/cantrips/examples/web
```

Then open <http://127.0.0.1:8080/>. Any web server works. Browsers allow AudioWorklet only on `https` and on your own
computer.

| File | What it does |
|---|---|
| `web.rs` | The Rust side: a few exported functions around `Compressor` and `Limiter` |
| `worklet.js` | Calls them on the browser's audio thread |
| `index.html` | The page, its test sounds and its sliders |

Adding `?test` to the address renders 40 seconds of each sound without playing it, and prints the peaks and the time taken.
