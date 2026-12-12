//! Reads one message per line on stdin and prints the Ghost frame size in bits for it:
//! 8 * (FRAME_OVERHEAD 50 + phasm_core::compressed_payload_size(text)), exactly what the
//! release encoder embeds as m (frames up to 65535 payload bytes; longer ones add 4 bytes).
use std::io::{self, BufRead, Write};

fn main() {
    let stdin = io::stdin();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let p = phasm_core::compressed_payload_size(&line, &[]);
        let overhead = if p > u16::MAX as usize { 54 } else { 50 };
        writeln!(out, "{}", 8 * (overhead + p)).unwrap();
        out.flush().unwrap();
    }
}
