//! For each JPEG path on argv: write <out_dir>/<stem>.raw = the luma plane as the D13
//! "rclamp" arm prices it (pixels_aan::aan_idct_block per block, then clamped to [0, 255]),
//! u8, row-major, blocks_wide*8 x blocks_tall*8. Used to compare with libjpeg's islow IDCT.
use phasm_core::codec::jpeg::{pixels_aan::aan_idct_block, JpegImage};
use std::io::Write;

fn main() {
    let mut args = std::env::args().skip(1);
    let out_dir = args.next().expect("out dir");
    for path in args {
        let img = JpegImage::from_bytes(&std::fs::read(&path).unwrap()).unwrap();
        let grid = img.dct_grid(0);
        let qid = img.frame_info().components[0].quant_table_id as usize;
        let qt = img.quant_table(qid).unwrap().values;
        let (bw, bh) = (grid.blocks_wide(), grid.blocks_tall());
        let mut pix = vec![0u8; bw * 8 * bh * 8];
        for br in 0..bh {
            for bc in 0..bw {
                let q: [i16; 64] = grid.block(br, bc).try_into().unwrap();
                let p = aan_idct_block(&q, &qt);
                for i in 0..8 {
                    for j in 0..8 {
                        pix[(br * 8 + i) * bw * 8 + bc * 8 + j] = p[i * 8 + j].clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        let stem = std::path::Path::new(&path).file_stem().unwrap().to_string_lossy().to_string();
        let mut f = std::fs::File::create(format!("{out_dir}/{stem}.raw")).unwrap();
        f.write_all(&pix).unwrap();
        println!("{stem} {} {}", bw * 8, bh * 8);
    }
}
