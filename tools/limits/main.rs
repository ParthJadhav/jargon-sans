use std::io::BufRead;
fn main(){ let p=std::env::args().nth(1).unwrap(); let font=harfrust::Font::new(std::fs::read(p).unwrap(),0).unwrap(); let sf=harfrust::ShaperFont::new(&font);
 for l in std::io::stdin().lock().lines(){ let l=l.unwrap(); let mut b=harfrust::Buffer::new(); b.push_str(&l); b.guess_segment_properties(); harfrust::shape(&sf,&mut b,harfrust::ShapeOptions::new()).unwrap();
  let w:i64=b.glyph_positions().iter().map(|g|g.x_advance as i64).sum(); println!("{}\t{}\t{}\t{}",b.allocation_successful(),b.len(),w,l); } }
