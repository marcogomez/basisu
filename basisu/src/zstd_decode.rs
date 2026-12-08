//! Bounded Zstandard decoding shared by the KTX2 level and XUASTC side-channel
//! paths.
//!
//! Both formats record how many bytes a zstd frame should inflate to, and that
//! number comes straight from the (untrusted) file. Allocating it up front
//! would let a few bytes of header ask for gigabytes and, because a failed
//! `Vec` allocation aborts, take the whole process down. Instead the output
//! grows only as the decoder actually produces bytes, and an allocation
//! failure is reported as a decode failure.

use alloc::vec::Vec;
use ruzstd::io::Read;

/// The first output buffer size; it then doubles, up to the caller's cap.
const INITIAL_LEN: usize = 64 * 1024;

/// Decode the zstd frame in `comp`, producing at most `cap` bytes.
///
/// Returns the decoded bytes (possibly fewer than `cap`), or `None` if the
/// stream is malformed, would produce more than `cap` bytes, or memory runs
/// out. Peak memory is at most about twice the bytes actually decoded, never
/// the size a header claims.
pub(crate) fn decode_capped(comp: &[u8], cap: usize) -> Option<Vec<u8>> {
    let mut dec = ruzstd::decoding::StreamingDecoder::new(comp).ok()?;
    let mut out: Vec<u8> = Vec::new();
    let mut total = 0usize;
    loop {
        if total == out.len() {
            if total == cap {
                // At the cap: any further byte means the stream is longer
                // than allowed (libzstd's dstSize_tooSmall).
                let mut extra = [0u8; 1];
                if dec.read(&mut extra).ok()? != 0 {
                    return None;
                }
                break;
            }
            let new_len = cap.min(INITIAL_LEN.max(total.saturating_mul(2)));
            out.try_reserve_exact(new_len - out.len()).ok()?;
            out.resize(new_len, 0);
        }
        match dec.read(&mut out[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(_) => return None,
        }
    }
    out.truncate(total);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::decode_capped;
    use alloc::vec::Vec;

    /// A minimal single-segment zstd frame holding `payload` in one raw block.
    fn raw_frame(payload: &[u8]) -> Vec<u8> {
        assert!(payload.len() < 256, "1-byte Frame_Content_Size");
        let mut f = vec![0x28, 0xB5, 0x2F, 0xFD];
        f.push(0x20); // descriptor: single segment, 1-byte content size, no checksum
        f.push(payload.len() as u8);
        // Block header: last block, raw, size = payload length.
        let bh = ((payload.len() as u32) << 3) | 1;
        f.extend_from_slice(&bh.to_le_bytes()[..3]);
        f.extend_from_slice(payload);
        f
    }

    #[test]
    fn decodes_within_cap() {
        let f = raw_frame(b"hello");
        assert_eq!(decode_capped(&f, 5).as_deref(), Some(&b"hello"[..]));
        assert_eq!(decode_capped(&f, 64).as_deref(), Some(&b"hello"[..]));
    }

    #[test]
    fn rejects_output_past_cap() {
        let f = raw_frame(b"hello");
        assert_eq!(decode_capped(&f, 4), None);
        assert_eq!(decode_capped(&f, 0), None);
    }

    /// A cap far beyond addressable memory must not be allocated up front:
    /// the buffer follows the decoded bytes. Sized-from-the-cap code would
    /// abort here.
    #[test]
    fn huge_cap_does_not_allocate_it() {
        let f = raw_frame(b"hello");
        assert_eq!(
            decode_capped(&f, usize::MAX).as_deref(),
            Some(&b"hello"[..])
        );
    }

    /// Output larger than the first buffer exercises the growth path.
    #[test]
    fn grows_past_initial_buffer() {
        // An RLE block repeats one byte; 200_000 copies spans several doublings.
        let n: u32 = 100_000; // max block size is 128 KiB, so use two blocks
        let mut f = vec![0x28, 0xB5, 0x2F, 0xFD];
        f.push(0x80); // descriptor: 4-byte content size, not single segment
        f.push(0x58); // window descriptor: 2^(10+11) = 2 MiB window
        f.extend_from_slice(&(2 * n).to_le_bytes());
        for last in [0u32, 1] {
            let bh = (n << 3) | (1 << 1) | last; // RLE block
            f.extend_from_slice(&bh.to_le_bytes()[..3]);
            f.push(0xAB);
        }
        let out = decode_capped(&f, 2 * n as usize).expect("decodes");
        assert_eq!(out.len(), 2 * n as usize);
        assert!(out.iter().all(|&b| b == 0xAB));
        assert_eq!(decode_capped(&f, 2 * n as usize - 1), None);
    }

    #[test]
    fn rejects_garbage() {
        assert_eq!(decode_capped(b"not zstd", 1024), None);
        let mut f = raw_frame(b"hello");
        f.truncate(f.len() - 2); // block shorter than its header says
        assert_eq!(decode_capped(&f, 1024), None);
    }
}
