//! Public-API integration tests over the committed smoke fixtures, plus
//! robustness checks: malformed, truncated, and adversarial input must return
//! an error, never panic. The byte-for-byte correctness of the output is the
//! golden test's job; this covers the consumer-facing surface and failure
//! modes.

#![cfg(not(target_arch = "wasm32"))]

use basisu::{DecodeFlags, Error, SourceFormat, TargetFormat, Transcoder};

// KTX2 smoke fixtures, one per source codec.
const ETC1S: &[u8] = include_bytes!("fixtures/etc1s.ktx2");
const UASTC: &[u8] = include_bytes!("fixtures/uastc.ktx2");

// `.basis` container smoke fixtures: an ETC1S file, an ETC1S+alpha file, and a
// UASTC file. The same payloads `Transcoder::new` must auto-detect and open
// exactly like KTX2.
const BASIS_ETC1S: &[u8] = include_bytes!("../../corpus/smoke/kodim20.basis");
const BASIS_ETC1S_ALPHA: &[u8] = include_bytes!("../../corpus/smoke/alpha3.basis");
const BASIS_UASTC: &[u8] = include_bytes!("../../corpus/smoke/kodim03_uastc.basis");

// An ETC1S video (`tex_type` video frames, P-frame conditional replenishment).
// Decodes through the stateful video API, one frame at a time in order; the
// stateless entry points reject it.
const BASIS_VIDEO: &[u8] = include_bytes!("fixtures/video.basis");

/// The 12-byte KTX2 file identifier.
const KTX2_MAGIC: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Both KTX2 fixtures open, report the right source codec, and expose sane
/// dimensions and level counts.
#[test]
fn opens_and_reports_metadata() {
    let t = Transcoder::new(ETC1S).unwrap();
    assert_eq!(t.source_format(), SourceFormat::Etc1s);
    let (w, h) = t.base_dimensions();
    assert!(w > 0 && h > 0);
    assert!(t.level_count() >= 1);

    let u = Transcoder::new(UASTC).unwrap();
    assert_eq!(u.source_format(), SourceFormat::UastcLdr);
}

/// `transcode` and `output_size` must agree, so callers can size buffers up
/// front for both block-compressed and raster targets.
#[test]
fn transcode_len_matches_output_size_for_every_supported_target() {
    let t = Transcoder::new(ETC1S).unwrap();
    let targets = [
        TargetFormat::Bc1Rgb,
        TargetFormat::Bc3Rgba,
        TargetFormat::Bc7Rgba,
        TargetFormat::Etc2Rgba,
        TargetFormat::Astc4x4Rgba,
        TargetFormat::AtcRgb,
        TargetFormat::Rgba32,
    ];
    for target in targets {
        if !t.supports(target) {
            continue;
        }
        let out = t.transcode(0, target, DecodeFlags::NONE).unwrap();
        assert_eq!(out.len(), t.output_size(0, target).unwrap(), "{target:?}");
        assert!(!out.is_empty(), "{target:?}");
    }
}

/// The caller-buffer path (`transcode_into`) produces the same bytes as the
/// allocating path.
#[test]
fn transcode_into_matches_transcode() {
    let t = Transcoder::new(UASTC).unwrap();
    let target = TargetFormat::Bc7Rgba;
    let owned = t.transcode(0, target, DecodeFlags::NONE).unwrap();

    let mut buf = vec![0u8; t.output_size(0, target).unwrap()];
    t.transcode_into(0, target, DecodeFlags::NONE, &mut buf)
        .unwrap();
    assert_eq!(owned, buf);
}

/// `transcode_into` writes directly into the caller's buffer, so it must not
/// depend on that buffer arriving zeroed: a dirty, oversized buffer gets the
/// exact same `output_size` bytes as the allocating path, and the tail beyond
/// them is left untouched. Runs a block target, a raster target, and the
/// zero-padded FXT1 layout over both source codecs' fixtures.
#[test]
fn transcode_into_dirty_buffer_matches_and_leaves_tail() {
    let cases: [(&[u8], TargetFormat); 5] = [
        (UASTC, TargetFormat::Bc7Rgba),
        (UASTC, TargetFormat::Rgba32),
        (ETC1S, TargetFormat::Etc2Rgba),
        (ETC1S, TargetFormat::Rgb565),
        (ETC1S, TargetFormat::Fxt1Rgb),
    ];
    for (data, target) in cases {
        let t = Transcoder::new(data).unwrap();
        let owned = t.transcode(0, target, DecodeFlags::NONE).unwrap();
        let needed = t.output_size(0, target).unwrap();
        assert_eq!(owned.len(), needed, "{target:?}");

        let mut buf = vec![0xAAu8; needed + 32];
        t.transcode_into(0, target, DecodeFlags::NONE, &mut buf)
            .unwrap();
        assert_eq!(owned, buf[..needed], "{target:?}: dirty-buffer bytes");
        assert!(
            buf[needed..].iter().all(|&b| b == 0xAA),
            "{target:?}: tail past output_size must be untouched"
        );
    }
}

/// An undersized output buffer fails with `OutputTooSmall` carrying the exact
/// size required.
#[test]
fn output_too_small_reports_needed() {
    let t = Transcoder::new(UASTC).unwrap();
    let target = TargetFormat::Bc7Rgba;
    let mut tiny = [0u8; 4];
    match t.transcode_into(0, target, DecodeFlags::NONE, &mut tiny) {
        Err(Error::OutputTooSmall { needed }) => {
            assert_eq!(needed, t.output_size(0, target).unwrap());
        }
        other => panic!("expected OutputTooSmall, got {other:?}"),
    }
}

/// A level index past the image's mip count is a clean `InvalidImageOrLevel`.
#[test]
fn out_of_range_level_errors() {
    let t = Transcoder::new(ETC1S).unwrap();
    assert!(matches!(
        t.transcode(9999, TargetFormat::Rgba32, DecodeFlags::NONE),
        Err(Error::InvalidImageOrLevel)
    ));
}

/// Bytes that are not any supported container (including empty and tiny
/// inputs) fail with an error instead of panicking.
#[test]
fn non_ktx2_input_errors_cleanly() {
    assert!(matches!(
        Transcoder::new(b"definitely not a ktx2 file"),
        Err(Error::InvalidData)
    ));
    assert!(Transcoder::new(&[]).is_err());
    assert!(Transcoder::new(&[0u8; 3]).is_err());
}

/// Every prefix of a valid file must error or open, but never panic.
#[test]
fn truncated_input_never_panics() {
    for n in 0..=ETC1S.len() {
        let _ = Transcoder::new(&ETC1S[..n]);
    }
    for n in 0..=UASTC.len() {
        let _ = Transcoder::new(&UASTC[..n]);
    }
}

/// A correct KTX2 identifier followed by junk: the parser must fail on the
/// bogus header/level-index rather than index out of bounds.
#[test]
fn valid_magic_with_garbage_body_never_panics() {
    for tail_len in [0usize, 16, 80, 200, 1024] {
        let mut data = KTX2_MAGIC.to_vec();
        data.extend(std::iter::repeat_n(0xCD, tail_len));
        let _ = Transcoder::new(&data);
    }
}

/// A small zstd-supercompressed KTX2 (raw ASTC HDR 6x6, one level).
#[cfg(feature = "zstd")]
const ZSTD_KTX2: &[u8] = include_bytes!("../../corpus/smoke/astc_hdr_6x6_zstd.ktx2");

/// `ZSTD_KTX2` with level 0's `uncompressedByteLength` (level index entry 0,
/// bytes 96..104) replaced by `len`.
#[cfg(feature = "zstd")]
fn zstd_ktx2_with_level_len(len: u64) -> Vec<u8> {
    let mut d = ZSTD_KTX2.to_vec();
    d[96..104].copy_from_slice(&len.to_le_bytes());
    d
}

/// A level claiming a huge uncompressed size (here 1 TiB) is rejected when the
/// file is opened, as the reference transcoder does for anything >= 2 GiB.
/// This used to reach `vec![0; len]` and abort the process.
#[cfg(feature = "zstd")]
#[test]
fn oversized_zstd_level_length_is_rejected_at_open() {
    assert!(Transcoder::new(&zstd_ktx2_with_level_len(1 << 40)).is_err());
    assert!(Transcoder::new(&zstd_ktx2_with_level_len(2048 << 20)).is_err());
}

/// A level that claims just under the 2 GiB cap but holds only a few hundred
/// compressed bytes opens, then fails to transcode with an error. Its memory
/// follows the bytes actually decoded, not the claimed size.
#[cfg(feature = "zstd")]
#[test]
fn inflated_zstd_level_length_errors_without_allocating_it() {
    let data = zstd_ktx2_with_level_len((2048 << 20) - 1);
    let t = Transcoder::new(&data).expect("under the cap, the header is valid");
    let target = (0..64)
        .filter_map(TargetFormat::from_i32)
        .find(|&f| t.supports(f))
        .expect("some supported target");
    assert!(t.transcode(0, target, DecodeFlags::from_bits(0)).is_err());
}

/// Both Basis Universal containers open through the same `Transcoder::new`,
/// with codec, alpha, and dimension metadata intact.
#[test]
fn basis_container_auto_detects_and_reports_metadata() {
    let e = Transcoder::new(BASIS_ETC1S).unwrap();
    assert_eq!(e.source_format(), SourceFormat::Etc1s);
    assert!(!e.has_alpha());
    let (w, h) = e.base_dimensions();
    assert!(w > 0 && h > 0);
    assert!(e.level_count() >= 1);

    let a = Transcoder::new(BASIS_ETC1S_ALPHA).unwrap();
    assert_eq!(a.source_format(), SourceFormat::Etc1s);
    assert!(a.has_alpha(), "alpha3.basis carries alpha slices");

    let u = Transcoder::new(BASIS_UASTC).unwrap();
    assert_eq!(u.source_format(), SourceFormat::UastcLdr);
}

/// The `transcode`/`output_size` agreement holds for `.basis` inputs too,
/// across all three smoke fixtures.
#[test]
fn basis_transcode_len_matches_output_size() {
    for data in [BASIS_ETC1S, BASIS_ETC1S_ALPHA, BASIS_UASTC] {
        let t = Transcoder::new(data).unwrap();
        for target in [
            TargetFormat::Bc1Rgb,
            TargetFormat::Bc7Rgba,
            TargetFormat::Astc4x4Rgba,
            TargetFormat::Rgba32,
            TargetFormat::Etc2Rgba,
        ] {
            if !t.supports(target) {
                continue;
            }
            let want = t.output_size(0, target).unwrap();
            let got = t.transcode(0, target, DecodeFlags::NONE).unwrap();
            assert_eq!(got.len(), want, "{target:?} output size");
        }
    }
}

/// A video file opens and is detected; the stateless transcode entry points
/// reject it (P-frames need cross-frame state) and point the caller at
/// `transcode_video_frame`.
#[test]
fn video_stateless_entry_points_reject() {
    let t = Transcoder::new(BASIS_VIDEO).unwrap();
    assert_eq!(t.source_format(), SourceFormat::Etc1s);
    assert!(t.is_video());
    assert!(matches!(
        t.transcode(0, TargetFormat::Rgba32, DecodeFlags::NONE),
        Err(Error::VideoRequiresState)
    ));
    assert!(matches!(
        t.transcode_image(0, 0, 0, TargetFormat::Etc1Rgb, DecodeFlags::NONE),
        Err(Error::VideoRequiresState)
    ));
    let mut buf = vec![0u8; t.output_size(0, TargetFormat::Rgba32).unwrap()];
    assert!(matches!(
        t.transcode_into(0, TargetFormat::Rgba32, DecodeFlags::NONE, &mut buf),
        Err(Error::VideoRequiresState)
    ));
}

/// Per-frame FNV-1a 64 checksums of the video fixture's ETC1 output.
const VIDEO_ETC1_FNV: &[u64] = &[
    0x045db398c73040b9,
    0x3e649570caf1509e,
    0xfae7e24cfcc27119,
    0x81b0a6f265dc68d2,
    0xf5fd341c67900130,
    0xb6838fcecbdf2079,
    0x2fc7f67db528ea52,
    0x47e3ae1181b45e3d,
    0xe6d8cdc6e81daf37,
    0x01d598e5b36656e9,
    0xdac01dc62680bae8,
    0xf473c958b31aa4f9,
    0x0f7dd706951de865,
    0xf9cd38ad2465c8ad,
    0x699e54aebd07a507,
];

/// FNV-1a 64-bit hash, a compact whole-frame checksum for the video test.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Every frame of the video fixture transcodes in order through the stateful
/// video API. The per-frame checksums pin the exact output bytes, including
/// the P-frames' conditional-replenishment reads of the previous frame; the
/// values were produced by this transcoder after the conformance suite proved
/// the whole sequence byte-identical to the reference C++ transcoder.
#[test]
fn video_frames_transcode_in_order() {
    let t = Transcoder::new(BASIS_VIDEO).unwrap();
    assert!(t.is_video());
    let frames = t.layer_count();
    assert_eq!(frames as usize, VIDEO_ETC1_FNV.len());

    let mut state = basisu::VideoState::new();
    for f in 0..frames {
        let etc1 = t
            .transcode_video_frame(&mut state, 0, f, TargetFormat::Etc1Rgb, DecodeFlags::NONE)
            .unwrap();
        assert_eq!(fnv1a64(&etc1), VIDEO_ETC1_FNV[f as usize], "frame {f}");
    }

    // A second pass on a reset state reproduces the same frames.
    state.reset();
    let etc1 = t
        .transcode_video_frame(&mut state, 0, 0, TargetFormat::Etc1Rgb, DecodeFlags::NONE)
        .unwrap();
    assert_eq!(fnv1a64(&etc1), VIDEO_ETC1_FNV[0]);
}

/// Flip one byte at a stride of positions through a real file; each mutant
/// must parse-or-error without panicking.
#[test]
fn byte_flipping_a_real_file_never_panics() {
    let mut data = UASTC.to_vec();
    let len = data.len();
    for i in (0..len).step_by(7) {
        let orig = data[i];
        data[i] ^= 0xFF;
        if let Ok(t) = Transcoder::new(&data) {
            // If it still opens, transcoding a level must also not panic.
            let _ = t.transcode(0, TargetFormat::Rgba32, DecodeFlags::NONE);
        }
        data[i] = orig;
    }
}

/// `data` (a KTX2 file) with its level-0 width and height replaced.
fn ktx2_with_dims(data: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut d = data.to_vec();
    d[20..24].copy_from_slice(&width.to_le_bytes());
    d[24..28].copy_from_slice(&height.to_le_bytes());
    d
}

/// Every target `t` can transcode to.
fn supported_targets(t: &Transcoder) -> Vec<TargetFormat> {
    (0..64)
        .filter_map(TargetFormat::from_i32)
        .filter(|&f| t.supports(f))
        .collect()
}

/// A raw-block KTX2 whose header claims a far larger image than its data
/// holds fails with `Truncated` before an output buffer is sized from the
/// claim (from about 1 GB up to several GB here), from every entry point and
/// for every target.
#[test]
fn raw_ktx2_claiming_huge_dimensions_fails_before_allocating() {
    #[cfg(feature = "zstd")]
    let sources = [UASTC, ZSTD_KTX2];
    #[cfg(not(feature = "zstd"))]
    let sources = [UASTC];
    for src in sources {
        let data = ktx2_with_dims(src, 46_000, 46_000);
        let t = Transcoder::new(&data).expect("the header is still well-formed");
        for target in supported_targets(&t) {
            let size = t.output_size(0, target).expect("the size is representable");
            assert!(size >= 500_000_000, "{target:?}: {size}");
            assert_eq!(
                t.transcode(0, target, DecodeFlags::NONE),
                Err(Error::Truncated),
                "{target:?}"
            );
            assert_eq!(
                t.transcode_image(0, 0, 0, target, DecodeFlags::NONE),
                Err(Error::Truncated),
                "{target:?}"
            );
        }
    }
}

/// Dimensions beyond 2^32 texels are `ImageTooLarge` from the size query and
/// every entry point, instead of overflowing 32-bit size arithmetic.
#[test]
fn dimensions_beyond_32bit_texels_are_too_large() {
    for src in [ETC1S, UASTC] {
        for (w, h) in [
            (u32::MAX, u32::MAX),
            (65_536, 65_536),
            (70_000, 70_000),
            (u32::MAX, 1),
        ] {
            let data = ktx2_with_dims(src, w, h);
            // Opening may reject the header; it must not panic.
            let Ok(t) = Transcoder::new(&data) else {
                continue;
            };
            for target in supported_targets(&t) {
                let ctx = format!("{w}x{h} {target:?}");
                assert_eq!(t.output_size(0, target), Err(Error::ImageTooLarge), "{ctx}");
                assert_eq!(
                    t.transcode(0, target, DecodeFlags::NONE),
                    Err(Error::ImageTooLarge),
                    "{ctx}"
                );
                let mut buf = [0u8; 64];
                assert_eq!(
                    t.transcode_into(0, target, DecodeFlags::NONE, &mut buf),
                    Err(Error::ImageTooLarge),
                    "{ctx}"
                );
            }
        }
    }
}

// Regression cases from issue #2 (fuzzed KTX2 headers and tables). Each one
// patches a committed fixture and must produce an error or a normal result,
// never a panic.

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}
fn get32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn get64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// Open `data` and, if that succeeds, transcode level 0 to RGBA32. Either
/// outcome is fine; reaching the end without panicking is the test.
fn open_and_transcode(data: &[u8]) {
    if let Ok(t) = Transcoder::new(data) {
        let _ = t.transcode(0, TargetFormat::Rgba32, DecodeFlags::NONE);
    }
}

/// Issue #2 case 1: an `sgdByteOffset` near `u64::MAX` used to wrap the
/// `offset + 20` bounds check and index out of range. Now rejected at open.
#[test]
fn sgd_offset_near_u64_max_is_rejected() {
    let mut b = ETC1S.to_vec();
    put64(&mut b, 64, u64::MAX - 7);
    assert!(Transcoder::new(&b).is_err());
}

/// Issue #2 case 2: a key/value entry whose alignment padding runs past
/// `kvdByteLength` at the end of the file used to underflow the scan. The
/// malformed entry is now skipped.
#[test]
fn kvd_padding_past_end_is_skipped() {
    let mut b = ETC1S.to_vec();
    while !b.len().is_multiple_of(4) {
        b.push(0);
    }
    let start = b.len() as u32;
    // keyAndValueByteLength 2, key "k\0", one padding byte.
    b.extend_from_slice(&[2, 0, 0, 0, b'k', 0, 0]);
    put32(&mut b, 56, start);
    put32(&mut b, 60, 7);
    open_and_transcode(&b);
}

/// LSB-first bit writer, the order BasisLZ reads bits in.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    n: usize,
}
impl Bits {
    fn put(&mut self, v: u32, bits: usize) {
        for i in 0..bits {
            if self.n.is_multiple_of(8) {
                self.bytes.push(0);
            }
            *self.bytes.last_mut().unwrap() |= ((v >> i) as u8 & 1) << (self.n % 8);
            self.n += 1;
        }
    }
}

/// Issue #2 case 5: an ETC1S Huffman table whose only used symbol has a
/// 12..16-bit code built an overflow tree missing the sibling slot, and a
/// stream taking the other branch read past its end. Lengths 11 (which
/// happened to stay in bounds) through 16 must all decode without panicking.
#[test]
fn huffman_single_long_code_never_reads_past_tree() {
    for length in 11u32..=16 {
        let mut b = ETC1S.to_vec();
        let sgd = get64(&b, 64) as usize;
        let levels = get32(&b, 40).max(1) as usize;
        let images = levels * get32(&b, 32).max(1) as usize * get32(&b, 36).max(1) as usize;
        let e_len = get32(&b, sgd + 4) as usize;
        let s_len = get32(&b, sgd + 8) as usize;
        let t_len = get32(&b, sgd + 12) as usize;
        let tables = sgd + 20 + 20 * images + e_len + s_len;
        // The order the code-length code sizes are sent in.
        let order = [
            17u32, 18, 19, 20, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15, 16,
        ];
        let one_symbol = |w: &mut Bits, len: u32| {
            let pos = order.iter().position(|&s| s == len).unwrap();
            w.put(1, 14); // total_used_syms
            w.put(pos as u32 + 1, 5); // num_codelength_codes
            for i in 0..=pos {
                w.put((i == pos) as u32, 3); // one 1-bit code, for `len`
            }
            w.put(0, 1); // the symbol's code-length code
        };
        let mut w = Bits::default();
        one_symbol(&mut w, length);
        for _ in 0..3 {
            one_symbol(&mut w, 1);
        }
        w.put(1, 13); // selector history buffer size
        assert!(w.bytes.len() <= t_len);
        b[tables..tables + w.bytes.len()].copy_from_slice(&w.bytes);
        // Each slice starts with bits that follow the code's path through the
        // overflow tree, then branch off at its last bit.
        for i in 0..levels {
            let ofs = get64(&b, 80 + 24 * i) as usize;
            let len = get64(&b, 88 + 24 * i) as usize;
            b[ofs..ofs + len].fill(0);
            if len >= 2 {
                b[ofs + 1] = 1 << (length - 1 - 8);
            }
        }
        open_and_transcode(&b);
    }
}
