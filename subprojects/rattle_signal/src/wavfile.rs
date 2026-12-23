//! WAV file reading and writing matching SciPy 1.18.1 `scipy.io.wavfile` (`std` only).
//!
//! The reader accepts little-endian `RIFF`, big-endian `RIFX` and 64-bit `RF64` files holding
//! integer PCM or IEEE float samples, including `WAVE_FORMAT_EXTENSIBLE` headers, and skips
//! chunks it does not know. The writer produces the same bytes as `scipy.io.wavfile.write`.

use std::path::Path;

const FORMAT_PCM: u32 = 1;
const FORMAT_IEEE_FLOAT: u32 = 3;
const FORMAT_EXTENSIBLE: u32 = 0xFFFE;

/// Decoded samples, interleaved by channel.
#[derive(Debug, Clone, PartialEq)]
pub enum WavSamples {
    /// PCM of up to 8 bits, stored unsigned with the midpoint at 128.
    U8(Vec<u8>),
    /// 16-bit PCM.
    I16(Vec<i16>),
    /// 32-bit PCM, or 24-bit PCM shifted into the high three bytes as SciPy returns it.
    I32(Vec<i32>),
    /// 32-bit IEEE float.
    F32(Vec<f32>),
    /// 64-bit IEEE float.
    F64(Vec<f64>),
}

impl WavSamples {
    /// Total number of samples over all channels.
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    /// Whether there are no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Contents of a WAV file. `samples` is interleaved, so frame `i` of channel `c` is at
/// `i * channels + c`.
#[derive(Debug, Clone, PartialEq)]
pub struct WavFile {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: WavSamples,
}

/// Bounds-checked cursor over the file bytes. Seeking past the end is allowed, as in a real file.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    big_endian: bool,
}

impl<'a> Reader<'a> {
    /// Up to `n` bytes: fewer if the data ends first.
    fn take_available(&mut self, n: usize) -> &'a [u8] {
        let start = self.pos.min(self.data.len());
        let end = start.saturating_add(n).min(self.data.len());
        self.pos = self.pos.max(end);
        &self.data[start..end]
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.take_available(N)
            .try_into()
            .map_err(|_| "Unexpected end of file.".to_string())
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.array()?;
        Ok(if self.big_endian {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.array()?;
        Ok(if self.big_endian {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }

    /// Move to the end of a chunk body that starts at `start`, including its pad byte.
    fn finish_chunk(&mut self, start: usize, size: usize) {
        self.pos = start.saturating_add(size).saturating_add(size % 2);
    }
}

struct Format {
    tag: u32,
    channels: u16,
    sample_rate: u32,
    bytes_per_sample: usize,
    bit_depth: u16,
}

fn to_usize(n: u64) -> Result<usize, String> {
    usize::try_from(n).map_err(|_| format!("Chunk size {n} exceeds the address space."))
}

fn read_format(r: &mut Reader) -> Result<Format, String> {
    let size = r.u32()? as usize;
    let start = r.pos;
    if size < 16 {
        return Err("Binary structure of wave file is not compliant".into());
    }
    let mut tag = u32::from(r.u16()?);
    let channels = r.u16()?;
    let sample_rate = r.u32()?;
    let bytes_per_second = r.u32()?;
    let block_align = r.u16()?;
    let bit_depth = r.u16()?;

    if tag == FORMAT_EXTENSIBLE && size >= 18 {
        if r.u16()? < 22 {
            return Err("Binary structure of wave file is not compliant".into());
        }
        // Valid bits per sample and channel mask, then the sub-format GUID. A GUID with the
        // standard tail wraps an ordinary format tag.
        r.array::<6>()?;
        let sub_format = r.u32()?;
        let tail: [u8; 12] = r.array()?;
        let expected: &[u8; 12] = if r.big_endian {
            b"\x00\x00\x00\x10\x80\x00\x00\xaa\x00\x38\x9b\x71"
        } else {
            b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        };
        if tail == *expected {
            tag = sub_format;
        }
    }
    if tag != FORMAT_PCM && tag != FORMAT_IEEE_FLOAT {
        return Err(format!(
            "Unknown wave file format: {tag:#06x}. Supported formats: PCM, IEEE_FLOAT"
        ));
    }
    if tag == FORMAT_PCM
        && u64::from(bytes_per_second) != u64::from(sample_rate) * u64::from(block_align)
    {
        return Err(format!(
            "WAV header is invalid: nAvgBytesPerSec must equal product of nSamplesPerSec and \
             nBlockAlign, but file has nSamplesPerSec = {sample_rate}, nBlockAlign = \
             {block_align}, and nAvgBytesPerSec = {bytes_per_second}"
        ));
    }
    if channels == 0 || block_align < channels {
        return Err(format!(
            "WAV header is invalid: {channels} channels with nBlockAlign = {block_align}"
        ));
    }
    r.finish_chunk(start, size);
    Ok(Format {
        tag,
        channels,
        sample_rate,
        bytes_per_sample: usize::from(block_align / channels),
        bit_depth,
    })
}

/// Decode fixed-width samples with the byte order of the file, ignoring a trailing partial sample.
fn decode<const N: usize, T>(
    bytes: &[u8],
    big_endian: bool,
    from_le: fn([u8; N]) -> T,
    from_be: fn([u8; N]) -> T,
) -> Vec<T> {
    let convert = if big_endian { from_be } else { from_le };
    bytes
        .as_chunks::<N>()
        .0
        .iter()
        .map(|&c| convert(c))
        .collect()
}

fn read_samples(r: &mut Reader, fmt: &Format, size: usize) -> Result<WavSamples, String> {
    let start = r.pos;
    let bytes = r.take_available(size);
    r.finish_chunk(start, size);
    let be = r.big_endian;
    let depth = fmt.bit_depth;
    let samples = match (fmt.tag, fmt.bytes_per_sample) {
        (FORMAT_PCM, 1) if (1..=8).contains(&depth) => WavSamples::U8(bytes.to_vec()),
        (FORMAT_PCM, 2) if (9..=64).contains(&depth) => {
            WavSamples::I16(decode(bytes, be, i16::from_le_bytes, i16::from_be_bytes))
        }
        (FORMAT_PCM, 3) if depth > 8 => {
            if !bytes.len().is_multiple_of(3) {
                return Err("24-bit data chunk ends in the middle of a sample.".into());
            }
            WavSamples::I32(decode(
                bytes,
                be,
                |[a, b, c]| i32::from_le_bytes([0, a, b, c]),
                |[a, b, c]| i32::from_be_bytes([a, b, c, 0]),
            ))
        }
        (FORMAT_PCM, 4) if (9..=64).contains(&depth) => {
            WavSamples::I32(decode(bytes, be, i32::from_le_bytes, i32::from_be_bytes))
        }
        (FORMAT_IEEE_FLOAT, 4) if depth == 32 => {
            WavSamples::F32(decode(bytes, be, f32::from_le_bytes, f32::from_be_bytes))
        }
        (FORMAT_IEEE_FLOAT, 8) if depth == 64 => {
            WavSamples::F64(decode(bytes, be, f64::from_le_bytes, f64::from_be_bytes))
        }
        (tag, width) => {
            let kind = if tag == FORMAT_PCM {
                "integer"
            } else {
                "floating-point"
            };
            return Err(format!(
                "Unsupported bit depth: the WAV file has {depth}-bit {kind} data in \
                 {width}-byte containers."
            ));
        }
    };
    if !samples.len().is_multiple_of(usize::from(fmt.channels)) {
        return Err(format!(
            "Data chunk holds {} samples, which is not a whole number of {}-channel frames.",
            samples.len(),
            fmt.channels
        ));
    }
    Ok(samples)
}

/// Parse a WAV file held in memory (`scipy.io.wavfile.read`).
///
/// A data chunk that is cut short by the end of the file yields the samples that are present,
/// and if there are several data chunks the last one wins, both as in SciPy. Unlike SciPy, 64-bit
/// integer PCM is rejected because [`WavSamples`] has no variant for it.
pub fn read_wav_bytes(data: &[u8]) -> Result<WavFile, String> {
    let mut r = Reader {
        data,
        pos: 0,
        big_endian: false,
    };
    let magic = r.take_available(4);
    let is_rf64 = match magic {
        b"RIFF" => false,
        b"RIFX" => {
            r.big_endian = true;
            false
        }
        b"RF64" => true,
        other => {
            return Err(format!(
                "File format {:?} not understood. Only 'RIFF', 'RIFX', and 'RF64' supported.",
                String::from_utf8_lossy(other)
            ));
        }
    };
    let riff_size = r.u32()?;
    let form = r.take_available(4);
    if form != b"WAVE" {
        return Err(format!(
            "Not a WAV file. RIFF form type is {:?}.",
            String::from_utf8_lossy(form)
        ));
    }
    let (file_size, rf64_data_size) = if is_rf64 {
        // The 32-bit sizes are placeholders; the real ones are in a leading ds64 chunk.
        if r.take_available(4) != b"ds64" {
            return Err("Invalid RF64 file: ds64 chunk not found.".into());
        }
        let ds64_size = r.u32()? as usize;
        let start = r.pos;
        let riff_size = u64::from_le_bytes(r.array()?);
        let data_size = u64::from_le_bytes(r.array()?);
        r.pos = start.saturating_add(ds64_size.max(16));
        (riff_size.saturating_add(8), Some(to_usize(data_size)?))
    } else {
        (u64::from(riff_size) + 8, None)
    };

    let mut format: Option<Format> = None;
    let mut samples: Option<WavSamples> = None;
    while (r.pos as u64) < file_size {
        let id = r.take_available(4);
        if id.len() < 4 {
            if samples.is_some() {
                break;
            }
            return Err("Unexpected end of file.".into());
        }
        match id {
            b"fmt " => format = Some(read_format(&mut r)?),
            b"data" => {
                let fmt = format.as_ref().ok_or("No fmt chunk before data")?;
                let size = r.u32()? as usize;
                samples = Some(read_samples(&mut r, fmt, rf64_data_size.unwrap_or(size))?);
            }
            _ => {
                let size = match r.u32() {
                    Ok(size) => size as usize,
                    Err(_) if samples.is_some() => break,
                    Err(e) => return Err(e),
                };
                let start = r.pos;
                r.finish_chunk(start, size);
            }
        }
    }
    match (format, samples) {
        (Some(format), Some(samples)) => Ok(WavFile {
            sample_rate: format.sample_rate,
            channels: format.channels,
            samples,
        }),
        _ => Err("WAV file has no data chunk.".into()),
    }
}

/// Read a WAV file from disk. See [`read_wav_bytes`].
pub fn read_wav(path: &Path) -> Result<WavFile, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    read_wav_bytes(&data)
}

/// Serialize a WAV file to the exact bytes `scipy.io.wavfile.write` produces.
///
/// As in SciPy, an odd-length data chunk is not padded. Fails if `channels` is zero or does not
/// divide the sample count, or if a size overflows its header field (SciPy switches to `RF64`
/// above 4 GiB; this function reports an error instead).
pub fn write_wav_bytes(wav: &WavFile) -> Result<Vec<u8>, String> {
    let (tag, width) = match &wav.samples {
        WavSamples::U8(_) => (FORMAT_PCM, 1u16),
        WavSamples::I16(_) => (FORMAT_PCM, 2),
        WavSamples::I32(_) => (FORMAT_PCM, 4),
        WavSamples::F32(_) => (FORMAT_IEEE_FLOAT, 4),
        WavSamples::F64(_) => (FORMAT_IEEE_FLOAT, 8),
    };
    let is_float = tag == FORMAT_IEEE_FLOAT;
    let count = wav.samples.len();
    let channels = usize::from(wav.channels);
    if channels == 0 || !count.is_multiple_of(channels) {
        return Err(format!(
            "{count} samples do not form whole {channels}-channel frames"
        ));
    }
    let block_align = wav
        .channels
        .checked_mul(width)
        .ok_or("too many channels for a WAV header")?;
    let bytes_per_second = wav
        .sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or("byte rate does not fit in a WAV header")?;
    let fmt_size: u32 = if is_float { 18 } else { 16 };
    // "WAVE", the fmt chunk, the fact chunk for float data, and the data chunk header.
    let header_size = 4 + 8 + fmt_size + if is_float { 12 } else { 0 } + 8;
    let too_large = "data is too large for a RIFF file (4 GiB limit)";
    let data_size = count
        .checked_mul(usize::from(width))
        .and_then(|n| u32::try_from(n).ok())
        .ok_or(too_large)?;
    let riff_size = data_size.checked_add(header_size).ok_or(too_large)?;

    let mut out = Vec::with_capacity(riff_size as usize + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&fmt_size.to_le_bytes());
    out.extend_from_slice(&(tag as u16).to_le_bytes());
    out.extend_from_slice(&wav.channels.to_le_bytes());
    out.extend_from_slice(&wav.sample_rate.to_le_bytes());
    out.extend_from_slice(&bytes_per_second.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&(width * 8).to_le_bytes());
    if is_float {
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(b"fact");
        out.extend_from_slice(&4u32.to_le_bytes());
        // Fits because the frame count is at most `data_size`.
        out.extend_from_slice(&((count / channels) as u32).to_le_bytes());
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    match &wav.samples {
        WavSamples::U8(v) => out.extend_from_slice(v),
        WavSamples::I16(v) => out.extend(v.iter().flat_map(|s| s.to_le_bytes())),
        WavSamples::I32(v) => out.extend(v.iter().flat_map(|s| s.to_le_bytes())),
        WavSamples::F32(v) => out.extend(v.iter().flat_map(|s| s.to_le_bytes())),
        WavSamples::F64(v) => out.extend(v.iter().flat_map(|s| s.to_le_bytes())),
    }
    Ok(out)
}

/// Write a WAV file to disk (`scipy.io.wavfile.write`). See [`write_wav_bytes`].
pub fn write_wav(path: &Path, wav: &WavFile) -> Result<(), String> {
    let bytes = write_wav_bytes(wav)?;
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}
