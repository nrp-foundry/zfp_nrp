//! The bit stream blocks are coded into: zfp's `bitstream.inl` with its default 64-bit word,
//! plus a zero-copy [`BitReader`] over byte slices.

use alloc::vec::Vec;

/// Internal bit-reading interface shared by [`BitStream`] and [`BitReader`].
pub(crate) trait BitRead {
    fn read_position(&self) -> u64;
    fn skip(&mut self, n: u32);
    fn read_bit(&mut self) -> bool;
    fn read_bits(&mut self, n: u32) -> u64;
}

/// Internal bit-writing interface shared by [`BitStream`] and [`ByteVecWriter`].
pub(crate) trait BitWrite {
    fn write_position(&self) -> u64;
    fn write_bit(&mut self, bit: bool) -> bool;
    fn write_bits(&mut self, value: u64, n: u32) -> u64;
    fn pad(&mut self, n: u32);
}

/// A stream of bits in 64-bit words, written and read from the least significant bit of each
/// word up.
///
/// One stream is either written or read at a time; [`rewind`](Self::rewind) goes back to the
/// start for the other. Reading past the last word gives zeros, and writing past it adds
/// words.
#[derive(Clone, Debug, Default)]
pub struct BitStream {
    words: Vec<u64>,
    /// The next 64-bit word index to read or write.
    next: u64,
    /// Bits held between whole words: those still to read, or those written but not yet
    /// stored.
    buffer: u64,
    /// How many bits `buffer` holds, 0 to 63.
    buffered: u32,
    /// Whether `buffer` holds prefetched unread bits (`true`) rather than unwritten bits
    /// (`false`).
    reading: bool,
}

impl BitStream {
    /// A stream over `words`, positioned at the start. To write a field, give it capacity for
    /// as many words as [`Settings::max_stream_len`](crate::Settings::max_stream_len) allows
    /// (bytes divided by eight) via [`with_capacity`](Self::with_capacity).
    #[must_use]
    pub fn new(words: Vec<u64>) -> Self {
        Self {
            words,
            ..Self::default()
        }
    }

    /// An empty stream with capacity reserved for `words` 64-bit words without zero-filling.
    #[must_use]
    pub fn with_capacity(words: usize) -> Self {
        Self::new(Vec::with_capacity(words))
    }

    /// A stream over `bytes`, read as little-endian words, with zeros read lazily past the
    /// end of `bytes`.
    ///
    /// Only the words present in `bytes` are allocated upfront; `min_words` is accepted for
    /// compatibility with callers that pass an upper-bound word count, as reading past the
    /// stored words yields zeros either way.
    #[must_use]
    pub fn from_bytes(bytes: &[u8], min_words: usize) -> Self {
        let _ = min_words;
        let word_count = bytes.len().div_ceil(8);
        let mut words = Vec::with_capacity(word_count);
        let (chunks, rem) = bytes.as_chunks::<8>();
        for &chunk in chunks {
            words.push(u64::from_le_bytes(chunk));
        }
        if !rem.is_empty() {
            let mut word = [0u8; 8];
            word[..rem.len()].copy_from_slice(rem);
            words.push(u64::from_le_bytes(word));
        }
        Self::new(words)
    }

    /// The words up to the current word cursor, as little-endian bytes. Call
    /// [`flush`](Self::flush) first to include the last, partial word.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let end = usize::try_from(self.next)
            .unwrap_or(usize::MAX)
            .min(self.words.len());
        let mut bytes = Vec::with_capacity(end * 8);
        for &word in &self.words[..end] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    /// All the stream's stored words.
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// The bytes of the whole words written or read so far (`stream_size`), saturating at
    /// `usize::MAX`.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        usize::try_from(self.next.saturating_mul(8)).unwrap_or(usize::MAX)
    }

    /// The position of the next bit to read (`stream_rtell`).
    #[must_use]
    pub fn read_position(&self) -> u64 {
        if self.reading && self.buffered > 0 && self.next > 0 {
            (self.next - 1)
                .saturating_mul(64)
                .saturating_add(64 - u64::from(self.buffered))
        } else {
            self.next.saturating_mul(64)
        }
    }

    /// The position of the next bit to write (`stream_wtell`).
    #[must_use]
    pub fn write_position(&self) -> u64 {
        let base = self.next.saturating_mul(64);
        if self.reading {
            base
        } else {
            base.saturating_add(u64::from(self.buffered))
        }
    }

    /// Back to the start, to read or to write (`stream_rewind`).
    pub fn rewind(&mut self) {
        self.next = 0;
        self.buffer = 0;
        self.buffered = 0;
        self.reading = false;
    }

    /// Moves the read position to `position` (`stream_rseek`).
    pub fn seek(&mut self, position: u64) {
        self.next = position / 64;
        let offset = (position % 64) as u32;
        self.reading = true;
        if offset == 0 {
            self.buffer = 0;
            self.buffered = 0;
        } else {
            self.buffer = self.read_word() >> offset;
            self.buffered = 64 - offset;
        }
    }

    /// Skips `n` bits when reading (`stream_skip`), saturating at `u64::MAX`.
    pub fn skip(&mut self, n: u32) {
        self.seek(self.read_position().saturating_add(u64::from(n)));
    }

    /// Reads one bit (`stream_read_bit`).
    #[must_use]
    #[inline]
    pub fn read_bit(&mut self) -> bool {
        if !self.reading {
            self.buffer = 0;
            self.buffered = 0;
            self.reading = true;
        }
        if self.buffered == 0 {
            self.buffer = self.read_word();
            self.buffered = 64;
        }
        self.buffered -= 1;
        let bit = self.buffer & 1 != 0;
        self.buffer >>= 1;
        bit
    }

    /// Reads `n` bits, 0 to 64, the first into the least significant place
    /// (`stream_read_bits`).
    ///
    /// # Panics
    ///
    /// Panics if `n > 64`.
    #[must_use]
    #[inline]
    pub fn read_bits(&mut self, n: u32) -> u64 {
        assert!(n <= 64, "cannot read more than 64 bits at once");
        if !self.reading {
            self.buffer = 0;
            self.buffered = 0;
            self.reading = true;
        }
        let mut value = self.buffer;
        if self.buffered < n {
            // One more word always holds enough.
            let word = self.read_word();
            value = value.wrapping_add(word << self.buffered);
            self.buffered += 64 - n;
            if self.buffered == 0 {
                self.buffer = 0;
            } else {
                self.buffer = word >> (64 - self.buffered);
                value &= (2u64 << (n - 1)).wrapping_sub(1);
            }
        } else {
            self.buffered -= n;
            // (A shift by the whole word is not made: n is 64 only with 64 buffered bits.)
            if n < 64 {
                self.buffer >>= n;
                value &= (1 << n) - 1;
            } else {
                self.buffer = 0;
            }
        }
        value
    }

    /// Writes one bit and returns it (`stream_write_bit`).
    #[inline]
    pub fn write_bit(&mut self, bit: bool) -> bool {
        self.enter_write_mode();
        self.buffer = self.buffer.wrapping_add(u64::from(bit) << self.buffered);
        self.buffered += 1;
        if self.buffered == 64 {
            self.write_word(self.buffer);
            self.buffer = 0;
            self.buffered = 0;
        }
        bit
    }

    /// Writes the `n` least significant bits of `value`, 0 to 64, and returns the bits of
    /// `value` above them (`stream_write_bits`).
    ///
    /// # Panics
    ///
    /// Panics if `n > 64`.
    #[inline]
    pub fn write_bits(&mut self, value: u64, n: u32) -> u64 {
        assert!(n <= 64, "cannot write more than 64 bits at once");
        self.enter_write_mode();
        self.buffer = self.buffer.wrapping_add(value << self.buffered);
        self.buffered += n;
        if self.buffered >= 64 {
            // n is at least 1 here; shifting in two steps keeps each shift below 64.
            let (value, n) = (value >> 1, n - 1);
            self.buffered -= 64;
            self.write_word(self.buffer);
            self.buffer = value >> (n - self.buffered);
            self.buffer &= (1 << self.buffered) - 1;
            return value >> n;
        }
        // Here fewer than 64 bits are buffered, so n is below 64.
        self.buffer &= (1 << self.buffered) - 1;
        value >> n
    }

    /// Writes `n` zero bits (`stream_pad`).
    pub fn pad(&mut self, n: u32) {
        self.enter_write_mode();
        let total = u64::from(self.buffered) + u64::from(n);
        if total >= 64 {
            self.write_word(self.buffer);
            self.buffer = 0;
            let zero_words = (total / 64) - 1;
            if zero_words > 0 {
                self.write_zero_words(zero_words);
            }
            self.buffered = (total % 64) as u32;
        } else {
            self.buffered = total as u32;
        }
    }

    /// Writes zeros to the end of the current word, so that everything written is stored.
    /// Returns the zero bits added (`stream_flush`).
    pub fn flush(&mut self) -> u32 {
        self.enter_write_mode();
        let padding = (64 - self.buffered) % 64;
        if padding != 0 {
            self.pad(padding);
        }
        padding
    }

    #[inline]
    fn enter_write_mode(&mut self) {
        if self.reading {
            self.buffer = 0;
            self.buffered = 0;
            self.reading = false;
        }
    }

    #[inline]
    fn read_word(&mut self) -> u64 {
        let word = usize::try_from(self.next)
            .ok()
            .and_then(|i| self.words.get(i))
            .copied()
            .unwrap_or(0);
        self.next = self.next.saturating_add(1);
        word
    }

    #[inline]
    fn write_word(&mut self, word: u64) {
        let index = usize::try_from(self.next).expect("stream word position exceeds usize::MAX");
        if index < self.words.len() {
            self.words[index] = word;
        } else {
            if index > self.words.len() {
                self.words.resize(index, 0);
            }
            self.words.push(word);
        }
        self.next = self.next.saturating_add(1);
    }

    fn write_zero_words(&mut self, count: u64) {
        let index = usize::try_from(self.next).expect("stream word position exceeds usize::MAX");
        let count_usize = usize::try_from(count).expect("zero padding exceeds usize::MAX");
        let end = index
            .checked_add(count_usize)
            .expect("stream word position exceeds usize::MAX");
        if index > self.words.len() {
            self.words.resize(end, 0);
        } else {
            let overlap = end.min(self.words.len());
            self.words[index..overlap].fill(0);
            if end > self.words.len() {
                self.words.resize(end, 0);
            }
        }
        self.next = self.next.saturating_add(count);
    }
}

impl BitRead for BitStream {
    #[inline]
    fn read_position(&self) -> u64 {
        Self::read_position(self)
    }

    #[inline]
    fn skip(&mut self, n: u32) {
        Self::skip(self, n);
    }

    #[inline]
    fn read_bit(&mut self) -> bool {
        Self::read_bit(self)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> u64 {
        Self::read_bits(self, n)
    }
}

impl BitWrite for BitStream {
    #[inline]
    fn write_position(&self) -> u64 {
        Self::write_position(self)
    }

    #[inline]
    fn write_bit(&mut self, bit: bool) -> bool {
        Self::write_bit(self, bit)
    }

    #[inline]
    fn write_bits(&mut self, value: u64, n: u32) -> u64 {
        Self::write_bits(self, value, n)
    }

    #[inline]
    fn pad(&mut self, n: u32) {
        Self::pad(self, n);
    }
}

/// Zero-copy bit reader directly over a byte slice, reading 64-bit little-endian words on the
/// fly without allocating a word buffer.
///
/// Like [`BitStream`], reading past the end of `bytes` yields zeros.
#[derive(Clone, Debug, Default)]
pub struct BitReader<'a> {
    bytes: &'a [u8],
    next_word: u64,
    buffer: u64,
    buffered: u32,
}

impl<'a> BitReader<'a> {
    /// Creates a zero-copy reader positioned at bit 0 of `bytes`.
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            next_word: 0,
            buffer: 0,
            buffered: 0,
        }
    }

    /// The underlying byte slice.
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// The position of the next bit to read (`stream_rtell`).
    #[must_use]
    pub fn read_position(&self) -> u64 {
        if self.buffered > 0 && self.next_word > 0 {
            (self.next_word - 1)
                .saturating_mul(64)
                .saturating_add(64 - u64::from(self.buffered))
        } else {
            self.next_word.saturating_mul(64)
        }
    }

    /// Moves back to bit 0 (`stream_rewind`).
    pub fn rewind(&mut self) {
        self.next_word = 0;
        self.buffer = 0;
        self.buffered = 0;
    }

    /// Moves the read position to `position` (`stream_rseek`).
    pub fn seek(&mut self, position: u64) {
        self.next_word = position / 64;
        let offset = (position % 64) as u32;
        if offset == 0 {
            self.buffer = 0;
            self.buffered = 0;
        } else {
            self.buffer = self.read_word() >> offset;
            self.buffered = 64 - offset;
        }
    }

    /// Skips `n` bits (`stream_skip`), saturating at `u64::MAX`.
    pub fn skip(&mut self, n: u32) {
        self.seek(self.read_position().saturating_add(u64::from(n)));
    }

    /// Reads one bit (`stream_read_bit`).
    #[must_use]
    #[inline]
    pub fn read_bit(&mut self) -> bool {
        if self.buffered == 0 {
            self.buffer = self.read_word();
            self.buffered = 64;
        }
        self.buffered -= 1;
        let bit = self.buffer & 1 != 0;
        self.buffer >>= 1;
        bit
    }

    /// Reads `n` bits, 0 to 64, the first into the least significant place
    /// (`stream_read_bits`).
    ///
    /// # Panics
    ///
    /// Panics if `n > 64`.
    #[must_use]
    #[inline]
    pub fn read_bits(&mut self, n: u32) -> u64 {
        assert!(n <= 64, "cannot read more than 64 bits at once");
        let mut value = self.buffer;
        if self.buffered < n {
            let word = self.read_word();
            value = value.wrapping_add(word << self.buffered);
            self.buffered += 64 - n;
            if self.buffered == 0 {
                self.buffer = 0;
            } else {
                self.buffer = word >> (64 - self.buffered);
                value &= (2u64 << (n - 1)).wrapping_sub(1);
            }
        } else {
            self.buffered -= n;
            if n < 64 {
                self.buffer >>= n;
                value &= (1 << n) - 1;
            } else {
                self.buffer = 0;
            }
        }
        value
    }

    #[inline]
    fn read_word(&mut self) -> u64 {
        let word_idx = self.next_word;
        self.next_word = self.next_word.saturating_add(1);
        let Some(byte_offset) = word_idx
            .checked_mul(8)
            .and_then(|off| usize::try_from(off).ok())
        else {
            return 0;
        };
        if let Some(end) = byte_offset.checked_add(8)
            && end <= self.bytes.len()
        {
            let mut word = [0u8; 8];
            word.copy_from_slice(&self.bytes[byte_offset..end]);
            return u64::from_le_bytes(word);
        }
        if byte_offset < self.bytes.len() {
            let rem = &self.bytes[byte_offset..];
            let mut word = [0u8; 8];
            word[..rem.len()].copy_from_slice(rem);
            u64::from_le_bytes(word)
        } else {
            0
        }
    }
}

impl BitRead for BitReader<'_> {
    #[inline]
    fn read_position(&self) -> u64 {
        Self::read_position(self)
    }

    #[inline]
    fn skip(&mut self, n: u32) {
        Self::skip(self, n);
    }

    #[inline]
    fn read_bit(&mut self) -> bool {
        Self::read_bit(self)
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> u64 {
        Self::read_bits(self, n)
    }
}

/// Sequential bit writer appending little-endian 64-bit words directly into a `Vec<u8>`,
/// avoiding an intermediate `Vec<u64>` allocation in `compress` / `compress_into`.
pub(crate) struct ByteVecWriter<'a> {
    out: &'a mut Vec<u8>,
    words_written: u64,
    buffer: u64,
    buffered: u32,
}

impl<'a> ByteVecWriter<'a> {
    pub(crate) fn new(out: &'a mut Vec<u8>) -> Self {
        Self {
            out,
            words_written: 0,
            buffer: 0,
            buffered: 0,
        }
    }

    pub(crate) fn flush(&mut self) -> u32 {
        let padding = (64 - self.buffered) % 64;
        if padding != 0 {
            self.pad(padding);
        }
        padding
    }

    #[inline]
    fn write_word(&mut self, word: u64) {
        self.out.extend_from_slice(&word.to_le_bytes());
        self.words_written += 1;
    }
}

impl BitWrite for ByteVecWriter<'_> {
    #[inline]
    fn write_position(&self) -> u64 {
        self.words_written * 64 + u64::from(self.buffered)
    }

    #[inline]
    fn write_bit(&mut self, bit: bool) -> bool {
        self.buffer = self.buffer.wrapping_add(u64::from(bit) << self.buffered);
        self.buffered += 1;
        if self.buffered == 64 {
            self.write_word(self.buffer);
            self.buffer = 0;
            self.buffered = 0;
        }
        bit
    }

    #[inline]
    fn write_bits(&mut self, value: u64, n: u32) -> u64 {
        debug_assert!(n <= 64);
        self.buffer = self.buffer.wrapping_add(value << self.buffered);
        self.buffered += n;
        if self.buffered >= 64 {
            let (value, n) = (value >> 1, n - 1);
            self.buffered -= 64;
            self.write_word(self.buffer);
            self.buffer = value >> (n - self.buffered);
            self.buffer &= (1 << self.buffered) - 1;
            return value >> n;
        }
        self.buffer &= (1 << self.buffered) - 1;
        value >> n
    }

    fn pad(&mut self, n: u32) {
        let total = u64::from(self.buffered) + u64::from(n);
        if total >= 64 {
            self.write_word(self.buffer);
            self.buffer = 0;
            let zero_words = (total / 64) - 1;
            if zero_words > 0 {
                let zero_bytes = usize::try_from(zero_words * 8)
                    .expect("padding byte length exceeds usize::MAX");
                self.out.resize(self.out.len() + zero_bytes, 0);
                self.words_written += zero_words;
            }
            self.buffered = (total % 64) as u32;
        } else {
            self.buffered = total as u32;
        }
    }
}
