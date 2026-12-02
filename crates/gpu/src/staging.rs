//! Upload buffers a compositor keeps mapped between frames.
//!
//! `queue.write_texture` copies the pixels into a staging buffer it allocates for every call, and
//! does so while holding the queue's pending-writes lock: export renderers on other threads then
//! wait for each other's copies (33 MB per 10-bit 3840x2880 frame). Here a frame's planes are
//! written, without any lock, into a buffer of this compositor's own, and copied to their textures
//! by the GPU in a submission of their own. The buffer is mapped again as soon as the GPU is done
//! with it (the next poll, which an export makes anyway to read its frame back). When none is
//! ready, the caller uploads through `write_texture` as before.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Buffers per compositor: one frame in flight per layer of the plan, usually one.
const RING: usize = 3;
const ALIGN: u64 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;

struct Slot {
    buf: wgpu::Buffer,
    size: u64,
    /// Mapped and not in use by the GPU.
    ready: Arc<AtomicBool>,
}

struct Open {
    slot: usize,
    used: u64,
    enc: wgpu::CommandEncoder,
}

#[derive(Default)]
pub(crate) struct Stager {
    ring: Vec<Slot>,
    open: Option<Open>,
}

/// Bytes a `w` x `h` plane of `bpp` bytes per texel takes in an upload buffer (rows padded to
/// the copy alignment, start aligned).
pub(crate) fn plane_bytes(w: u32, h: u32, bpp: u32) -> u64 {
    (u64::from(w) * u64::from(bpp)).next_multiple_of(ALIGN) * u64::from(h) + ALIGN
}

impl Stager {
    /// Start staging a frame of at most `bytes` (the sum of its [`plane_bytes`]). False when no
    /// buffer is ready: its planes then go through `write_texture`.
    pub(crate) fn begin(&mut self, device: &wgpu::Device, bytes: u64) -> bool {
        debug_assert!(self.open.is_none(), "a frame is already being staged");
        let ready = |s: &Slot| s.ready.load(Ordering::Acquire);
        let slot = match self.ring.iter().position(|s| ready(s) && s.size >= bytes) {
            Some(i) => i,
            None => {
                // a new buffer, or one in place of a ready buffer too small for this frame
                let Some(i) = (self.ring.len() < RING).then_some(self.ring.len()).or_else(|| self.ring.iter().position(ready)) else {
                    return false;
                };
                let size = bytes.next_multiple_of(1 << 20);
                let buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("filmcraft-upload"),
                    size,
                    usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: true,
                });
                let s = Slot { buf, size, ready: Arc::new(AtomicBool::new(true)) };
                match self.ring.get_mut(i) {
                    Some(old) => *old = s,
                    None => self.ring.push(s),
                }
                i
            }
        };
        let enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("filmcraft-upload") });
        self.open = Some(Open { slot, used: 0, enc });
        true
    }

    /// Write a `w` x `h` plane (`bpp` bytes per texel, rows of `w * bpp` bytes) into the open
    /// buffer and record its copy to `texture`. False when no frame is being staged or the plane
    /// does not fit: the caller writes it with `write_texture`.
    pub(crate) fn plane(&mut self, texture: &wgpu::Texture, w: u32, h: u32, bpp: u32, bytes: &[u8]) -> bool {
        let Some(open) = self.open.as_mut() else { return false };
        let Some(slot) = self.ring.get(open.slot) else { return false };
        let row = w as usize * bpp as usize;
        let pitch = (row as u64).next_multiple_of(ALIGN);
        let len = pitch * u64::from(h);
        let at = open.used.next_multiple_of(ALIGN);
        if row == 0 || h == 0 || bytes.len() < row * h as usize || at + len > slot.size {
            return false;
        }
        {
            let Ok(mut dst) = slot.buf.slice(at..at + len).get_mapped_range_mut() else { return false };
            if pitch as usize == row {
                dst.copy_from_slice(&bytes[..row * h as usize]);
            } else {
                for (y, s) in bytes.chunks_exact(row).take(h as usize).enumerate() {
                    let at = y * pitch as usize;
                    dst.slice(at..at + row).copy_from_slice(s);
                }
            }
        }
        open.enc.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &slot.buf,
                layout: wgpu::TexelCopyBufferLayout { offset: at, bytes_per_row: Some(pitch as u32), rows_per_image: Some(h) },
            },
            wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        open.used = at + len;
        true
    }

    /// Submit the copies of the frame being staged and map its buffer again for a later frame.
    pub(crate) fn finish(&mut self, queue: &wgpu::Queue) {
        let Some(open) = self.open.take() else { return };
        let Some(slot) = self.ring.get(open.slot) else { return };
        slot.buf.unmap();
        slot.ready.store(false, Ordering::Release);
        queue.submit([open.enc.finish()]);
        let ready = slot.ready.clone();
        slot.buf.slice(..).map_async(wgpu::MapMode::Write, move |r| {
            if r.is_ok() {
                ready.store(true, Ordering::Release);
            }
        });
    }
}
