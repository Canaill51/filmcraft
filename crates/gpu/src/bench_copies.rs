//! Temporary micro-benchmark (not for upstream): what one 4K export frame's transfers cost on this
//! device. `cargo test --release -p filmcraft-gpu bench_copies -- --ignored --nocapture`

use std::time::Instant;

const SW: u32 = 2688;
const SH: u32 = 2016;
const OUT: u64 = 3840 * 2160 * 3 / 2;
const N: usize = 240;

fn plane(device: &wgpu::Device, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn write(queue: &wgpu::Queue, t: &wgpu::Texture, bytes: &[u8], w: u32, h: u32) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
}

/// One frame: upload (new textures, like `plane_texture`), and/or read back `OUT` bytes.
#[allow(clippy::too_many_arguments)]
fn frame(device: &wgpu::Device, queue: &wgpu::Queue, up: bool, down: bool, src: &[u8], storage: &wgpu::Buffer, staging: &wgpu::Buffer, out: &mut Vec<u8>) {
    let (cw, ch) = (SW / 2, SH / 2);
    let _keep = up.then(|| {
        let (y, u, v) = (plane(device, SW, SH), plane(device, cw, ch), plane(device, cw, ch));
        write(queue, &y, &src[..(SW * SH) as usize], SW, SH);
        write(queue, &u, &src[..(cw * ch) as usize], cw, ch);
        write(queue, &v, &src[..(cw * ch) as usize], cw, ch);
        (y, u, v)
    });
    let mut enc = device.create_command_encoder(&Default::default());
    if down {
        enc.copy_buffer_to_buffer(storage, 0, staging, 0, OUT);
    }
    let sub = queue.submit([enc.finish()]);
    if down {
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        crate::wait_submission_mapped(device, Some(sub), &rx).expect("mapped");
        out.clear();
        out.extend_from_slice(&slice.get_mapped_range().unwrap());
        staging.unmap();
    } else {
        device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None }).unwrap();
    }
}

/// The bench source: `FILMCRAFT_BENCH_SRC=16` is a 10-bit 3840x2880 frame (the DJI HEVC clip),
/// otherwise the 8-bit 2688x2016 one.
fn source() -> (u32, u32, filmcraft_frame::PixelData) {
    use filmcraft_frame::{Chroma, PixelData};
    use std::sync::Arc;
    if std::env::var("FILMCRAFT_BENCH_SRC").as_deref() == Ok("16") {
        let (w, h) = (3840u32, 2880u32);
        let (cw, ch) = (w / 2, h / 2);
        let y: Vec<u16> = (0..w * h).map(|i| (64 + ((i % w) * 876 / w)) as u16).collect();
        let u: Vec<u16> = (0..cw * ch).map(|i| (256 + (i / cw) * 512 / ch) as u16).collect();
        let v: Vec<u16> = (0..cw * ch).map(|i| (800 - (i % cw) * 400 / cw) as u16).collect();
        return (w, h, PixelData::Yuv16 { planes: [Arc::new(y), Arc::new(u), Arc::new(v)], chroma: Chroma::C420, bits: 10, alpha: None });
    }
    let (cw, ch) = (SW / 2, SH / 2);
    let y: Vec<u8> = (0..SW * SH).map(|i| (16 + ((i % SW) * 219 / SW)) as u8).collect();
    let u: Vec<u8> = (0..cw * ch).map(|i| (64 + (i / cw) * 128 / ch) as u8).collect();
    let v: Vec<u8> = (0..cw * ch).map(|i| (200 - (i % cw) * 100 / cw) as u8).collect();
    (SW, SH, PixelData::Yuv8 { planes: [Arc::new(y), Arc::new(u), Arc::new(v)], chroma: Chroma::C420, alpha: None })
}

/// A copy of `d` with fresh planes, as a decoder hands them over.
fn fresh(d: &filmcraft_frame::PixelData) -> filmcraft_frame::PixelData {
    use filmcraft_frame::PixelData;
    use std::sync::Arc;
    match d {
        PixelData::Yuv8 { planes, chroma, alpha } => PixelData::Yuv8 { planes: planes.clone().map(|p| Arc::new((*p).clone())), chroma: *chroma, alpha: alpha.clone() },
        PixelData::Yuv16 { planes, chroma, bits, alpha } => {
            PixelData::Yuv16 { planes: planes.clone().map(|p| Arc::new((*p).clone())), chroma: *chroma, bits: *bits, alpha: alpha.clone() }
        }
        other => other.clone(),
    }
}

#[test]
#[ignore]
fn bench_copies() {
    let Some((device, queue)) = crate::blend_tests::device() else { return };
    let src = vec![7u8; (SW * SH) as usize];
    for (name, up, down) in [("upload 8 Mo", true, false), ("readback 12 Mo", false, true), ("both", true, true)] {
        for threads in [1usize, 4] {
            let t = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| {
                        let buf = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: OUT, usage, mapped_at_creation: false });
                        let storage = buf(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
                        let staging = buf(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
                        let mut out = Vec::new();
                        for _ in 0..N / threads {
                            frame(&device, &queue, up, down, &src, &storage, &staging, &mut out);
                        }
                    });
                }
            });
            let ms = t.elapsed().as_secs_f64() * 1e3 / N as f64;
            eprintln!("{name:16} {threads} fil(s): {ms:.2} ms/image ({:.0} i/s)", 1e3 / ms);
        }
    }
}

/// The compositor alone, as the 4K export uses it: a 2688x2016 4:2:0 picture fitted into
/// 3840x2160, converted to I420 and read back. A fresh `VideoFrame` per image (no upload cache).
#[test]
#[ignore]
fn bench_composite() {
    use crate::GpuCompositor;
    use filmcraft_frame::VideoFrame;
    use filmcraft_geom::Affine;
    use filmcraft_render::Blend;
    use filmcraft_render::plan::{FramePlan, PlanLayer};
    use std::sync::Arc;
    use std::time::Duration;
    let Some((device, queue)) = crate::blend_tests::device() else { return };
    let (sw, sh, src) = source();
    let k = 2160.0 / sh as f64;
    let m = Affine::translate((3840.0 - sw as f64 * k) / 2.0, 0.0).then_apply(&Affine::scale(k, k));
    for threads in [1usize, 2, 4] {
        let t = Instant::now();
        let busy = std::sync::Mutex::new(Duration::ZERO);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut c = GpuCompositor::new(&device, &queue);
                    let mut mine = Duration::ZERO;
                    for _ in 0..N / threads {
                        let frame = Arc::new(VideoFrame {
                            width: sw,
                            height: sh,
                            data: fresh(&src),
                            color: filmcraft_color::ColorInfo::REC709,
                            par: (1, 1),
                            pts: Default::default(),
                        });
                        let plan = FramePlan::Layers { width: 3840, height: 2160, layers: vec![PlanLayer::new(frame, m, 1.0, Blend::Normal)] };
                        let t = Instant::now();
                        let (_, _, px) = c.render_export_yuv420_prepared(&plan, None).expect("rendered");
                        mine += t.elapsed();
                        assert_eq!(px.len() as u64, OUT);
                    }
                    *busy.lock().unwrap() += mine;
                });
            }
        });
        let ms = t.elapsed().as_secs_f64() * 1e3 / N as f64;
        let per = busy.lock().unwrap().as_secs_f64() * 1e3 / N as f64;
        eprintln!("composite 4K {threads} fil(s): {ms:.2} ms/image ({:.0} i/s), {per:.2} ms par appel", 1e3 / ms);
    }
}

/// One thread, the passes added one at a time (each waits for the GPU).
#[test]
#[ignore]
fn bench_passes() {
    use crate::GpuCompositor;
    use filmcraft_frame::VideoFrame;
    use filmcraft_geom::Affine;
    use filmcraft_render::Blend;
    use filmcraft_render::plan::{FramePlan, PlanLayer};
    use std::sync::Arc;
    use std::time::Duration;
    let Some((device, queue)) = crate::blend_tests::device() else { return };
    let (sw, sh, src) = source();
    let k = 2160.0 / sh as f64;
    let m = Affine::translate((3840.0 - sw as f64 * k) / 2.0, 0.0).then_apply(&Affine::scale(k, k));
    let mut c = GpuCompositor::new(&device, &queue);
    c.yuv_tried = true;
    c.yuv = crate::yuv::YuvStage::new(&device);
    for step in 0..4 {
        let mut d = Duration::ZERO;
        for _ in 0..N {
            let frame = Arc::new(VideoFrame {
                width: sw,
                height: sh,
                data: fresh(&src),
                color: filmcraft_color::ColorInfo::REC709,
                par: (1, 1),
                pts: Default::default(),
            });
            let plan = FramePlan::Layers { width: 3840, height: 2160, layers: vec![PlanLayer::new(frame, m, 1.0, Blend::Normal)] };
            let t = Instant::now();
            if step == 3 {
                c.render_export_yuv420_prepared(&plan, None).expect("rendered");
            } else {
                if step > 0 {
                    c.render_plan(&plan, None, true, false);
                }
                let mut enc = device.create_command_encoder(&Default::default());
                if step == 2 {
                    c.resolve_export_rgba8(&mut enc).expect("resolved");
                }
                let sub = queue.submit([enc.finish()]);
                device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None }).unwrap();
            }
            d += t.elapsed();
        }
        let name = ["rien", "envoi + composition", "+ RGBA8", "+ NV12 + relecture"][step];
        eprintln!("{name:22} {:.2} ms/image", d.as_secs_f64() * 1e3 / N as f64);
    }
}
