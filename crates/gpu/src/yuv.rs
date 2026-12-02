//! Export conversion of the resolved 8-bit sRGB output to BT.709 limited-range 4:2:0 on the GPU,
//! with the exact codes of `filmcraft_export::rgba_to_yuv420_8`: the export then reads back
//! 1.5 bytes a pixel instead of 4, and the encoder gets its planes as they are.
//!
//! The CPU conversion is f32 arithmetic. Shaders round a division only to a few ULP and may fuse
//! a multiply and an add, so every f32 operation here is done in f64 and rounded once to f32:
//! the sum, difference and product of two f32 values are exact in f64 (or rounded once, and a
//! double rounding through 53 bits is innocuous for them), so each gives the correctly rounded
//! f32 result whatever the driver fuses. The quotient is checked against its two neighbours with
//! exact remainders. Devices without f64 in shaders keep the RGBA8 read-back.

/// Bytes of the code tables: `c / 255`, `0.2126 · c / 255`, `0.7152 · c / 255`, `0.0722 · c / 255`
/// (256 each) and the two chroma divisors, computed as `rgba_to_yuv420_8` computes them.
fn tables() -> Vec<f32> {
    let unit: [f32; 256] = std::array::from_fn(|c| c as f32 / 255.0);
    let mut t = Vec::with_capacity(1028);
    t.extend_from_slice(&unit);
    t.extend(unit.iter().map(|u| 0.2126 * u));
    t.extend(unit.iter().map(|u| 0.7152 * u));
    t.extend(unit.iter().map(|u| 0.0722 * u));
    t.extend_from_slice(&[1.8556, 1.5748, 0.0, 0.0]);
    t
}

const YUV_WGSL: &str = "
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> tab: array<f32, 1028>;
@group(0) @binding(2) var<storage, read_write> outw: array<u32>;
struct Params { w: u32, h: u32, py: u32, pc: u32, uoff: u32, voff: u32, groups: u32, pad: u32 }
@group(0) @binding(3) var<uniform> prm: Params;

// Sums and differences in f32: Vulkan rounds them correctly, and with no product among their
// operands there is nothing to fuse. Products go through f64 (exact there, rounded once), so that
// no f32 multiply exists for the driver to fuse into an FMA.
fn add(a: f32, b: f32) -> f32 { return a + b; }
fn sub(a: f32, b: f32) -> f32 { return a - b; }
fn mul(a: f32, b: f32) -> f32 { return f32(f64(a) * f64(b)); }

// |a - q·d|, exact: q·d has at most 48 significant bits and the difference of two values this
// close fits in 53.
fn rem(a: f32, q: f32, d: f32) -> f64 { return abs(f64(a) - f64(q) * f64(d)); }

// a / d correctly rounded to nearest even (d > 0, normal; the quotients here are far from the
// subnormals), with `rd` = 1 / d in f64. The f64 product a · rd is within a few f64 ULP of the
// quotient, so the f32 answer is its rounding or a neighbour of it: keep the one with the smallest
// exact remainder. (An f64 division costs several times a product on GPUs with slow f64.)
fn div(a: f32, d: f32, rd: f64) -> f32 {
    let q = f32(f64(a) * rd);
    if q == 0.0 { return q; }
    let b = bitcast<u32>(q);
    let lo = bitcast<f32>(b - 1u);
    let hi = bitcast<f32>(b + 1u);
    var best = q;
    var e = rem(a, q, d);
    let el = rem(a, lo, d);
    if el < e || (el == e && (bitcast<u32>(lo) & 1u) == 0u) { best = lo; e = el; }
    let eh = rem(a, hi, d);
    if eh < e || (eh == e && (bitcast<u32>(hi) & 1u) == 0u) { best = hi; }
    return best;
}

// `((x + 0.5) as i32).clamp(1, 254)`
fn code8(x: f32) -> u32 { return u32(clamp(i32(add(x, 0.5)), 1, 254)); }

fn byte(v: f32) -> u32 { return u32(round(v * 255.0)); }

// One invocation: 4 chroma samples of chroma row `cy` (8 luma columns, 2 luma rows).
@compute @workgroup_size(64, 1, 1)
fn to_yuv420(@builtin(global_invocation_id) id: vec3<u32>) {
    let gx = id.x;
    let cy = id.y;
    let ch = (prm.h + 1u) / 2u;
    if gx >= prm.groups || cy >= ch { return; }
    let rows = min(prm.h - 2u * cy, 2u);
    let ru = 1.0 / f64(tab[1024]);
    let rv = 1.0 / f64(tab[1025]);
    var yw: array<u32, 4>;
    var uw = 0u;
    var vw = 0u;
    for (var k = 0u; k < 4u; k++) {
        let cx = gx * 4u + k;
        if 2u * cx >= prm.w { break; }
        let cols = min(prm.w - 2u * cx, 2u);
        var us = 0.0;
        var vs = 0.0;
        for (var dy = 0u; dy < rows; dy++) {
            for (var dx = 0u; dx < cols; dx++) {
                let x = 2u * cx + dx;
                let p = textureLoad(src, vec2<i32>(i32(x), i32(2u * cy + dy)), 0);
                let r = byte(p.r);
                let g = byte(p.g);
                let b = byte(p.b);
                let yy = add(add(tab[256u + r], tab[512u + g]), tab[768u + b]);
                let yc = code8(add(16.0, mul(219.0, yy)));
                let sh = ((2u * k + dx) & 3u) * 8u;
                yw[dy * 2u + (2u * k + dx) / 4u] |= yc << sh;
                us = add(us, div(sub(tab[b], yy), tab[1024], ru));
                vs = add(vs, div(sub(tab[r], yy), tab[1025], rv));
            }
        }
        // `128 + 224 · s / cnt` with cnt 1, 2 or 4: the division is exact as a product
        let inv = 1.0 / f32(cols * rows);
        let uc = code8(add(128.0, mul(mul(224.0, us), inv)));
        let vc = code8(add(128.0, mul(mul(224.0, vs), inv)));
        uw |= uc << (k * 8u);
        vw |= vc << (k * 8u);
    }
    let y0 = (2u * cy * prm.py + gx * 8u) / 4u;
    outw[y0] = yw[0];
    outw[y0 + 1u] = yw[1];
    if rows == 2u {
        let y1 = y0 + prm.py / 4u;
        outw[y1] = yw[2];
        outw[y1 + 1u] = yw[3];
    }
    outw[(prm.uoff + cy * prm.pc) / 4u + gx] = uw;
    outw[(prm.voff + cy * prm.pc) / 4u + gx] = vw;
}
";

/// Plane layout of the storage buffer for a `w` x `h` picture: luma rows of `py` bytes, then the
/// two chroma planes of `ch` rows of `pc` bytes each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Layout {
    w: u32,
    h: u32,
    py: u32,
    pc: u32,
    uoff: u32,
    voff: u32,
    groups: u32,
}

impl Layout {
    fn new(w: u32, h: u32) -> Option<Self> {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let groups = cw.div_ceil(4);
        let py = groups.checked_mul(8)?;
        let pc = groups.checked_mul(4)?;
        let uoff = py.checked_mul(ch.checked_mul(2)?)?;
        let voff = uoff.checked_add(pc.checked_mul(ch)?)?;
        voff.checked_add(pc.checked_mul(ch)?)?;
        Some(Self { w, h, py, pc, uoff, voff, groups })
    }

    fn bytes(&self) -> u64 {
        u64::from(self.voff) + u64::from(self.pc) * u64::from(self.h.div_ceil(2))
    }
}

pub(crate) struct YuvStage {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    tables: wgpu::Buffer,
    params: wgpu::Buffer,
    /// Storage buffer the shader writes, and the staging buffer it is copied to, for `layout`.
    planes: Option<(Layout, wgpu::Buffer, wgpu::Buffer)>,
}

impl YuvStage {
    /// `None` without f64 in shaders.
    pub(crate) fn new(device: &wgpu::Device) -> Option<Self> {
        if !device.features().contains(wgpu::Features::SHADER_F64) {
            return None;
        }
        use wgpu::util::DeviceExt;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("export-yuv420"), source: wgpu::ShaderSource::Wgsl(YUV_WGSL.into()) });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("export-yuv420"),
            entries: &[
                entry(
                    0,
                    wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(1, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }),
                entry(2, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }),
                entry(3, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("export-yuv420"), bind_group_layouts: &[Some(&bgl)], immediate_size: 0 });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("export-yuv420"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("to_yuv420"),
            compilation_options: Default::default(),
            cache: None,
        });
        let tables = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("export-yuv420-tables"),
            contents: bytemuck::cast_slice(&tables()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("export-yuv420-params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Some(Self { pipeline, bgl, tables, params, planes: None })
    }

    /// Record the conversion of `src` (`w` x `h`, `Rgba8Unorm`) and the copy of its planes to the
    /// staging buffer.
    pub(crate) fn record(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, src: &wgpu::TextureView, w: u32, h: u32) -> Option<()> {
        let layout = Layout::new(w, h)?;
        if self.planes.as_ref().is_none_or(|(l, _, _)| *l != layout) {
            let size = layout.bytes();
            let storage = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("export-yuv420-planes"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("export-yuv420-readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.planes = Some((layout, storage, staging));
        }
        let (_, storage, staging) = self.planes.as_ref()?;
        let p = [layout.w, layout.h, layout.py, layout.pc, layout.uoff, layout.voff, layout.groups, 0];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&p));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("export-yuv420"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                wgpu::BindGroupEntry { binding: 1, resource: self.tables.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: storage.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.params.as_entire_binding() },
            ],
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("export-yuv420"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(layout.groups.div_ceil(64), h.div_ceil(2), 1);
        }
        enc.copy_buffer_to_buffer(storage, 0, staging, 0, layout.bytes());
        Some(())
    }

    /// Wait for the staging buffer and copy the planes out as tight I420 (Y, then U, then V).
    pub(crate) fn read(&self, device: &wgpu::Device, submission: wgpu::SubmissionIndex) -> Option<(u32, u32, Vec<u8>)> {
        let (l, _, staging) = self.planes.as_ref()?;
        let t = std::time::Instant::now();
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        crate::wait_submission_mapped(device, Some(submission), &rx)?;
        crate::export_renderer::timing::add_map_wait(t.elapsed());
        let t = std::time::Instant::now();
        let (w, h, py, pc) = (l.w as usize, l.h as usize, l.py as usize, l.pc as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
        {
            let data = slice.get_mapped_range().ok()?;
            for y in 0..h {
                out.extend_from_slice(data.get(y * py..y * py + w)?);
            }
            for off in [l.uoff as usize, l.voff as usize] {
                for y in 0..ch {
                    out.extend_from_slice(data.get(off + y * pc..off + y * pc + cw)?);
                }
            }
        }
        staging.unmap();
        crate::export_renderer::timing::add_convert(t.elapsed());
        Some((l.w, l.h, out))
    }
}

#[cfg(test)]
mod tests {
    use super::{Layout, YuvStage};

    fn convert(device: &wgpu::Device, queue: &wgpu::Queue, stage: &mut YuvStage, rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
        use wgpu::util::DeviceExt;
        let tex = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            rgba,
        );
        let view = tex.create_view(&Default::default());
        let mut enc = device.create_command_encoder(&Default::default());
        stage.record(device, queue, &mut enc, &view, w, h).expect("recorded");
        let sub = queue.submit([enc.finish()]);
        stage.read(device, sub).expect("read back").2
    }

    fn cpu(rgba: &[u8], w: usize, h: usize) -> Vec<u8> {
        let (mut y, mut u, mut v) = (Vec::new(), Vec::new(), Vec::new());
        filmcraft_export::rgba_to_yuv420_8(rgba, w, h, &mut y, &mut u, &mut v);
        [y, u, v].concat()
    }

    fn first_difference(a: &[u8], b: &[u8]) -> Option<(usize, u8, u8)> {
        a.iter().zip(b).enumerate().find(|(_, (x, y))| x != y).map(|(i, (x, y))| (i, *x, *y))
    }

    /// Every 8-bit colour, then odd sizes of pseudo-random pixels: the GPU codes are the CPU's.
    #[test]
    fn gpu_yuv420_matches_the_cpu_codes() {
        let Some((device, queue)) = crate::blend_tests::device() else {
            eprintln!("SKIPPED: no adapter");
            return;
        };
        let Some(mut stage) = YuvStage::new(&device) else {
            eprintln!("SKIPPED: no f64 in shaders");
            return;
        };
        let all: Vec<u8> = (0u32..1 << 24).flat_map(|c| [(c >> 16) as u8, (c >> 8) as u8, c as u8, 255]).collect();
        let (got, want) = (convert(&device, &queue, &mut stage, &all, 4096, 4096), cpu(&all, 4096, 4096));
        assert_eq!(got.len(), want.len());
        assert_eq!(first_difference(&got, &want), None, "all colours");
        let mut seed = 0x9e37_79b9_u32;
        for (w, h) in [(1, 1), (3, 5), (17, 9), (64, 33), (2880, 2160), (1921, 1081)] {
            let px: Vec<u8> = (0..w * h * 4)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    if i % 4 == 3 { 255 } else { seed as u8 }
                })
                .collect();
            let (got, want) = (convert(&device, &queue, &mut stage, &px, w as u32, h as u32), cpu(&px, w, h));
            assert_eq!(got.len(), want.len(), "{w}x{h}");
            assert_eq!(first_difference(&got, &want), None, "{w}x{h}");
        }
    }

    #[test]
    fn layout_is_word_aligned() {
        for (w, h) in [(1, 1), (2, 2), (3, 5), (17, 9), (2880, 2160), (3840, 2160)] {
            let l = Layout::new(w, h).unwrap();
            assert_eq!(l.py % 8, 0);
            assert_eq!(l.pc % 4, 0);
            assert!(l.py >= w && l.pc >= w.div_ceil(2));
            assert_eq!(l.uoff % 4, 0);
            assert_eq!(l.voff % 4, 0);
        }
    }
}
