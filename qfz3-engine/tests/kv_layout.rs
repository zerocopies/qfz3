use qfz3_engine::ggml_ffi::{self as ffi, GgmlInitParams};
use qfz3_engine::kvquant;
use std::ffi::c_void;

const N_POS: i64 = 6;
const N_VALS: i64 = 16;
const HD: i64 = 64;

struct Env {
    backend: ffi::ggml_backend_t,
    buf: ffi::ggml_backend_buffer_t,
    ctx: *mut ffi::ggml_context,
    base: usize,
    galloc: ffi::ggml_gallocr_t,
}

impl Env {
    unsafe fn new() -> Env {
        let backend = ffi::ggml_backend_cpu_init();
        assert!(!backend.is_null());
        let buf = ffi::ggml_backend_alloc_buffer(backend, 256 * 1024);
        let base = ffi::ggml_backend_buffer_get_base(buf) as usize;
        let ctx = ffi::ggml_init(GgmlInitParams {
            mem_size: 4 * 1024 * 1024,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: true,
        });
        assert!(!ctx.is_null());
        let galloc = ffi::ggml_gallocr_new(ffi::ggml_backend_cpu_buffer_type());
        assert!(!galloc.is_null());
        Env { backend, buf, ctx, base, galloc }
    }

    unsafe fn alloc(&self, tensor: *mut ffi::ggml_tensor, offset: usize, nbytes: usize) {
        ffi::ggml_backend_tensor_alloc(
            self.buf,
            tensor,
            (self.base + offset) as *mut c_void,
        );
        let zeros = vec![0u8; nbytes];
        ffi::ggml_backend_tensor_set(tensor, zeros.as_ptr() as *const c_void, 0, nbytes);
    }

    unsafe fn set_bytes(&self, tensor: *mut ffi::ggml_tensor, offset: usize, bytes: &[u8]) {
        ffi::ggml_backend_tensor_set(
            tensor,
            bytes.as_ptr() as *const c_void,
            offset,
            bytes.len(),
        );
    }

    unsafe fn get_bytes(&self, tensor: *mut ffi::ggml_tensor, nbytes: usize) -> Vec<u8> {
        let mut out = vec![0u8; nbytes];
        ffi::ggml_backend_tensor_get(
            tensor,
            out.as_mut_ptr() as *mut c_void,
            0,
            nbytes,
        );
        out
    }

    unsafe fn compute(&mut self, pre: *mut ffi::ggml_tensor, root: *mut ffi::ggml_tensor) {
        ffi::ggml_set_output(root);
        let graph = ffi::ggml_new_graph_custom(self.ctx, 512, false);
        if !pre.is_null() {
            ffi::ggml_build_forward_expand(graph, pre);
        }
        ffi::ggml_build_forward_expand(graph, root);
        assert!(ffi::ggml_gallocr_alloc_graph(self.galloc, graph));
        assert_eq!(ffi::ggml_backend_graph_compute(self.backend, graph), 0);
    }

    unsafe fn get_f32(&self, tensor: *mut ffi::ggml_tensor, n: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        ffi::ggml_backend_tensor_get(
            tensor,
            out.as_mut_ptr() as *mut c_void,
            0,
            n * 4,
        );
        out
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        unsafe {
            ffi::ggml_gallocr_free(self.galloc);
            ffi::ggml_free(self.ctx);
            ffi::ggml_backend_buffer_free(self.buf);
        }
    }
}

/// One-hot kq [N_POS, 3] that picks cache position `pick` in every column.
unsafe fn one_hot_kq(env: &Env, pick: i64) -> *mut ffi::ggml_tensor {
    let ne = [N_POS, 3i64, 1i64, 1i64];
    let kq = ffi::ggml_new_tensor(env.ctx, ffi::GGML_TYPE_F32, 3, ne.as_ptr());
    let nbytes = (N_POS * 3 * 4) as usize;
    env.alloc(kq, 8192, nbytes);
    let mut data = vec![0.0f32; (N_POS * 3) as usize];
    for t in 0..3 {
        data[(t * N_POS + pick) as usize] = 1.0;
    }
    env.set_bytes(kq, 0, std::slice::from_raw_parts(
        data.as_ptr() as *const u8,
        nbytes,
    ));
    kq
}

#[test]
fn decode_v_view_position_major_f32() {
    unsafe {
        let mut env = Env::new();
        let v_cache = ffi::ggml_new_tensor_2d(env.ctx, ffi::GGML_TYPE_F32, N_POS, N_VALS);
        let nbytes = (N_POS * N_VALS * 4) as usize;
        env.alloc(v_cache, 0, nbytes);
        let mut data = vec![0.0f32; nbytes / 4];
        for v in 0..N_VALS {
            for p in 0..N_POS {
                data[(v * N_POS + p) as usize] = (v * 10 + p) as f32;
            }
        }
        env.set_bytes(v_cache, 0, std::slice::from_raw_parts(
            data.as_ptr() as *const u8,
            nbytes,
        ));

        let v_perm = ffi::ggml_view_3d(
            env.ctx,
            v_cache,
            N_POS,
            N_VALS,
            1,
            (N_POS as usize) * 4,
            (N_POS * N_VALS) as usize * 4,
            0,
        );
        let kq = one_hot_kq(&env, 2);
        let av = ffi::ggml_mul_mat(env.ctx, v_perm, kq);
        env.compute(std::ptr::null_mut(), av);

        let out = env.get_f32(av, (N_VALS * 3) as usize);
        for t in 0..3 {
            for d in 0..N_VALS {
                let got = out[(t * N_VALS + d) as usize];
                assert_eq!(
                    got,
                    d as f32 * 10.0 + 2.0,
                    "position-major V view must produce V[value d, position 2]"
                );
            }
        }
    }
}

#[test]
fn decode_v_view_position_major_f16() {
    unsafe {
        let mut env = Env::new();
        let v_cache = ffi::ggml_new_tensor_2d(env.ctx, 1, N_POS, N_VALS);
        let nbytes = (N_POS * N_VALS * 2) as usize;
        env.alloc(v_cache, 0, nbytes);
        let mut bytes = vec![0u8; nbytes];
        for v in 0..N_VALS {
            for p in 0..N_POS {
                let h = kvquant::f32_to_f16((v * 10 + p) as f32);
                let off = ((v * N_POS + p) * 2) as usize;
                bytes[off..off + 2].copy_from_slice(&h.to_le_bytes());
            }
        }
        env.set_bytes(v_cache, 0, &bytes);

        let v_perm = ffi::ggml_view_3d(
            env.ctx,
            v_cache,
            N_POS,
            N_VALS,
            1,
            (N_POS as usize) * 2,
            (N_POS * N_VALS) as usize * 2,
            0,
        );
        let kq = one_hot_kq(&env, 2);
        let av = ffi::ggml_mul_mat(env.ctx, v_perm, kq);
        env.compute(std::ptr::null_mut(), av);

        let out = env.get_f32(av, (N_VALS * 3) as usize);
        for t in 0..3 {
            for d in 0..N_VALS {
                let got = out[(t * N_VALS + d) as usize];
                assert!((got - (d * 10 + 2) as f32).abs() < 1e-3,
                    "f16 V view: out[{d}] = {got}");
            }
        }
    }
}

#[test]
fn prefill_v_write_cpy_f16_roundtrip() {
    unsafe {
        let mut env = Env::new();
        let v_cache = ffi::ggml_new_tensor_2d(env.ctx, 1, N_POS, N_VALS);
        let nbytes = (N_POS * N_VALS * 2) as usize;
        env.alloc(v_cache, 0, nbytes);

        let v_flat = ffi::ggml_new_tensor_2d(env.ctx, ffi::GGML_TYPE_F32, N_VALS, 1);
        env.alloc(v_flat, 4096, (N_VALS * 4) as usize);
        let mut vals = vec![0.0f32; N_VALS as usize];
        for v in 0..N_VALS {
            vals[v as usize] = (v * 10 + 2) as f32;
        }
        env.set_bytes(v_flat, 0, std::slice::from_raw_parts(
            vals.as_ptr() as *const u8,
            (N_VALS * 4) as usize,
        ));

        let v_elem = 2usize;
        let v_pos_stride = v_elem * N_POS as usize;
        let v_write = ffi::ggml_view_2d(
            env.ctx,
            v_cache,
            1,
            N_VALS,
            v_pos_stride,
            2 * v_elem,
        );
        let v_cpy = ffi::ggml_cpy(env.ctx, ffi::ggml_transpose(env.ctx, v_flat), v_write);

        let v_perm = ffi::ggml_view_3d(
            env.ctx,
            v_cache,
            N_POS,
            N_VALS,
            1,
            v_pos_stride,
            v_pos_stride * N_VALS as usize,
            0,
        );
        let kq = one_hot_kq(&env, 2);
        let av = ffi::ggml_mul_mat(env.ctx, v_perm, kq);
        env.compute(v_cpy, av);

        let out = env.get_f32(av, (N_VALS * 3) as usize);
        for t in 0..3 {
            for d in 0..N_VALS {
                let got = out[(t * N_VALS + d) as usize];
                assert!((got - (d * 10 + 2) as f32).abs() < 1e-3,
                    "cpy->f16 write then read: out[{d}] = {got}");
            }
        }

        let raw = env.get_bytes(v_cache, nbytes);
        for v in 0..N_VALS {
            let off = 2 * v_elem + v as usize * v_pos_stride;
            let h = u16::from_le_bytes([raw[off], raw[off + 1]]);
            assert_eq!(h, kvquant::f32_to_f16((v * 10 + 2) as f32),
                "f16 byte at value {v} must match the Rust RNE converter");
        }
    }
}

fn dequant_q8_0_at(bytes: &[u8], idx: usize) -> f32 {
    let block = idx / 32;
    let within = idx % 32;
    let base = block * kvquant::Q8_0_BLOCK_BYTES;
    let d = kvquant::f16_to_f32(u16::from_le_bytes([bytes[base], bytes[base + 1]]));
    let q = i8::from_le_bytes([bytes[base + 2 + within]]);
    q as f32 * d
}

fn dequant_q4_0_at(bytes: &[u8], idx: usize) -> f32 {
    let block = idx / 32;
    let within = idx % 32;
    let base = block * kvquant::Q4_0_BLOCK_BYTES;
    let d = kvquant::f16_to_f32(u16::from_le_bytes([bytes[base], bytes[base + 1]]));
    let byte = bytes[base + 2 + (within & 15)];
    let xi = if within < 16 { byte & 0x0F } else { byte >> 4 };
    (xi as i32 - 8) as f32 * d
}

fn k_roundtrip(k_dtype: i32, quantize: fn(&[f32], &mut [u8]), dequant_at: fn(&[u8], usize) -> f32, row_bytes: usize) {
    unsafe {
        let mut env = Env::new();
        let k_cache = ffi::ggml_new_tensor_2d(env.ctx, k_dtype, HD, N_POS);
        let total = N_POS as usize * row_bytes;
        env.alloc(k_cache, 0, total);

        let mut refs = vec![0.0f32; (N_POS * HD) as usize];
        for p in 0..N_POS as usize {
            let x: Vec<f32> = (0..HD)
                .map(|v| ((v as f32) * 0.37 - 8.0) * (1.0 + 0.21 * p as f32))
                .collect();
            let mut packed = vec![0u8; row_bytes];
            quantize(&x, &mut packed);
            env.set_bytes(k_cache, p * row_bytes, &packed);
            for v in 0..HD as usize {
                refs[p * HD as usize + v] = dequant_at(&packed, v);
            }
        }

        let k_perm = ffi::ggml_view_3d(
            env.ctx,
            k_cache,
            HD,
            N_POS,
            1,
            row_bytes,
            row_bytes,
            0,
        );
        let q_ne = [HD, 3i64, 1i64, 1i64];
        let q = ffi::ggml_new_tensor(env.ctx, ffi::GGML_TYPE_F32, 3, q_ne.as_ptr());
        env.alloc(q, 8192, (HD * 3 * 4) as usize);
        let mut qd = vec![0.0f32; (HD * 3) as usize];
        for t in 0..3 {
            qd[(t * HD + 2) as usize] = 1.0;
        }
        env.set_bytes(q, 0, std::slice::from_raw_parts(
            qd.as_ptr() as *const u8,
            (HD * 3 * 4) as usize,
        ));
        let kq = ffi::ggml_mul_mat(env.ctx, k_perm, q);
        env.compute(std::ptr::null_mut(), kq);

        let out = env.get_f32(kq, (N_POS * 3) as usize);
        for p in 0..N_POS as usize {
            for t in 0..3 {
                let got = out[(t * N_POS as usize) + p];
                let want = refs[p * HD as usize + 2];
                assert!((got - want).abs() < 1e-2,
                    "k_dtype {k_dtype}: out[p={p}] = {got}, dequant ref = {want}");
            }
        }
    }
}

#[test]
fn q8_0_k_write_read_roundtrip() {
    k_roundtrip(
        8,
        kvquant::quantize_row_q8_0,
        dequant_q8_0_at,
        kvquant::row_bytes(8, HD as usize),
    );
}

#[test]
fn q4_0_k_write_read_roundtrip() {
    k_roundtrip(
        2,
        kvquant::quantize_row_q4_0,
        dequant_q4_0_at,
        kvquant::row_bytes(2, HD as usize),
    );
}
