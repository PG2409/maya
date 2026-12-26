//! Measurement for "run RAM experts on the processor": one expert the size of the 30B's (hidden 2048, inner 768,
//! W1 and W3 as Q4_K, W2 as Q6_K, about 3 MB), 200 times each way, median in µs.
//! `SRI_MATVEC_THREADS=6 SRI_MATVEC_CORES=0,2,4,6,8,10,12,14 cargo test --release --test expert_cpu_vs_card -- --ignored --nocapture`
use sri::gpu_runtime::{FusedSwigluArgs, TefqGpuRuntime};
use sri::quant::{f32_to_f16, matvec_q4_k_cpu, matvec_q6_k_cpu};
use std::time::Instant;

const HIDDEN: usize = 2048;
const INNER: usize = 768;

fn random_blocks(blocks: usize, size: usize, scales_at: &[usize], seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut bytes = Vec::with_capacity(blocks * size);
    for _ in 0..blocks {
        let start = bytes.len();
        for _ in 0..size {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            bytes.push((state >> 40) as u8);
        }
        for at in scales_at {
            bytes[start + at..start + at + 2].copy_from_slice(&f32_to_f16(0.01).to_le_bytes());
        }
    }
    bytes
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[test]
#[ignore = "measurement: needs the graphics card and a quiet computer"]
fn live_warm_expert_processor_or_card() {
    let rt = TefqGpuRuntime::new().expect("graphics card");
    let w1 = random_blocks(INNER * HIDDEN / 256, 144, &[0, 2], 1);
    let w3 = random_blocks(INNER * HIDDEN / 256, 144, &[0, 2], 2);
    let w2 = random_blocks(HIDDEN * INNER / 256, 210, &[208], 3);
    let mut pack = [w1.clone(), w3.clone(), w2.clone()].concat();
    let (o3, o2) = (w1.len(), w1.len() + w3.len());
    let x: Vec<f32> = (0..HIDDEN).map(|i| ((i * 31 % 17) as f32 - 8.0) / 8.0).collect();
    let d_in = rt.upload_f32(&x).expect("upload");
    let (mut accum, mut inter) = (rt.alloc_f32(HIDDEN).expect("alloc"), rt.alloc_f32(INNER).expect("alloc"));
    let mut stage = rt.upload_u8(&pack).expect("upload");
    if let Some(id) = std::env::var("SRI_MATVEC_CORES").ok().and_then(|v| v.split(',').next().and_then(|c| c.trim().parse().ok())) {
        core_affinity::set_for_current(core_affinity::CoreId { id });
    }
    let (mut card, mut cpu) = (Vec::new(), Vec::new());
    for round in 0..220 {
        // (a) copy the 3 MB expert to the card and run it there, and wait for the result.
        let t = Instant::now();
        rt.upload_u8_into(&pack, &mut stage).expect("copy");
        rt.fused_swiglu_into_accum(
            FusedSwigluArgs { w1_weights: stage.slice(0..w1.len()), w3_weights: stage.slice(o3..o3 + w3.len()), w2_weights: stage.slice(o2..o2 + w2.len()), input: &d_in, hidden_dim: HIDDEN, inter_dim: INNER, w2_is_q6k: true },
            &mut accum,
            &mut inter,
            0.5,
        )
        .expect("run on the card");
        let on_card = rt.download_f32(&accum).expect("download");
        let a = t.elapsed().as_secs_f64() * 1e6;
        // (b) run it on the processor and send its 8 KB result to the card.
        let t = Instant::now();
        let mut gate = matvec_q4_k_cpu(&pack[..w1.len()], &x, INNER, HIDDEN);
        let up = matvec_q4_k_cpu(&pack[o3..o3 + w3.len()], &x, INNER, HIDDEN);
        for (g, u) in gate.iter_mut().zip(&up) {
            *g = *g / (1.0 + (-*g).exp()) * *u;
        }
        let out = matvec_q6_k_cpu(&pack[o2..o2 + w2.len()], &gate, HIDDEN, INNER);
        let _sent = rt.upload_f32(&out).expect("send result");
        let b = t.elapsed().as_secs_f64() * 1e6;
        if round >= 20 {
            card.push(a);
            cpu.push(b);
        }
        if round == 0 {
            let worst = on_card.iter().zip(&out).map(|(g, c)| (g - 0.5 * c).abs() / (0.5 * c.abs()).max(1e-3)).fold(0.0f32, f32::max);
            println!("card and processor agree: {} (worst relative gap {worst:.2e})", worst < 1e-2);
        }
        pack[0] = pack[0].wrapping_add(0); // the same bytes each round
    }
    let (a, b) = (median(card), median(cpu));
    println!("threads {:?} cores {:?}: copy to the card and run: {a:.0} us; run on the processor: {b:.0} us; ratio {:.2}", std::env::var("SRI_MATVEC_THREADS").ok(), std::env::var("SRI_MATVEC_CORES").ok(), b / a);
}
