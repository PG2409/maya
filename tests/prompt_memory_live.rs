//! Measurement for "keep the memory of the fixed opening words": the time to the first word of a fresh start, with and
//! without `prompt_memory.bin`, on the real 30B pack. Run with
//! `SRI_PM_MODEL=C:/onep/models/qwen3_30b_tefq cargo test --release --test prompt_memory_live -- --ignored --nocapture`
use sri::server::{format_chat_prompt, OpenAiChatMessage};
use sri::tefq_engine::{TefqGenerateConfig, TefqLoadOptions, TefqMoeEngine};
use std::time::Instant;

fn first_word_secs(dir: &str, system: &str) -> (f64, usize, Vec<u32>) {
    let mut engine = TefqMoeEngine::load(dir, TefqLoadOptions::default()).expect("load");
    let msgs = [
        OpenAiChatMessage { role: "system".into(), content: system.into() },
        OpenAiChatMessage { role: "user".into(), content: "Say hello in five words.".into() },
    ];
    let prompt = format_chat_prompt(&msgs, &engine.manifest.model_type);
    let cfg = TefqGenerateConfig { max_tokens: 6, greedy: true, temperature: 0.0, seed: 1 };
    let began = Instant::now();
    let mut first = None;
    let mut on_text = |t: &str| {
        if !t.is_empty() && first.is_none() {
            first = Some(began.elapsed().as_secs_f64());
        }
        true
    };
    let out = engine.generate_streaming(&prompt, &cfg, Some(&mut on_text)).expect("generate");
    (first.expect("some text"), out.telemetry.reused_tokens as usize, out.tokens)
}

#[test]
#[ignore]
fn live_first_word_with_and_without_the_prompt_memory() {
    let dir = std::env::var("SRI_PM_MODEL").unwrap_or_else(|_| "C:/onep/models/qwen3_30b_tefq".into());
    let identity = "You are Maya, a private assistant running as a local language model on the user's own laptop. Answer clearly, concisely, and directly using the conversation, any file provided, and any screen text or screenshot provided. Never tell the user to repeat a prompt back to you. Never pretend or claim that you opened an app, saved a file, searched the browser, drafted an email, or sent a message unless this conversation explicitly shows the completed action result. If the user asks for both an explanation and an action, give the helpful answer first, then state in one short sentence what still needs to be done as a separate action. If you are asked about a file, page, or fact you were not given, or you are not sure, say so in one sentence instead of guessing. Never invent what a document says. Finish every answer: a short complete answer is better than a long unfinished one.";
    sri::kv_file::set_identity(identity);
    let file = std::path::Path::new(&dir).join(sri::kv_file::FILE_NAME);
    let (mut without, mut with) = (Vec::new(), Vec::new());
    let mut same = true;
    for _ in 0..3 {
        let _ = std::fs::remove_file(&file);
        let (a, reused_a, tokens_a) = first_word_secs(&dir, identity);
        assert_eq!(reused_a, 0);
        assert!(file.is_file(), "the first start writes the memory");
        let (b, reused_b, tokens_b) = first_word_secs(&dir, identity);
        assert!(reused_b > 100, "the second start reads it: {reused_b}");
        same &= tokens_a == tokens_b;
        without.push(a);
        with.push(b);
    }
    let _ = std::fs::remove_file(&file);
    let med = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!("first word, fresh start: without the file {:.2} s {:?}, with it {:.2} s {:?}, same tokens: {same}", med(without.clone()), without, med(with.clone()), with);
    assert!(same);
}
