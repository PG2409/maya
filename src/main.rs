use sri::adaptive::{select_cascade_pair, KompactRouter};
use sri::semantic::{elapsed_us, CpuEncoder, Encoding, LearnedGate, MemoryIndex};
use sri::{
    cascade, gpu_state, hybrid_solve, installed_models, load_config, resident_models, solve, GpuState, SriInput,
    MoERoutePlan, ModelProfile, RouterConfig,
};
use std::collections::HashSet;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn parse_shard_arg(raw_args: &[String]) -> Option<&str> {
    for (idx, arg) in raw_args.iter().enumerate() {
        if let Some(val) = arg.strip_prefix("--shard=") {
            if !val.is_empty() {
                return Some(val);
            }
        } else if arg == "--shard" {
            if let Some(val) = raw_args.get(idx + 1) {
                if !val.starts_with("--") {
                    return Some(val.as_str());
                }
            }
        }
    }
    raw_args.iter().find(|a| !a.starts_with("--")).map(|s| s.as_str())
}

struct App {
    config: RouterConfig,
    encoder: CpuEncoder,
    memory: MemoryIndex,
    gate: LearnedGate,
    gate_path: PathBuf,
    router: KompactRouter,
    next_id: u64,
}

fn workspace_path(raw: &str) -> Result<PathBuf, String> {
    use std::path::Component;
    let root = std::env::current_dir()
        .map_err(|e| e.to_string())?
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let path = PathBuf::from(raw);
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err("paths containing '..' are outside the project scope".into());
    }
    let path = if path.is_absolute() {
        path
    } else {
        root.join(path)
    };
    let resolved = if path.exists() {
        path.canonicalize().map_err(|e| e.to_string())?
    } else {
        let parent = path.parent().ok_or("path has no parent")?;
        let parent = if parent.exists() {
            parent.canonicalize().map_err(|e| e.to_string())?
        } else {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            parent.canonicalize().map_err(|e| e.to_string())?
        };
        parent.join(path.file_name().ok_or("path has no filename")?)
    };
    if !resolved.starts_with(&root) {
        return Err(format!(
            "path is outside project root: {}",
            resolved.display()
        ));
    }
    Ok(resolved)
}

impl App {
    fn new() -> Result<Self, String> {
        let config_raw = std::env::var("SRI_CONFIG")
            .or_else(|_| std::env::var("JEV_CONFIG"))
            .unwrap_or_else(|_| {
                if Path::new("sri.json").exists() || !Path::new("jev.json").exists() {
                    "sri.json".into()
                } else {
                    "jev.json".into()
                }
            });
        let config_path = workspace_path(&config_raw)?;
        let memory_raw = std::env::var("SRI_MEMORY")
            .or_else(|_| std::env::var("JEV_MEMORY"))
            .unwrap_or_else(|_| {
                if Path::new("sri-memory.json").exists() || !Path::new("jev-memory.json").exists() {
                    "sri-memory.json".into()
                } else {
                    "jev-memory.json".into()
                }
            });
        let memory_path = workspace_path(&memory_raw)?;
        let gate_raw = std::env::var("SRI_GATE")
            .or_else(|_| std::env::var("JEV_GATE"))
            .unwrap_or_else(|_| {
                if Path::new("sri-gate.json").exists() || !Path::new("jev-gate.json").exists() {
                    "sri-gate.json".into()
                } else {
                    "jev-gate.json".into()
                }
            });
        let gate_path = workspace_path(&gate_raw)?;
        let config = load_config(&config_path)?;
        let encoder = CpuEncoder {
            endpoint: config.ollama.clone(),
            model: config.encoder_model.clone(),
        };
        let memory = MemoryIndex::load(&memory_path, &config.encoder_model)?;
        let gate = LearnedGate::load(&gate_path, &config.encoder_model)?;
        let router = KompactRouter::start(32)?;
        Ok(Self {
            config,
            encoder,
            memory,
            gate,
            gate_path,
            router,
            next_id: 1,
        })
    }

    fn prompt(&mut self, text: String) -> SriInput {
        let id = self.next_id;
        self.next_id += 1;
        SriInput::Prompt { id, text }
    }

    fn activity(&mut self, event_type: String, text: String) -> SriInput {
        let id = self.next_id;
        self.next_id += 1;
        SriInput::Activity {
            id,
            event_type,
            text,
        }
    }

    fn plan(&self, input: SriInput) -> Result<MoERoutePlan, String> {
        let encoding = self.encoder.encode(&input.text())?;
        let started = Instant::now();
        let memory_context = self.memory.search(&encoding.vector, 3)?;
        let memory_search_us = elapsed_us(started.elapsed());
        self.router.route(
            input,
            installed_models(&self.config)?,
            resident_models(&self.config)?,
            gpu_state(),
            encoding,
            memory_context,
            memory_search_us,
            self.gate.clone(),
            self.config.clone(),
        )
    }

    fn cascade_route(&mut self, text: String) -> Result<String, String> {
        let input = self.prompt(text);
        let encoding = self.encoder.encode(&input.text())?;
        let memory_context = self.memory.search(&encoding.vector, 3)?;
        let models = installed_models(&self.config)?;
        let resident = resident_models(&self.config)?;
        let gpu = gpu_state();
        let (arch, draft) = select_cascade_pair(
            &models,
            &resident,
            &gpu,
            &self.gate,
            &encoding.vector,
            &self.config,
        )?;
        let result = cascade(
            &input,
            &self.config,
            &arch.name,
            &draft.name,
            &memory_context,
        )?;
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())
    }

    fn hybrid_solve_route(&mut self, text: String) -> Result<String, String> {
        let input = self.prompt(text);
        let encoding = self.encoder.encode(&input.text())?;
        let memory_context = self.memory.search(&encoding.vector, 3)?;
        let models = installed_models(&self.config)?;
        let resident = resident_models(&self.config)?;
        let gpu = gpu_state();
        let (arch, draft) = select_cascade_pair(
            &models,
            &resident,
            &gpu,
            &self.gate,
            &encoding.vector,
            &self.config,
        )?;
        let result = hybrid_solve(
            &input,
            &self.config,
            &arch.name,
            &draft.name,
            &memory_context,
        )?;
        serde_json::to_string_pretty(&result).map_err(|e| e.to_string())
    }

    fn remember(&mut self, text: String) -> Result<String, String> {
        let encoding = self.encoder.encode(&text)?;
        self.memory.add(text, encoding.vector)?;
        Ok(format!(
            "Memory entries: {} (CPU encoding: {} us)",
            self.memory.len(),
            encoding.wall_us
        ))
    }

    fn teach(&mut self, model: &str, text: &str) -> Result<String, String> {
        let models: Vec<String> = installed_models(&self.config)?
            .into_iter()
            .filter(|m| m.name != self.config.encoder_model && !m.name.contains("embed"))
            .map(|m| m.name)
            .collect();
        let encoding = self.encoder.encode(text)?;
        self.gate.train(model, &models, &encoding.vector, 0.5)?;
        self.gate.save(&self.gate_path)?;
        Ok(format!(
            "Gate trained on {} examples (CPU encoding: {} us)",
            self.gate.training_examples, encoding.wall_us
        ))
    }

    fn process(&mut self, line: &str) -> Result<String, String> {
        if line == "/models" {
            return serde_json::to_string_pretty(&installed_models(&self.config)?)
                .map_err(|e| e.to_string());
        }
        if let Some(text) = line.strip_prefix("/remember ") {
            return self.remember(text.into());
        }
        if let Some(rest) = line.strip_prefix("/teach ") {
            let (model, text) = rest
                .split_once(' ')
                .ok_or("Use /teach <installed_model> <example prompt>")?;
            return self.teach(model, text);
        }
        if let Some(text) = line.strip_prefix("/cascade ") {
            return self.cascade_route(text.into());
        }
        if let Some(text) = line.strip_prefix("/hybrid-solve ") {
            return self.hybrid_solve_route(text.into());
        }
        let route_only = line.starts_with("/route ");
        let input = if let Some(rest) = line.strip_prefix("/activity ") {
            let (event_type, text) = rest
                .split_once(' ')
                .ok_or("Use /activity <type> <description>")?;
            self.activity(event_type.into(), text.into())
        } else {
            self.prompt(line.strip_prefix("/route ").unwrap_or(line).into())
        };
        let plan = self.plan(input.clone())?;
        if route_only {
            serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())
        } else {
            let result = solve(&input, plan, &self.config)?;
            for answer in &result.answers {
                self.gate.observe_latency(&answer.model, answer.latency_ms);
            }
            self.gate.save(&self.gate_path)?;
            serde_json::to_string_pretty(&result).map_err(|e| e.to_string())
        }
    }
}

fn bench_local(iterations: usize) -> Result<String, String> {
    if !(1..=10000).contains(&iterations) {
        return Err("benchmark iterations must be 1..10000".into());
    }
    let router = KompactRouter::start(32)?;
    let input = SriInput::Prompt {
        id: 1,
        text: "local worker benchmark".into(),
    };
    let models = vec![
        ModelProfile {
            name: "model-a".into(),
            size_bytes: 1024,
        },
        ModelProfile {
            name: "model-b".into(),
            size_bytes: 2048,
        },
    ];
    let encoding = Encoding {
        vector: vec![1.0, 0.0, 0.0, 0.0],
        wall_us: 0,
        model_ns: 0,
    };
    let mut gate = LearnedGate::default();
    gate.train(
        "model-b",
        &["model-a".into(), "model-b".into()],
        &encoding.vector,
        0.5,
    )?;
    let mut gate_us = Vec::with_capacity(iterations);
    let mut queue_us = Vec::with_capacity(iterations);
    let mut pinned = false;
    for _ in 0..iterations {
        let plan = router.route(
            input.clone(),
            models.clone(),
            HashSet::new(),
            GpuState::default(),
            encoding.clone(),
            vec![],
            0,
            gate.clone(),
            RouterConfig::default(),
        )?;
        gate_us.push(plan.timing.gate_us);
        queue_us.push(plan.timing.queue_us);
        pinned = plan.timing.affinity_pinned;
    }
    gate_us.sort_unstable();
    queue_us.sort_unstable();
    Ok(serde_json::json!({
        "iterations": iterations,
        "gate_p50_us": gate_us[iterations/2],
        "gate_p95_us": gate_us[(iterations*95/100).min(iterations-1)],
        "queue_p50_us": queue_us[iterations/2],
        "affinity_pinned": pinned
    })
    .to_string())
}

fn parse_byte_size(s: &str) -> Result<usize, String> {
    let s = s.trim();
    let lower = s.to_ascii_lowercase();
    let (num_str, mult): (&str, f64) = if lower.ends_with("gb") || lower.ends_with('g') {
        (s.trim_end_matches(|c: char| c.is_alphabetic()), (1024u64 * 1024 * 1024) as f64)
    } else if lower.ends_with("mb") || lower.ends_with('m') {
        (s.trim_end_matches(|c: char| c.is_alphabetic()), (1024u64 * 1024) as f64)
    } else if lower.ends_with("kb") || lower.ends_with('k') {
        (s.trim_end_matches(|c: char| c.is_alphabetic()), 1024.0)
    } else {
        (s, 1.0)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .map_err(|e| format!("invalid byte size '{s}': {e}"))?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!("invalid negative/non-finite byte size '{s}'"));
    }
    Ok((val * mult).round() as usize)
}

fn run() -> Result<(), String> {
    let mut raw_args = std::env::args().skip(1).collect::<Vec<_>>();
    let command = if raw_args.is_empty() {
        "interactive".to_string()
    } else {
        raw_args.remove(0)
    };

    if command == "doctor" {
        if raw_args.iter().any(|a| a == "--phase0") {
            let shard = parse_shard_arg(&raw_args);
            return sri::doctor::run_phase0_cli(shard);
        }
        return sri::doctor::run_doctor_cli();
    }

    if command == "phase0" {
        let shard = parse_shard_arg(&raw_args);
        return sri::doctor::run_phase0_cli(shard);
    }

    if command == "inspect" {
        let target = raw_args
            .first()
            .filter(|s| !s.starts_with("--"))
            .cloned()
            .unwrap_or_else(|| "mistralai/Mixtral-8x7B-v0.1".to_string());
        return sri::inspect::run_inspect_cli(&target);
    }

    if command == "can-run" || command == "plan" {
        let target = raw_args
            .first()
            .filter(|s| !s.starts_with("--"))
            .cloned()
            .unwrap_or_else(|| "mistralai/Mixtral-8x7B-v0.1".to_string());

        let mut vram_opt = None;
        let mut ram_opt = None;
        let mut vram_cap_mb = None;
        let mut ram_cap_mb = None;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--vram" && i + 1 < raw_args.len() {
                vram_opt = Some(parse_byte_size(&raw_args[i + 1])?);
                i += 2;
            } else if raw_args[i] == "--ram" && i + 1 < raw_args.len() {
                ram_opt = Some(parse_byte_size(&raw_args[i + 1])?);
                i += 2;
            } else if raw_args[i] == "--vram-cap-mb" && i + 1 < raw_args.len() {
                let mb = raw_args[i + 1].parse::<usize>().map_err(|e| format!("invalid --vram-cap-mb: {e}"))?;
                vram_cap_mb = Some(mb);
                i += 2;
            } else if raw_args[i] == "--ram-cap-mb" && i + 1 < raw_args.len() {
                let mb = raw_args[i + 1].parse::<usize>().map_err(|e| format!("invalid --ram-cap-mb: {e}"))?;
                ram_cap_mb = Some(mb);
                i += 2;
            } else {
                i += 1;
            }
        }

        if command == "can-run" {
            return sri::budget::run_can_run_cli(&target, vram_opt, ram_opt, vram_cap_mb, ram_cap_mb);
        } else {
            return sri::budget::run_plan_cli(&target, vram_opt, ram_opt, vram_cap_mb, ram_cap_mb);
        }
    }

    if command == "bench" {
        let mut model_dir_opt: Option<String> = None;
        let mut vram_cap_mb: Option<usize> = None;
        let mut ram_cap_mb: Option<usize> = None;
        let mut num_tokens = 32;
        let mut seed = 42u64;

        let mut i = 0;
        while i < raw_args.len() {
            if (raw_args[i] == "--model" || raw_args[i] == "-m") && i + 1 < raw_args.len() {
                model_dir_opt = Some(raw_args[i + 1].clone());
                i += 2;
            } else if raw_args[i] == "--vram-cap-mb" && i + 1 < raw_args.len() {
                vram_cap_mb = Some(
                    raw_args[i + 1]
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --vram-cap-mb: {e}"))?,
                );
                i += 2;
            } else if raw_args[i] == "--ram-cap-mb" && i + 1 < raw_args.len() {
                ram_cap_mb = Some(
                    raw_args[i + 1]
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --ram-cap-mb: {e}"))?,
                );
                i += 2;
            } else if (raw_args[i] == "--tokens" || raw_args[i] == "--max-tokens")
                && i + 1 < raw_args.len()
            {
                if let Ok(toks) = raw_args[i + 1].parse::<usize>() {
                    num_tokens = toks;
                }
                i += 2;
            } else if raw_args[i] == "--seed" && i + 1 < raw_args.len() {
                if let Ok(s) = raw_args[i + 1].parse::<u64>() {
                    seed = s;
                }
                i += 2;
            } else {
                i += 1;
            }
        }

        let candidate_dir = model_dir_opt
            .as_deref()
            .or_else(|| raw_args.first().filter(|s| !s.starts_with("--")).map(String::as_str));
        if let Some(dir) = candidate_dir {
            if sri::tefq_engine::TefqMoeEngine::is_tefq_pack_dir(dir) {
                let mut engine = sri::tefq_engine::TefqMoeEngine::load(
                    dir,
                    sri::tefq_engine::TefqLoadOptions {
                        vram_cap_mb,
                        ram_cap_mb,
                        force_cpu: false,
                    },
                )?;
                let res = engine.generate(
                    "def fibonacci(n):",
                    &sri::tefq_engine::TefqGenerateConfig {
                        max_tokens: num_tokens,
                        greedy: true,
                        temperature: 0.0,
                        seed,
                    },
                )?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res.telemetry).map_err(|e| e.to_string())?
                );
                return Ok(());
            }
        }

        return Err("Usage: sri bench --model <.tefq pack folder> [--tokens N] [--seed N] [--vram-cap-mb MB] [--ram-cap-mb MB]".into());
    }

    if command == "bench-local" {
        let iterations = raw_args
            .first()
            .map(|s| s.as_str())
            .unwrap_or("100")
            .parse()
            .map_err(|e| format!("invalid benchmark count: {e}"))?;
        println!("{}", bench_local(iterations)?);
        return Ok(());
    }

    if command == "shree" {
        let mut model_opt: Option<std::path::PathBuf> = None;
        let mut concepts: Vec<String> =
            vec!["calm".into(), "care".into(), "joy".into(), "vigilance".into()];
        let mut opts = sri::maya::shree::ShreeOptions::default();
        let mut out_opt: Option<std::path::PathBuf> = None;
        let mut report_opt: Option<std::path::PathBuf> = None;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--model" && i + 1 < raw_args.len() {
                model_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--concepts" && i + 1 < raw_args.len() {
                concepts = raw_args[i + 1]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            } else if raw_args[i] == "--out" && i + 1 < raw_args.len() {
                out_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--report" && i + 1 < raw_args.len() {
                report_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--no-synth" {
                opts.synth = false;
                i += 1;
            } else if raw_args[i] == "--no-judge" {
                opts.judge = false;
                i += 1;
            } else if raw_args[i] == "--no-denoise" {
                opts.denoise = false;
                i += 1;
            } else if raw_args[i] == "--no-clamp" {
                opts.clamp = false;
                i += 1;
            } else {
                i += 1;
            }
        }
        let model_dir = model_opt.ok_or_else(|| {
            "Usage: sri shree --model <dir> [--concepts calm,care,joy,vigilance] [--out <dir>/shree_profile.json] [--report docs/shree_report.md] [--no-synth] [--no-judge] [--no-denoise] [--no-clamp]".to_string()
        })?;
        let out = out_opt.unwrap_or_else(|| model_dir.join("shree_profile.json"));
        let mut engine = sri::tefq_engine::TefqMoeEngine::load(
            &model_dir,
            sri::tefq_engine::TefqLoadOptions::default(),
        )?;
        let model_id = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tefq-model")
            .to_string();
        let model_type = engine.manifest.model_type.clone();
        let bank = sri::maya::shree::builtin_bank()?;
        let started = std::time::Instant::now();
        let profile = sri::maya::shree::build_profile(
            &mut engine,
            &model_id,
            &model_type,
            &bank,
            &concepts,
            opts,
            &mut |line: &str| println!("{line}"),
        )?;
        let json = serde_json::to_string_pretty(&profile).map_err(|e| e.to_string())?;
        std::fs::write(&out, json).map_err(|e| format!("Failed to write {}: {e}", out.display()))?;
        let mut report = sri::maya::shree::profile_report(&profile);
        report.push_str("\n## Behaviour demo (verified vectors at ±max_safe_strength, greedy)\n\n");
        for prompt in [
            "My manager just moved the deadline to tomorrow morning. What should I do?",
            "Review this plan: we deploy the database migration on Friday evening with no backup.",
        ] {
            report.push_str(&sri::maya::shree::feel(&mut engine, &profile, None, prompt, 60, false)?);
        }
        if let Some(rp) = &report_opt {
            std::fs::write(rp, &report).map_err(|e| format!("Failed to write {}: {e}", rp.display()))?;
        }
        println!("\n{report}");
        println!(
            "Shree profile written to {} ({:.0} s)",
            out.display(),
            started.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    if command == "feel" {
        let mut model_opt: Option<std::path::PathBuf> = None;
        let mut shree_opt: Option<std::path::PathBuf> = None;
        let mut prompt_opt: Option<String> = None;
        let mut concept_opt: Option<String> = None;
        let mut tokens = 60usize;
        let mut force = false;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--model" && i + 1 < raw_args.len() {
                model_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--shree" && i + 1 < raw_args.len() {
                shree_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--prompt" && i + 1 < raw_args.len() {
                prompt_opt = Some(raw_args[i + 1].clone());
                i += 2;
            } else if raw_args[i] == "--concept" && i + 1 < raw_args.len() {
                concept_opt = Some(raw_args[i + 1].clone());
                i += 2;
            } else if raw_args[i] == "--tokens" && i + 1 < raw_args.len() {
                tokens = raw_args[i + 1].parse().map_err(|_| "--tokens must be a number".to_string())?;
                i += 2;
            } else if raw_args[i] == "--force" {
                force = true;
                i += 1;
            } else {
                i += 1;
            }
        }
        let usage = "Usage: sri feel --model <dir> --shree <profile.json> --prompt \"<text>\" [--concept calm] [--tokens 60] [--force]";
        let (Some(model_dir), Some(shree_path), Some(prompt)) = (model_opt, shree_opt, prompt_opt) else {
            return Err(usage.to_string());
        };
        let profile = sri::maya::shree::ShreeProfile::load(&shree_path)?;
        let mut engine = sri::tefq_engine::TefqMoeEngine::load(
            &model_dir,
            sri::tefq_engine::TefqLoadOptions::default(),
        )?;
        if profile.model_type != engine.manifest.model_type {
            return Err(format!(
                "Shree profile is for '{}' but the model is '{}'",
                profile.model_type, engine.manifest.model_type
            ));
        }
        let md = sri::maya::shree::feel(&mut engine, &profile, concept_opt.as_deref(), &prompt, tokens, force)?;
        println!("{md}");
        return Ok(());
    }

    if command == "code-team" {
        let mut model_opt: Option<std::path::PathBuf> = None;
        let mut task_opt: Option<String> = None;
        let mut shree_opt: Option<std::path::PathBuf> = None;
        let mut opts = sri::maya::graph1::code_team::CodeTeamOptions::default();
        let mut force_emotions = false;
        let mut run_tests = false;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--model" && i + 1 < raw_args.len() {
                model_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--run-tests" {
                run_tests = true;
                i += 1;
            } else if raw_args[i] == "--task" && i + 1 < raw_args.len() {
                task_opt = Some(raw_args[i + 1].clone());
                i += 2;
            } else if raw_args[i] == "--shree" && i + 1 < raw_args.len() {
                shree_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--coders" && i + 1 < raw_args.len() {
                opts.coders = raw_args[i + 1].parse().map_err(|_| "--coders must be a number".to_string())?;
                i += 2;
            } else if raw_args[i] == "--fix-rounds" && i + 1 < raw_args.len() {
                opts.max_fix_rounds = raw_args[i + 1].parse().map_err(|_| "--fix-rounds must be a number".to_string())?;
                i += 2;
            } else if raw_args[i] == "--no-emotion" {
                opts.emotion_on = false;
                i += 1;
            } else if raw_args[i] == "--force-emotions" {
                force_emotions = true;
                i += 1;
            } else {
                i += 1;
            }
        }
        let usage = "Usage: sri code-team --model <dir> --task \"<request>\" [--coders 2] [--fix-rounds 2] [--run-tests] [--shree <profile.json>] [--force-emotions] [--no-emotion]";
        let (Some(model_dir), Some(task)) = (model_opt, task_opt) else {
            return Err(usage.to_string());
        };
        // The syntax check only parses the code (ast.parse); generated code is never executed.
        let python = std::path::PathBuf::from(std::env::var("SRI_PYTHON").unwrap_or_else(|_| "python".to_string()));
        let python_ok = std::process::Command::new(&python)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        println!(
            "Syntax check: {}",
            if python_ok { format!("on ({}, parse only, never executed)", python.display()) } else { "off (set SRI_PYTHON to a python.exe)".to_string() }
        );
        let run_tests = run_tests && python_ok;
        if run_tests {
            println!(
                "Inspector tests: ON. Model-written code runs in an isolated python process (temp dir, no env, 5 s timeout, \
                 audit hooks block file access, processes, network and new imports). This reduces risk but is not a full sandbox."
            );
        }
        let mut engine = sri::tefq_engine::TefqMoeEngine::load(
            &model_dir,
            sri::tefq_engine::TefqLoadOptions::default(),
        )?;
        let mut agent = sri::maya::graph1::EngineAgent::new(&mut engine, 0.0);
        if let Some(path) = &shree_opt {
            agent = agent.with_profile(sri::maya::shree::ShreeProfile::load(path)?)?;
            if force_emotions {
                println!("WARNING: --force-emotions applies Shree vectors that did not pass every gate (research/demo only).");
                agent.allow_unverified = true;
            }
            opts.steering_on = sri::maya::graph1::Agent::steering_available(&agent, &["calm", "care", "joy", "vigilance"]);
        }
        let board_path = sri::maya::graph1::reputation::Leaderboard::default_path();
        let mut board = sri::maya::graph1::reputation::Leaderboard::load(&board_path)?;
        let res = if python_ok {
            let checks = sri::maya::graph1::code_team::PythonChecks { python: python.clone(), run_tests };
            sri::maya::graph1::code_team::run_code_team(&mut agent, &task, &opts, &mut board, &checks)?
        } else {
            sri::maya::graph1::code_team::run_code_team(&mut agent, &task, &opts, &mut board, &sri::maya::graph1::code_team::NoChecks)?
        };
        board.save(&board_path)?;
        for line in &res.trace {
            println!("{line}");
        }
        match res.best {
            Some(b) => {
                let o = &res.outcomes[b];
                println!(
                    "\n--- Chosen solution: {} (open bugs {}, on intent {}, innovative {}) ---\n```python\n{}\n```",
                    o.name,
                    o.open_bugs.len(),
                    o.intent_ok,
                    o.innovative,
                    o.code
                );
            }
            None => println!("No solution produced."),
        }
        println!("Leaderboard saved to {}", board_path.display());
        return Ok(());
    }

    if command == "review-bench" {
        let mut model_opt: Option<std::path::PathBuf> = None;
        let mut shree_opt: Option<std::path::PathBuf> = None;
        let mut out_md = std::path::PathBuf::from("docs/review_bench.md");
        let mut force = false;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--model" && i + 1 < raw_args.len() {
                model_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--shree" && i + 1 < raw_args.len() {
                shree_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--out" && i + 1 < raw_args.len() {
                out_md = std::path::PathBuf::from(&raw_args[i + 1]);
                i += 2;
            } else if raw_args[i] == "--force" {
                force = true;
                i += 1;
            } else {
                i += 1;
            }
        }
        let model_dir = model_opt.ok_or_else(|| {
            "Usage: sri review-bench --model <dir> [--shree <profile.json>] [--force] [--out docs/review_bench.md]".to_string()
        })?;
        let mut engine = sri::tefq_engine::TefqMoeEngine::load(
            &model_dir,
            sri::tefq_engine::TefqLoadOptions::default(),
        )?;
        let mut agent = sri::maya::graph1::EngineAgent::new(&mut engine, 0.0);
        let mut note = "none (no Shree profile given)".to_string();
        if let Some(path) = &shree_opt {
            let profile = sri::maya::shree::ShreeProfile::load(path)?;
            note = profile
                .vectors
                .iter()
                .map(|v| {
                    format!(
                        "`{}` {} (layer {}, {} mode)",
                        v.concept,
                        if v.passed { "verified" } else { "UNVERIFIED" },
                        v.layer,
                        v.steer_mode
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            if force {
                note.push_str(". Forced: unverified vectors applied at their measured safe strengths.");
            } else {
                note.push_str(". Unverified vectors were not applied (their conditions ran unsteered).");
            }
            agent = agent.with_profile(profile)?;
            agent.allow_unverified = force;
        }
        let with_steering = shree_opt.is_some();
        let (_, md) = sri::maya::graph1::review_bench::run_review_bench(
            &mut agent,
            with_steering,
            &note,
            &mut |l: &str| println!("{l}"),
        )?;
        std::fs::write(&out_md, &md).map_err(|e| format!("Failed to write {}: {e}", out_md.display()))?;
        println!("\n{md}\nWritten to {}", out_md.display());
        return Ok(());
    }

    if command == "graph1-bench" {
        let mut model_opt: Option<std::path::PathBuf> = None;
        let mut n_per_cell = 20usize;
        let mut out_md = std::path::PathBuf::from("docs/graph1_bench.md");
        let mut shree_opt: Option<std::path::PathBuf> = None;
        let mut vram_cap_mb: Option<usize> = None;
        let mut ram_cap_mb: Option<usize> = None;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--model" && i + 1 < raw_args.len() {
                model_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--n" && i + 1 < raw_args.len() {
                if let Ok(n) = raw_args[i + 1].parse::<usize>() {
                    n_per_cell = n.max(1);
                }
                i += 2;
            } else if raw_args[i] == "--out" && i + 1 < raw_args.len() {
                out_md = std::path::PathBuf::from(&raw_args[i + 1]);
                i += 2;
            } else if raw_args[i] == "--shree" && i + 1 < raw_args.len() {
                shree_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--vram-cap-mb" && i + 1 < raw_args.len() {
                vram_cap_mb = raw_args[i + 1].parse::<usize>().ok();
                i += 2;
            } else if raw_args[i] == "--ram-cap-mb" && i + 1 < raw_args.len() {
                ram_cap_mb = raw_args[i + 1].parse::<usize>().ok();
                i += 2;
            } else {
                i += 1;
            }
        }
        let model_dir = model_opt.ok_or_else(|| {
            "Usage: sri graph1-bench --model <dir> [--n 20] [--out docs/graph1_bench.md] [--shree <profile.json>]".to_string()
        })?;
        let mut engine = sri::tefq_engine::TefqMoeEngine::load(
            &model_dir,
            sri::tefq_engine::TefqLoadOptions {
                vram_cap_mb,
                ram_cap_mb,
                force_cpu: false,
            },
        )?;
        let model_label = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("tefq-model")
            .to_string();
        let jsonl_path = sri::maya::graph1::bench::default_bench_jsonl_path();
        let mut agent = sri::maya::graph1::EngineAgent::new(&mut engine, 0.2);
        if let Some(path) = &shree_opt {
            agent = agent.with_profile(sri::maya::shree::ShreeProfile::load(path)?)?;
        }
        let md = sri::maya::graph1::bench::run_graph1_bench(
            &mut agent,
            &model_label,
            n_per_cell,
            &jsonl_path,
            &out_md,
        )?;
        println!("{md}");
        return Ok(());
    }

    if command == "graph1" {
        let mut model_opt: Option<std::path::PathBuf> = None;
        let mut task_opt: Option<String> = None;
        let mut emotion_on = true;
        let mut steering_on = true;
        let mut force_emotions = false;
        let mut shree_opt: Option<std::path::PathBuf> = None;
        let mut approve = false;
        let mut vram_cap_mb: Option<usize> = None;
        let mut ram_cap_mb: Option<usize> = None;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--model" && i + 1 < raw_args.len() {
                model_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--task" && i + 1 < raw_args.len() {
                task_opt = Some(raw_args[i + 1].clone());
                i += 2;
            } else if raw_args[i] == "--no-emotion" {
                emotion_on = false;
                i += 1;
            } else if raw_args[i] == "--no-steer" {
                steering_on = false;
                i += 1;
            } else if raw_args[i] == "--force-emotions" {
                force_emotions = true;
                i += 1;
            } else if raw_args[i] == "--shree" && i + 1 < raw_args.len() {
                shree_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--approve" {
                approve = true;
                i += 1;
            } else if raw_args[i] == "--vram-cap-mb" && i + 1 < raw_args.len() {
                vram_cap_mb = raw_args[i + 1].parse::<usize>().ok();
                i += 2;
            } else if raw_args[i] == "--ram-cap-mb" && i + 1 < raw_args.len() {
                ram_cap_mb = raw_args[i + 1].parse::<usize>().ok();
                i += 2;
            } else {
                i += 1;
            }
        }
        let model_dir = model_opt.ok_or_else(|| {
            "Usage: sri graph1 --model <dir> --task \"<text>\" [--shree <profile.json>] [--force-emotions] [--no-emotion] [--no-steer] [--approve]"
                .to_string()
        })?;
        let task = task_opt.ok_or_else(|| {
            "Usage: sri graph1 --model <dir> --task \"<text>\" [--shree <profile.json>] [--force-emotions] [--no-emotion] [--no-steer] [--approve]"
                .to_string()
        })?;
        let mut engine = sri::tefq_engine::TefqMoeEngine::load(
            &model_dir,
            sri::tefq_engine::TefqLoadOptions {
                vram_cap_mb,
                ram_cap_mb,
                force_cpu: false,
            },
        )?;
        let mut agent = sri::maya::graph1::EngineAgent::new(&mut engine, 0.0);
        if let Some(path) = &shree_opt {
            agent = agent.with_profile(sri::maya::shree::ShreeProfile::load(path)?)?;
        }
        if force_emotions {
            println!("WARNING: --force-emotions applies Shree vectors that did not pass every gate (research/demo only).");
            agent.allow_unverified = true;
        }
        let steering_on = steering_on && sri::maya::graph1::Agent::steering_available(&agent, &["calm", "care", "vigilance"]);
        let board_path = sri::maya::graph1::reputation::Leaderboard::default_path();
        let mut board = sri::maya::graph1::reputation::Leaderboard::load(&board_path)?;
        let res = sri::maya::graph1::run::run_graph1(
            &mut agent,
            &task,
            &sri::maya::graph1::run::Graph1RunOptions {
                emotion_on,
                steering_on,
                approve_irreversible: approve,
                simulate_lease_expiry_first_node: false,
            },
            &mut board,
        )?;
        board.save(&board_path)?;
        println!("```mermaid\n{}```", res.mermaid);
        println!(
            "\n--- Trace ({} nodes, emotion framing={}, Shree steering={}) ---",
            res.node_count, emotion_on, steering_on
        );
        for line in &res.trace_lines {
            println!("{line}");
        }
        if let Some(lp) = &res.log_path {
            println!("[LOG] {}", lp.display());
        }
        println!("\n--- Final Answer ---\n{}", res.final_answer);
        return Ok(());
    }

    if command == "user" {
        let usage = "Usage:\n  sri user add --kind office|personal --name <name> [--email <address>] [--admin]   (asks for the password)\n  sri user set --name <name> [--email <address> | --no-email] [--admin | --no-admin]\nWith an email set, every sign-in also needs the code emailed to it (needs SRI_SMTP_USER and SRI_SMTP_PASS on the server).";
        let mut kind = None;
        let mut name = None;
        let mut email: Option<Option<String>> = None;
        let mut admin: Option<bool> = None;
        let mut i = 1;
        while i < raw_args.len() {
            match raw_args[i].as_str() {
                "--kind" if i + 1 < raw_args.len() => {
                    kind = sri::maya::accounts::AccountKind::parse(&raw_args[i + 1]);
                    i += 2;
                }
                "--name" if i + 1 < raw_args.len() => {
                    name = Some(raw_args[i + 1].clone());
                    i += 2;
                }
                "--email" if i + 1 < raw_args.len() => {
                    let e = raw_args[i + 1].trim().to_ascii_lowercase();
                    if !sri::maya::otp::valid_email(&e) {
                        return Err(format!("Not a valid email address: {e}"));
                    }
                    email = Some(Some(e));
                    i += 2;
                }
                "--no-email" => {
                    email = Some(None);
                    i += 1;
                }
                "--admin" => {
                    admin = Some(true);
                    i += 1;
                }
                "--no-admin" => {
                    admin = Some(false);
                    i += 1;
                }
                _ => return Err(usage.into()),
            }
        }
        let Some(name) = name else {
            return Err(usage.into());
        };
        let root = sri::maya::app::AppState::default_root();
        let path = sri::maya::app::AppState::accounts_path(&root);
        let cmd = raw_args.first().map(String::as_str);
        let pw = match cmd {
            Some("add") => {
                if kind.is_none() {
                    return Err(usage.into());
                }
                let pw = sri::maya::accounts::read_password("Password (8+ characters): ")?;
                let again = sri::maya::accounts::read_password("Repeat password: ")?;
                if pw != again {
                    return Err("Passwords do not match".into());
                }
                Some(pw)
            }
            Some("set") if email.is_some() || admin.is_some() => None,
            _ => return Err(usage.into()),
        };
        sri::maya::accounts::AccountStore::update_file(&path, |store| {
            if cmd == Some("add") {
                let Some(k) = kind else { return Err(usage.into()); };
                let Some(p) = pw.as_deref() else { return Err(usage.into()); };
                store.add(&name, k, p, sri::maya::crypto::PBKDF2_ITERS)?;
                println!("Created {} account '{name}' in {}", k.as_str(), path.display());
            }
            let acc = store.find_mut(&name).ok_or_else(|| format!("No account named '{name}'"))?;
            if let Some(e) = email {
                acc.email = e;
            }
            if let Some(a) = admin {
                if a && acc.kind != sri::maya::accounts::AccountKind::Office {
                    return Err("Only office accounts can be administrators".into());
                }
                acc.admin = a;
            }
            println!(
                "'{}': email {}, {}",
                acc.name,
                acc.email.as_deref().map_or("not set (no sign-in code)".to_string(), sri::maya::otp::mask),
                if acc.admin { "administrator" } else { "not an administrator" }
            );
            Ok(())
        })?;
        return Ok(());
    }

    // `sri app` = `sri serve --ui --desktop`: Maya in its own window with a tray icon.
    if command == "evolve" {
        let mut model_opt: Option<std::path::PathBuf> = None;
        let mut task_opt: Option<String> = None;
        let mut promote_opt: Option<String> = None;
        let mut root = std::path::PathBuf::from("harness");
        let mut rounds = 1usize;
        let mut dry_run = false;
        let mut list = false;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--model" && i + 1 < raw_args.len() {
                model_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--task" && i + 1 < raw_args.len() {
                task_opt = Some(raw_args[i + 1].clone());
                i += 2;
            } else if raw_args[i] == "--promote" && i + 1 < raw_args.len() {
                promote_opt = Some(raw_args[i + 1].clone());
                i += 2;
            } else if raw_args[i] == "--harness" && i + 1 < raw_args.len() {
                root = std::path::PathBuf::from(&raw_args[i + 1]);
                i += 2;
            } else if raw_args[i] == "--rounds" && i + 1 < raw_args.len() {
                rounds = raw_args[i + 1].parse::<usize>().map_err(|_| "--rounds must be a number".to_string())?.clamp(1, 3);
                i += 2;
            } else if raw_args[i] == "--dry-run" {
                dry_run = true;
                i += 1;
            } else if raw_args[i] == "--list" {
                list = true;
                i += 1;
            } else {
                i += 1;
            }
        }
        let usage = "Usage: sri evolve --model <dir> --task <id> [--rounds 1..3] [--dry-run] [--harness harness]\n       sri evolve --promote <id> [--harness harness]\n       sri evolve --list [--harness harness]";
        if let Some(id) = promote_opt {
            println!("{}", sri::maya::harness::evolve::promote(&root, &id)?);
            return Ok(());
        }
        if list {
            let lib = sri::maya::harness::library::Library::load(&root.join("experience_library"))?;
            if lib.artifacts.is_empty() {
                println!("The Experience Library is empty.");
            }
            for a in &lib.artifacts {
                println!("{:<28} v{:<3} {:<9} {:<10} wins: {} | models: {}", a.id, a.version, format!("{:?}", a.layer), format!("{:?}", a.status), a.winning_tasks().join(", "), a.validated_on.join(", "));
            }
            return Ok(());
        }
        let (Some(model_dir), Some(task)) = (model_opt, task_opt) else {
            return Err(usage.to_string());
        };
        // Offline only: never while the app serves users, and never when the laptop is short on RAM.
        let busy = std::net::SocketAddr::from(([127, 0, 0, 1], 11435));
        if std::net::TcpStream::connect_timeout(&busy, std::time::Duration::from_millis(300)).is_ok() {
            return Err("Maya is running on port 11435. Quit it first: evolution runs offline, never on live requests.".into());
        }
        let (_, free_ram) = sri::doctor::DoctorEngine::probe_system_ram();
        if free_ram > 0 && free_ram < 3 << 30 {
            return Err(format!("Only {} MB of RAM is free; evolution needs at least 3 GB. Close other programs and retry.", free_ram >> 20));
        }
        let python = std::path::PathBuf::from(std::env::var("SRI_PYTHON").unwrap_or_else(|_| "python".to_string()));
        let env = sri::maya::harness::evolve::Env {
            root: root.clone(),
            python,
            model: sri::maya::harness::model_id(&model_dir)?,
            base: sri::maya::harness::Base::load(&root)?.hooks,
        };
        println!("Harness evolution on {task} (model {}, {rounds} round(s){})", env.model, if dry_run { ", dry run" } else { "" });
        let mut engine = sri::tefq_engine::TefqMoeEngine::load(&model_dir, sri::tefq_engine::TefqLoadOptions::default())?;
        let mut agent = sri::maya::graph1::EngineAgent::new(&mut engine, 0.0);
        let out = sri::maya::harness::evolve::evolve_task(&mut agent, &env, &task, rounds, dry_run, &mut |l| println!("  {l}"))?;
        println!(
            "Baseline: {}. Final: {}. Kept: {}.\nReport: {}",
            if out.baseline_pass { "pass" } else { "fail" },
            if out.final_pass { "pass" } else { "fail" },
            if out.kept.is_empty() { "nothing".to_string() } else { out.kept.join(", ") },
            out.report.display()
        );
        return Ok(());
    }

    if command == "list" || command == "pull" {
        return models_command(command == "pull", &raw_args);
    }

    if command == "deskdive-config" {
        let mut model_id = "maya".to_string();
        let mut port = 11435u16;
        let mut whisper = false;
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--model-id" && i + 1 < raw_args.len() {
                model_id = raw_args[i + 1].clone();
                i += 2;
            } else if (raw_args[i] == "--port" || raw_args[i] == "-p") && i + 1 < raw_args.len() {
                if let Ok(p) = raw_args[i + 1].parse::<u16>() {
                    port = p;
                }
                i += 2;
            } else if raw_args[i] == "--whisper" {
                whisper = true;
                i += 1;
            } else {
                i += 1;
            }
        }
        let speech = if whisper { "sri_whisper" } else { "disabled" };
        println!("[routing]\nbrain = \"sri_local\"\nspeech = \"{speech}\"\nmotor = \"direct\"\nverify = \"os\"\n");
        println!("[profiles.sri_local]\nadapter = \"openai-compat\"\nmodel = \"{model_id}\" # whichever model is in use\nendpoint = \"http://127.0.0.1:{port}/v1\"\n");
        if whisper {
            println!("[profiles.sri_whisper]\nadapter = \"openai-transcribe\"\nmodel = \"whisper-large-v3-turbo\"\nendpoint = \"http://127.0.0.1:{port}/v1\"");
        }
        return Ok(());
    }

    if command == "serve" || command == "app" {
        let mut port = 11435u16;
        let mut host = "127.0.0.1".to_string();
        let mut shree_opt: Option<std::path::PathBuf> = None;
        let mut model_opt: Option<std::path::PathBuf> = None;
        let mut vram_cap_mb: Option<usize> = None;
        let mut ram_cap_mb: Option<usize> = None;
        let mut force_cpu = false;
        let mut ui = command == "app";
        let mut desktop = command == "app";
        let mut whisper: Option<std::path::PathBuf> = None;
        let mut omni_dir: Option<std::path::PathBuf> = None;
        let mut harness_dir: Option<std::path::PathBuf> = Some(std::path::PathBuf::from("harness")).filter(|p| p.join("base").join("base.json").is_file());
        let mut i = 0;
        while i < raw_args.len() {
            if raw_args[i] == "--ui" {
                ui = true;
                i += 1;
            } else if raw_args[i] == "--desktop" {
                ui = true;
                desktop = true;
                i += 1;
            } else if raw_args[i] == "--whisper" && i + 1 < raw_args.len() {
                whisper = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--omni" && i + 1 < raw_args.len() {
                omni_dir = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--harness" && i + 1 < raw_args.len() {
                harness_dir = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if (raw_args[i] == "--port" || raw_args[i] == "-p") && i + 1 < raw_args.len() {
                if let Ok(p) = raw_args[i + 1].parse::<u16>() {
                    port = p;
                }
                i += 2;
            } else if raw_args[i] == "--host" && i + 1 < raw_args.len() {
                host = raw_args[i + 1].clone();
                i += 2;
            } else if raw_args[i] == "--shree" && i + 1 < raw_args.len() {
                shree_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--model" && i + 1 < raw_args.len() {
                model_opt = Some(std::path::PathBuf::from(&raw_args[i + 1]));
                i += 2;
            } else if raw_args[i] == "--vram-cap-mb" && i + 1 < raw_args.len() {
                vram_cap_mb = raw_args[i + 1].parse::<usize>().ok();
                i += 2;
            } else if raw_args[i] == "--ram-cap-mb" && i + 1 < raw_args.len() {
                ram_cap_mb = raw_args[i + 1].parse::<usize>().ok();
                i += 2;
            } else if raw_args[i] == "--cpu" {
                force_cpu = true;
                i += 1;
            } else {
                i += 1;
            }
        }

        let root = sri::maya::app::AppState::default_root();
        let mut saved = if ui { sri::maya::setup::load(&root) } else { sri::maya::setup::Setup::default() };
        let from_flag = model_opt.is_some();
        let model_dir = model_opt.or_else(|| saved.model.take());
        if ui || model_dir.is_some() {
            // The key comes only from the environment so it never lands in shell history or process lists.
            let api_key = std::env::var("SRI_API_KEY").ok().filter(|k| !k.trim().is_empty());
            sri::maya::log::start(sri::maya::app::AppState::default_root().join("maya.log"));
            sri::maya::log::note("start");
            // Check before loading the model, so a bad config fails in milliseconds, not after a long load.
            sri::server::check_bind_policy(&host, api_key.as_deref())?;
            let listener = sri::server::bind(&host, port)?;
            let opts = sri::tefq_engine::TefqLoadOptions { vram_cap_mb, ram_cap_mb, force_cpu };
            sri::local_model::set_program(saved.llama.clone());
            let mut loaded = match model_dir.as_deref().map(|d| sri::server::TefqServerState::load(d, opts.clone())) {
                Some(Ok(state)) => state,
                Some(Err(e)) if from_flag => return Err(e),
                Some(Err(e)) => {
                    // A model that was moved must not stop Maya from opening: Settings is where it is fixed.
                    sri::maya::log::error(&format!("the last model could not be loaded: {e}"));
                    println!("The model used last could not be loaded ({e}). Choose one in Maya.");
                    sri::server::TefqServerState::empty(opts)
                }
                None => sri::server::TefqServerState::empty(opts),
            };
            let model_dir = model_dir.filter(|_| loaded.engine().is_ok());
            let loaded_context = loaded.engine().map_or(0, |e| e.context_len());
            loaded.api_key = api_key;
            let gpu_error = loaded.engine().ok().and_then(|e| e.gpu_error().map(str::to_string));
            if let Some(reason) = &gpu_error {
                println!("Graphics card not used, answers come from the processor: {reason}");
            }
            if let Some(path) = &shree_opt {
                let profile = sri::maya::shree::ShreeProfile::load(path)?;
                if profile.model_type != loaded.model_type {
                    return Err(format!(
                        "Shree profile is for '{}' but the model is '{}'",
                        profile.model_type, loaded.model_type
                    ));
                }
                let passing = profile.vectors.iter().filter(|v| v.passed).count();
                println!("Shree steering: {passing}/{} verified emotion vectors", profile.vectors.len());
                loaded.shree = Some(profile);
            } else if let Some(d) = &model_dir {
                // Without the flag, the profile kept beside the model is used if it belongs to it.
                let beside = sri::maya::shree::ShreeProfile::load(&d.join("shree_profile_v3.json")).ok();
                loaded.shree = beside.filter(|p| p.model_type == loaded.model_type);
            }
            let app = if ui {
                let mut app = sri::maya::app::AppState::open(root)?;
                saved.python = saved.python.or_else(|| std::env::var_os("SRI_PYTHON").map(std::path::PathBuf::from));
                saved.voice = whisper.or(saved.voice);
                app.local_files = sri::server::check_bind_policy(&host, None).is_ok();
                // WebAuthn accepts http only on localhost, so passkeys need the localhost address.
                app.origin = app.local_files.then(|| format!("http://localhost:{port}"));
                match (&saved.python, &saved.voice) {
                    (Some(_), Some(model)) => println!("Voice: Whisper on the CPU from {} (loads on first use)", model.display()),
                    (None, Some(_)) => println!("Voice needs a Python with torch + transformers: choose it in Settings. Voice is off."),
                    _ => {}
                }
                app.use_setup(saved);
                app.omni_dir = omni_dir;
                if let Some(dir) = &harness_dir {
                    let rt = sri::maya::harness::Runtime::load(dir, model_dir.as_deref())?;
                    println!("Harness: base hooks on, {} promoted artifact(s) for this model ({})", rt.promoted_count(), dir.display());
                    app.harness = Some(rt);
                }
                app.mail = sri::maya::otp::Mail::from_env();
                println!(
                    "Email sign-in codes: {}",
                    if app.mail.is_some() { "on (Gmail SMTP)" } else { "off (set SRI_SMTP_USER and SRI_SMTP_PASS to a Gmail address and app password)" }
                );
                app.verified_emotions = loaded
                    .shree
                    .iter()
                    .flat_map(|p| p.vectors.iter().filter(|v| v.passed).map(|v| v.concept.clone()))
                    .collect();
                if app.account_count() == 0 {
                    println!("No accounts yet. Create one with: sri user add --kind personal --name <name>");
                }
                app.use_speeds(loaded.speeds());
                app.set_gpu_error(gpu_error);
                app.set_context(loaded_context);
                if let Some(d) = &model_dir {
                    app.set_model_dir(d);
                }
                if app.pictures() {
                    println!("Pictures: on");
                } else if app.omni_dir.is_some() {
                    println!("Pictures are off: they need a Python, the Qwen3-Omni model in use, and its original folder for --omni.");
                }
                Some(std::sync::Arc::new(app))
            } else {
                None
            };
            let state = std::sync::Arc::new(std::sync::Mutex::new(loaded));
            if desktop {
                let url = format!("http://localhost:{port}/");
                // The port is already open, so the window's first request waits instead of failing.
                let working = app.clone();
                let stop_all = Box::new(move || working.iter().for_each(|a| a.stop_all(None)));
                let server = std::thread::spawn(move || sri::server::serve_tefq(state, app, listener));
                let root = sri::maya::app::AppState::default_root();
                if let Err(e) = sri::maya::desktop::open_window(&url, &root) {
                    println!("{e}");
                }
                println!("Maya is in the tray. Press Ctrl+Shift+Space in any app to ask Maya, and Ctrl+Alt+Esc to stop everything it does; right-click the icon to quit.");
                if let Err(e) = sri::maya::desktop::run_tray(url, root, stop_all) {
                    println!("{e}");
                    return server.join().map_err(|_| "server thread panicked".to_string())?;
                }
                return Ok(());
            }
            sri::server::serve_tefq(state, app, listener)?;
            return Ok(());
        }

        return Err("Usage: sri serve --model <dir> [--host 127.0.0.1] [--port 11435] [--shree <profile.json>] [--ui] [--desktop] [--whisper <dir>] [--omni <dir>] [--harness <dir>] [--vram-cap-mb N] [--ram-cap-mb N]  (non-loopback --host requires SRI_API_KEY). `sri app --model <dir> ...` = serve --ui --desktop".into());
    }

    if command == "generate" {
        let mut model_path = String::new();
        let mut prompt = String::new();
        let mut max_tokens = 64usize;
        let mut vram_cap_mb: Option<usize> = None;
        let mut ram_cap_mb: Option<usize> = None;
        let mut greedy = true;
        let mut temperature = 0.0f32;

        let mut i = 0;
        while i < raw_args.len() {
            if (raw_args[i] == "--model" || raw_args[i] == "-m") && i + 1 < raw_args.len() {
                model_path = raw_args[i + 1].clone();
                i += 2;
            } else if (raw_args[i] == "--prompt" || raw_args[i] == "-p") && i + 1 < raw_args.len() {
                prompt = raw_args[i + 1].clone();
                i += 2;
            } else if raw_args[i] == "--prompt-file" && i + 1 < raw_args.len() {
                let path = &raw_args[i + 1];
                prompt = std::fs::read_to_string(path)
                    .map_err(|e| format!("failed to read --prompt-file '{}': {e}", path))?;
                i += 2;
            } else if (raw_args[i] == "--max-tokens" || raw_args[i] == "-n") && i + 1 < raw_args.len() {
                if let Ok(n) = raw_args[i + 1].parse::<usize>() {
                    max_tokens = n;
                }
                i += 2;
            } else if raw_args[i] == "--vram-cap-mb" && i + 1 < raw_args.len() {
                let mb = raw_args[i + 1]
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --vram-cap-mb: {e}"))?;
                vram_cap_mb = Some(mb);
                i += 2;
            } else if raw_args[i] == "--ram-cap-mb" && i + 1 < raw_args.len() {
                let mb = raw_args[i + 1]
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --ram-cap-mb: {e}"))?;
                ram_cap_mb = Some(mb);
                i += 2;
            } else if raw_args[i] == "--greedy" {
                greedy = true;
                temperature = 0.0;
                i += 1;
            } else if raw_args[i] == "--temp" && i + 1 < raw_args.len() {
                let t = raw_args[i + 1]
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --temp: {e}"))?;
                temperature = t;
                greedy = t <= 0.0;
                i += 2;
            } else if prompt.is_empty() && !raw_args[i].starts_with('-') {
                prompt = raw_args[i].clone();
                i += 1;
            } else {
                i += 1;
            }
        }

        if prompt.is_empty() || model_path.is_empty() {
            return Err("Usage: sri generate --model <dir> (--prompt \"<text>\" | --prompt-file <path>) [--max-tokens N] [--vram-cap-mb MB] [--ram-cap-mb MB] [--greedy | --temp F]".into());
        }

        if sri::tefq_engine::TefqMoeEngine::is_tefq_pack_dir(&model_path) {
            let mut engine = sri::tefq_engine::TefqMoeEngine::load(
                &model_path,
                sri::tefq_engine::TefqLoadOptions {
                    vram_cap_mb,
                    ram_cap_mb,
                    force_cpu: false,
                },
            )?;
            println!("TEFQ MoE ({})", engine.manifest.model_type);
            let gen_cfg = sri::tefq_engine::TefqGenerateConfig {
                max_tokens,
                greedy,
                temperature,
                seed: 42,
            };
            let res = engine.generate(&prompt, &gen_cfg)?;
            println!(
                "\n--- Generated Output ({} tokens, mode={}) ---",
                res.generated_count, res.telemetry.mode
            );
            println!("{}", res.text);
            let s = &res.telemetry.store;
            let total_lookups = (s.hot_hits + s.warm_hits + s.cold_reads).max(1) as f64;
            let hot_pct = (s.hot_hits as f64 / total_lookups) * 100.0;
            let warm_pct = (s.warm_hits as f64 / total_lookups) * 100.0;
            let cold_pct = (s.cold_reads as f64 / total_lookups) * 100.0;
            println!(
                "\n[TEFQ Telemetry: hot_hits={} ({:.1}%) | warm_hits={} ({:.1}%) | cold_reads={} ({:.1}%) | cold_bytes={} | h2d_bytes={} | d2h_demotions={} | prefill_tok_per_sec={:.2} | decode_tok_per_sec={:.2} | hot_cap={} | warm_cap={}]",
                s.hot_hits,
                hot_pct,
                s.warm_hits,
                warm_pct,
                s.cold_reads,
                cold_pct,
                s.cold_bytes,
                s.h2d_bytes,
                s.d2h_demotions,
                res.telemetry.prefill_tok_per_sec,
                res.telemetry.decode_tok_per_sec,
                res.telemetry.hot_capacity_experts,
                res.telemetry.warm_capacity_experts
            );
            return Ok(());
        }

        return Err(format!("{model_path} is not a .tefq pack folder. Make one from a .gguf file: sri convert --model <file.gguf> --out <folder>"));
    }

    if command == "convert" {
        let mut model_path = String::new();
        let mut out_dir = String::new();

        let mut i = 0;
        while i < raw_args.len() {
            if (raw_args[i] == "--model" || raw_args[i] == "-m") && i + 1 < raw_args.len() {
                model_path = raw_args[i + 1].clone();
                i += 2;
            } else if (raw_args[i] == "--out" || raw_args[i] == "-o") && i + 1 < raw_args.len() {
                out_dir = raw_args[i + 1].clone();
                i += 2;
            } else {
                i += 1;
            }
        }

        if model_path.is_empty() || out_dir.is_empty() {
            return Err("Usage: sri convert --model <file.gguf> --out <folder>".into());
        }
        println!("Converting model from {} to page-aligned TEFQ shards in {}...", model_path, out_dir);
        let manifest = sri::convert::convert_model_to_tefq_shards(&model_path, &out_dir)?;
        println!("Conversion complete. Generated {} shards with 4096-byte page alignment.", manifest.shards.len());
        return Ok(());
    }

    let mut app = App::new()?;
    match command.as_str() {
        "models" => println!(
            "{}",
            serde_json::to_string_pretty(&installed_models(&app.config)?)
                .map_err(|e| e.to_string())?
        ),
        "cascade" => {
            let text = raw_args.join(" ");
            if text.is_empty() {
                return Err("Usage: sri cascade <prompt>".into());
            }
            println!("{}", app.cascade_route(text)?);
        }
        "hybrid-solve" => {
            let text = raw_args.join(" ");
            if text.is_empty() {
                return Err("Usage: sri hybrid-solve <prompt>".into());
            }
            println!("{}", app.hybrid_solve_route(text)?);
        }
        "route" | "solve" => {
            let text = raw_args.join(" ");
            if text.is_empty() {
                return Err(format!("Usage: sri {command} <prompt>"));
            }
            println!(
                "{}",
                app.process(&format!(
                    "{}{}",
                    if command == "route" { "/route " } else { "" },
                    text
                ))?
            );
        }
        "activity" => {
            if raw_args.is_empty() {
                return Err("Usage: sri activity <type> <description>".into());
            }
            let event_type = raw_args.remove(0);
            let text = raw_args.join(" ");
            println!(
                "{}",
                app.process(&format!("/activity {event_type} {text}"))?
            );
        }
        "remember" => println!("{}", app.remember(raw_args.join(" "))?),
        "teach" => {
            if raw_args.len() < 2 {
                return Err("Usage: sri teach <model> <example prompt>".into());
            }
            let model = raw_args.remove(0);
            let text = raw_args.join(" ");
            println!("{}", app.teach(&model, &text)?);
        }
        "interactive" => {
            println!("sri | /models | /cascade <prompt> | /hybrid-solve <prompt> | /remember <text> | /teach <model> <example> | /route <prompt> | /activity <type> <text> | /quit");
            loop {
                print!("sri> ");
                io::stdout().flush().map_err(|e| e.to_string())?;
                let mut line = String::new();
                if io::stdin()
                    .read_line(&mut line)
                    .map_err(|e| e.to_string())?
                    == 0
                {
                    break;
                }
                let line = line.trim();
                if line == "/quit" || line == "/exit" {
                    break;
                }
                if line.is_empty() {
                    continue;
                }
                match app.process(line) {
                    Ok(output) => println!("{output}"),
                    Err(e) => eprintln!("Error: {e}"),
                }
            }
        }
        _ => return Err(
            "Usage: sri [app|serve|list|pull|convert|generate|bench|doctor|inspect|can-run|plan|user|interactive|models|route|solve|cascade|hybrid-solve|activity|remember|teach|bench-local]"
                .into(),
        ),
    }
    Ok(())
}

/// println! crashes when the reader stops early, as in `sri list | head -1`; a lost line is no
/// reason to end a download.
fn say(text: &str) {
    let mut out = io::stdout();
    let _ = out.write_all(text.as_bytes()).and_then(|()| out.flush());
}

/// `sri list` and `sri pull <owner/name> [variant]`: the Models page without the page.
fn models_command(pull: bool, args: &[String]) -> Result<(), String> {
    use sri::maya::{download, models};
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    let root = sri::maya::app::AppState::default_root();
    let saved = sri::maya::setup::load(&root);
    let folder = saved.models_folder(&root, saved.model.as_deref());
    if !pull {
        let mut speeds = models::Speeds::default();
        speeds.open(&root);
        let mut found = models::discover(&root, folder.as_deref());
        models::add_fit(&mut found);
        let mut list = String::new();
        for (m, dir) in &found {
            let speed = speeds.of(dir).map(|s| format!(", last answer here: {s:.1} tokens a second")).unwrap_or_default();
            list += &format!("{}  {}  {}{speed}\n", m.id, gb(m.bytes), m.runs_from.map_or("", models::RunsFrom::text));
        }
        if found.is_empty() {
            list += "No models found. Choose the models folder in Maya, or download one: sri pull <owner/name>\n";
        }
        say(&list);
        return Ok(());
    }

    let repo = args.first().ok_or("Usage: sri pull <owner/name> [variant]   (shows the size and asks before it downloads)")?;
    if sri::maya::run_mode::cut_off(&root)? {
        return Err("\"No internet at all\" is on for an account here, so nothing can be downloaded".into());
    }
    let site = sri::maya::online::WinHttp;
    let found = download::list(&site, repo)?;
    let one = if found.len() == 1 { found.first() } else { None };
    let Some(variant) = args.get(1).map_or(one, |name| found.iter().find(|v| &v.name == name)) else {
        say(&format!("{repo} has:\n"));
        for v in &found {
            say(&format!("  {}  {}  {}\n", v.name, gb(v.bytes), models::runs_from_here(v.bytes).text()));
        }
        return Err(format!("Choose one: sri pull {repo} <name>"));
    };
    let home = folder.unwrap_or_else(|| root.join("models"));
    std::fs::create_dir_all(&home).map_err(|e| e.to_string())?;
    let dir = home.join(variant.folder());
    let needed = download::still_needed(repo, variant, &dir)?;
    download::check_room(download::free_bytes(&home), needed)?;
    let place = models::runs_from_here(variant.bytes).text();
    say(&format!("{} is {}, {} still to come. {place}.\nIt goes to {}\n", variant.name, gb(variant.bytes), gb(needed), dir.display()));
    if !variant.checkable() {
        say("The site gives no check value, so a damaged download can't be detected.\n");
    }
    say("Download it? Type yes: ");
    let mut line = String::new();
    io::stdin().read_line(&mut line).map_err(|e| e.to_string())?;
    if !line.trim().eq_ignore_ascii_case("yes") {
        say("Nothing was downloaded.\n");
        return Ok(());
    }
    let (stop, done) = (std::sync::atomic::AtomicBool::new(false), std::sync::atomic::AtomicU64::new(0));
    std::thread::scope(|s| {
        let work = s.spawn(|| download::download_all(&site, repo, variant, &dir, &stop, &done));
        while !work.is_finished() {
            say(&format!("\r{} of {}   ", gb(done.load(std::sync::atomic::Ordering::Relaxed)), gb(variant.bytes)));
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
        say("\n");
        work.join().map_err(|_| "The download stopped unexpectedly. Run the same command to go on.".to_string())?
    })?;
    say("Downloaded and checked. It is on Maya's Models page.\n");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        sri::maya::log::error(&format!("Error: {e}"));
        std::process::exit(1);
    }
    sri::maya::log::note("normal exit");
}
