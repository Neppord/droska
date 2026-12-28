use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use droska_infer::autograd::{BackboneLoraConfig, BackboneLoraOptimizer, Qwen4BackboneLora};
use droska_infer::error::InferError;
use droska_infer::generate::{SamplingConfig, generate};
use droska_infer::merge::{MergeOutputFormat, merge_adapter_into_checkpoint};
use droska_infer::model::{InferenceBackend, Qwen4Model, parse_vulkan_device_specs};
use droska_infer::opd::{OpdLossMode, OpdTarget, ScoredOpdRollout, resolve_opd_target};
use droska_infer::pool;
use droska_infer::serve::{MoeRoutingConfig, run_server_with_backend};
use droska_infer::tokenizer::{ChatMessage, Qwen4Tokenizer, ReasoningEffort};
use droska_infer::{DEFAULT_MODEL_REPO, resolve_hf_snapshot};

const DEFAULT_MAX_TOKENS: usize = 64;
const DEFAULT_LISTEN_ADDR: &str = "127.0.0.1:8090";
const DEFAULT_MAX_SLOTS: usize = 4;
const DEFAULT_OPD_FKL_WEIGHT: f32 = 0.5;
const DEFAULT_OPD_TEMPERATURE: f32 = 1.0;
const DEFAULT_OPD_RANK: usize = 8;
const DEFAULT_OPD_ALPHA: f32 = 16.0;
const DEFAULT_OPD_LR: f32 = 1e-4;
const DEFAULT_OPD_MAX_GRAD_NORM: f32 = 1.0;
const DEFAULT_OPD_STEPS: usize = 1;

enum Command {
    Generate(CliArgs),
    Serve {
        model_dir: Option<PathBuf>,
        listen: String,
        max_slots: usize,
        adapter: Option<PathBuf>,
        moe_routing: MoeRoutingConfig,
        backend: InferenceBackend,
    },
    TrainOpd(TrainOpdArgs),
    MergeAdapter {
        model_dir: PathBuf,
        adapter: PathBuf,
        out_dir: PathBuf,
        format: MergeOutputFormat,
    },
}

struct TrainOpdArgs {
    model_dir: PathBuf,
    rollouts: PathBuf,
    out_adapter: PathBuf,
    in_adapter: Option<PathBuf>,
    mode: OpdLossMode,
    rank: usize,
    alpha: f32,
    lr: f32,
    max_grad_norm: f32,
    steps: usize,
}

struct CliArgs {
    model_dir: Option<PathBuf>,
    raw: bool,
    reasoning_effort: ReasoningEffort,
    max_tokens: usize,
    temperature: Option<f32>,
    moe_routing: MoeRoutingConfig,
    backend: InferenceBackend,
    prompt: String,
}

fn parse_backend_flag(
    flag: &str,
    args: &mut impl Iterator<Item = String>,
    backend_name: &mut Option<String>,
    vulkan_devices: &mut Vec<String>,
) -> Result<bool, InferError> {
    match flag {
        "--backend" => {
            let val = args.next().ok_or_else(|| {
                InferError::InvalidConfig("--backend requires cpu|vulkan".into())
            })?;
            if val != "cpu" && val != "vulkan" {
                return Err(InferError::InvalidConfig(format!(
                    "invalid --backend '{val}', expected cpu|vulkan"
                )));
            }
            *backend_name = Some(val);
            Ok(true)
        }
        "--vulkan-device" => {
            let val = args.next().ok_or_else(|| {
                InferError::InvalidConfig(
                    "--vulkan-device requires <index[,index...]|name|auto|all>".into(),
                )
            })?;
            vulkan_devices.extend(parse_vulkan_device_specs(&val)?);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn finalize_backend(
    backend_name: Option<String>,
    vulkan_devices: Vec<String>,
    allow_multi: bool,
) -> Result<InferenceBackend, InferError> {
    match backend_name.as_deref().unwrap_or("cpu") {
        "cpu" => {
            if !vulkan_devices.is_empty() {
                return Err(InferError::InvalidConfig(
                    "--vulkan-device cannot be used with --backend cpu".into(),
                ));
            }
            Ok(InferenceBackend::Cpu)
        }
        "vulkan" => {
            let devices = if vulkan_devices.is_empty() {
                vec!["auto".to_owned()]
            } else {
                vulkan_devices
            };
            if devices.len() > 1 && devices.iter().any(|s| s.eq_ignore_ascii_case("all")) {
                return Err(InferError::InvalidConfig(
                    "--vulkan-device 'all' cannot be combined with other devices".into(),
                ));
            }
            if !allow_multi && (devices.len() > 1 || devices[0].eq_ignore_ascii_case("all")) {
                return Err(InferError::InvalidConfig(
                    "multiple --vulkan-device entries or 'all' are only supported with `droska-infer serve`"
                        .into(),
                ));
            }
            Ok(InferenceBackend::Vulkan { devices })
        }
        other => Err(InferError::InvalidConfig(format!(
            "invalid --backend '{other}', expected cpu|vulkan"
        ))),
    }
}

fn parse_moe_routing_flag(
    flag: &str,
    args: &mut impl Iterator<Item = String>,
    routing: &mut MoeRoutingConfig,
) -> Result<bool, InferError> {
    match flag {
        "--active-experts" => {
            let val = args.next().ok_or_else(|| {
                InferError::InvalidConfig("--active-experts requires an integer".into())
            })?;
            let parsed: usize = val.parse().map_err(|_| {
                InferError::InvalidConfig(format!("invalid --active-experts '{val}'"))
            })?;
            if parsed == 0 {
                return Err(InferError::InvalidConfig(
                    "--active-experts must be >= 1".into(),
                ));
            }
            routing.active_experts = Some(parsed);
            Ok(true)
        }
        "--expert-mass-threshold" => {
            let val = args.next().ok_or_else(|| {
                InferError::InvalidConfig("--expert-mass-threshold requires a float".into())
            })?;
            let parsed: f32 = val.parse().map_err(|_| {
                InferError::InvalidConfig(format!("invalid --expert-mass-threshold '{val}'"))
            })?;
            if !parsed.is_finite() || parsed <= 0.0 || parsed > 1.0 {
                return Err(InferError::InvalidConfig(
                    "--expert-mass-threshold must be finite and in (0.0, 1.0]".into(),
                ));
            }
            routing.expert_mass_threshold = Some(parsed);
            Ok(true)
        }
        "--min-active-experts" => {
            let val = args.next().ok_or_else(|| {
                InferError::InvalidConfig("--min-active-experts requires an integer".into())
            })?;
            let parsed: usize = val.parse().map_err(|_| {
                InferError::InvalidConfig(format!("invalid --min-active-experts '{val}'"))
            })?;
            if parsed == 0 {
                return Err(InferError::InvalidConfig(
                    "--min-active-experts must be >= 1".into(),
                ));
            }
            routing.min_active_experts = Some(parsed);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_args() -> Result<Command, InferError> {
    let mut args = env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("serve") {
        let _ = args.next();
        let mut model_dir = None;
        let mut listen = DEFAULT_LISTEN_ADDR.to_owned();
        let mut max_slots = DEFAULT_MAX_SLOTS;
        let mut adapter = None;
        let mut moe_routing = MoeRoutingConfig::default();
        let mut backend_name = None;
        let mut vulkan_devices = Vec::new();
        while let Some(arg) = args.next() {
            if parse_moe_routing_flag(&arg, &mut args, &mut moe_routing)?
                || parse_backend_flag(&arg, &mut args, &mut backend_name, &mut vulkan_devices)?
            {
                continue;
            }
            match arg.as_str() {
                "--model-dir" => {
                    let val = args.next().ok_or_else(|| {
                        InferError::InvalidConfig("--model-dir requires a path".into())
                    })?;
                    model_dir = Some(PathBuf::from(val));
                }
                "--listen" => {
                    listen = args.next().ok_or_else(|| {
                        InferError::InvalidConfig("--listen requires HOST:PORT|unix:PATH".into())
                    })?;
                }
                "--max-slots" => {
                    let val = args.next().ok_or_else(|| {
                        InferError::InvalidConfig("--max-slots requires an integer".into())
                    })?;
                    max_slots = val.parse().map_err(|_| {
                        InferError::InvalidConfig(format!("invalid --max-slots '{val}'"))
                    })?;
                    if max_slots == 0 {
                        return Err(InferError::InvalidConfig(
                            "--max-slots must be >= 1".into(),
                        ));
                    }
                }
                "--adapter" => {
                    let val = args.next().ok_or_else(|| {
                        InferError::InvalidConfig("--adapter requires a path".into())
                    })?;
                    adapter = Some(PathBuf::from(val));
                }
                other => {
                    return Err(InferError::InvalidConfig(format!(
                        "unexpected serve argument '{other}'"
                    )));
                }
            }
        }
        let backend = finalize_backend(backend_name, vulkan_devices, true)?;
        return Ok(Command::Serve {
            model_dir,
            listen,
            max_slots,
            adapter,
            moe_routing,
            backend,
        });
    }

    if args.peek().map(String::as_str) == Some("train-opd") {
        let _ = args.next();
        return parse_train_opd_args(args);
    }

    if args.peek().map(String::as_str) == Some("merge-adapter") {
        let _ = args.next();
        return parse_merge_adapter_args(args);
    }

    let mut model_dir = None;
    let mut raw = false;
    let mut reasoning_effort = ReasoningEffort::High;
    let mut max_tokens = DEFAULT_MAX_TOKENS;
    let mut temperature = None;
    let mut moe_routing = MoeRoutingConfig::default();
    let mut backend_name = None;
    let mut vulkan_devices = Vec::new();
    let mut prompt = None;

    while let Some(arg) = args.next() {
        if parse_moe_routing_flag(&arg, &mut args, &mut moe_routing)?
            || parse_backend_flag(&arg, &mut args, &mut backend_name, &mut vulkan_devices)?
        {
            continue;
        }
        match arg.as_str() {
            "--model-dir" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--model-dir requires a path".into())
                })?;
                model_dir = Some(PathBuf::from(val));
            }
            "--raw" => {
                raw = true;
            }
            "--reasoning-effort" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig(
                        "--reasoning-effort requires off|low|high|xhigh".into(),
                    )
                })?;
                reasoning_effort = ReasoningEffort::parse(&val)?;
            }
            "--max-tokens" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--max-tokens requires an integer".into())
                })?;
                max_tokens = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --max-tokens '{val}'"))
                })?;
                if max_tokens == 0 {
                    return Err(InferError::InvalidConfig(
                        "--max-tokens must be greater than zero".into(),
                    ));
                }
            }
            "--temperature" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--temperature requires a float".into())
                })?;
                let parsed: f32 = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --temperature '{val}'"))
                })?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(InferError::InvalidConfig(
                        "--temperature must be finite and >= 0.0".into(),
                    ));
                }
                temperature = Some(parsed);
            }
            other if !other.starts_with("--") && prompt.is_none() => {
                prompt = Some(other.to_string());
            }
            other => {
                return Err(InferError::InvalidConfig(format!(
                    "unexpected argument '{other}'"
                )));
            }
        }
    }

    let prompt = prompt.ok_or_else(|| {
        InferError::InvalidConfig(
            "usage:\n  droska-infer serve [--model-dir PATH] [--listen HOST:PORT|unix:PATH] [--max-slots N] [--adapter FILE] [--backend cpu|vulkan] [--vulkan-device INDEX[,INDEX...]|NAME|auto|all] [--active-experts N] [--expert-mass-threshold F] [--min-active-experts N]\n  droska-infer train-opd --model-dir PATH --rollouts FILE --out-adapter FILE [--in-adapter FILE] --mode scalar-rkl|topk-hybrid [--fkl-weight F] [--temperature F] [--rank N] [--alpha F] [--lr F] [--max-grad-norm F] [--steps N]\n  droska-infer merge-adapter --model-dir PATH --adapter FILE --out-dir PATH [--format preserve|bf16|w8]\n  droska-infer [--model-dir PATH] [--raw] [--reasoning-effort off|low|high|xhigh] [--max-tokens N] [--temperature F] [--backend cpu|vulkan] [--vulkan-device INDEX|NAME|auto] [--active-experts N] [--expert-mass-threshold F] [--min-active-experts N] <PROMPT>"
                .into(),
        )
    })?;
    let backend = finalize_backend(backend_name, vulkan_devices, false)?;

    Ok(Command::Generate(CliArgs {
        model_dir,
        raw,
        reasoning_effort,
        max_tokens,
        temperature,
        moe_routing,
        backend,
        prompt,
    }))
}

fn parse_train_opd_args(mut args: impl Iterator<Item = String>) -> Result<Command, InferError> {
    let mut model_dir = None;
    let mut rollouts = None;
    let mut out_adapter = None;
    let mut in_adapter = None;
    let mut mode_str = None;
    let mut fkl_weight = DEFAULT_OPD_FKL_WEIGHT;
    let mut temperature = DEFAULT_OPD_TEMPERATURE;
    let mut rank = DEFAULT_OPD_RANK;
    let mut alpha = DEFAULT_OPD_ALPHA;
    let mut lr = DEFAULT_OPD_LR;
    let mut max_grad_norm = DEFAULT_OPD_MAX_GRAD_NORM;
    let mut steps = DEFAULT_OPD_STEPS;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                model_dir = Some(PathBuf::from(args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--model-dir requires a path".into())
                })?));
            }
            "--rollouts" => {
                rollouts = Some(PathBuf::from(args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--rollouts requires a path".into())
                })?));
            }
            "--out-adapter" => {
                out_adapter = Some(PathBuf::from(args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--out-adapter requires a path".into())
                })?));
            }
            "--in-adapter" => {
                in_adapter = Some(PathBuf::from(args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--in-adapter requires a path".into())
                })?));
            }
            "--mode" => {
                mode_str = Some(args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--mode requires scalar-rkl|topk-hybrid".into())
                })?);
            }
            "--fkl-weight" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--fkl-weight requires a float".into())
                })?;
                fkl_weight = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --fkl-weight '{val}'"))
                })?;
                if !fkl_weight.is_finite() || !(0.0..=1.0).contains(&fkl_weight) {
                    return Err(InferError::InvalidConfig(
                        "--fkl-weight must be finite and in [0.0, 1.0]".into(),
                    ));
                }
            }
            "--temperature" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--temperature requires a float".into())
                })?;
                temperature = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --temperature '{val}'"))
                })?;
                if !temperature.is_finite() || temperature <= 0.0 {
                    return Err(InferError::InvalidConfig(
                        "--temperature must be finite and > 0.0".into(),
                    ));
                }
            }
            "--rank" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--rank requires an integer".into())
                })?;
                rank = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --rank '{val}'"))
                })?;
                if rank == 0 {
                    return Err(InferError::InvalidConfig("--rank must be >= 1".into()));
                }
            }
            "--alpha" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--alpha requires a float".into())
                })?;
                alpha = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --alpha '{val}'"))
                })?;
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(InferError::InvalidConfig(
                        "--alpha must be finite and > 0.0".into(),
                    ));
                }
            }
            "--lr" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--lr requires a float".into())
                })?;
                lr = val
                    .parse()
                    .map_err(|_| InferError::InvalidConfig(format!("invalid --lr '{val}'")))?;
                if !lr.is_finite() || lr <= 0.0 {
                    return Err(InferError::InvalidConfig(
                        "--lr must be finite and > 0.0".into(),
                    ));
                }
            }
            "--max-grad-norm" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--max-grad-norm requires a float".into())
                })?;
                max_grad_norm = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --max-grad-norm '{val}'"))
                })?;
                if !max_grad_norm.is_finite() || max_grad_norm <= 0.0 {
                    return Err(InferError::InvalidConfig(
                        "--max-grad-norm must be finite and > 0.0".into(),
                    ));
                }
            }
            "--steps" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--steps requires an integer".into())
                })?;
                steps = val.parse().map_err(|_| {
                    InferError::InvalidConfig(format!("invalid --steps '{val}'"))
                })?;
                if steps == 0 {
                    return Err(InferError::InvalidConfig("--steps must be >= 1".into()));
                }
            }
            other => {
                return Err(InferError::InvalidConfig(format!(
                    "unexpected train-opd argument '{other}'"
                )));
            }
        }
    }

    let model_dir = model_dir
        .ok_or_else(|| InferError::InvalidConfig("train-opd requires --model-dir".into()))?;
    let rollouts = rollouts
        .ok_or_else(|| InferError::InvalidConfig("train-opd requires --rollouts".into()))?;
    let out_adapter = out_adapter
        .ok_or_else(|| InferError::InvalidConfig("train-opd requires --out-adapter".into()))?;
    let mode = match mode_str.as_deref() {
        Some("scalar-rkl") => OpdLossMode::ScalarReverseKl,
        Some("topk-hybrid") => OpdLossMode::TopKHybridKl {
            fkl_weight,
            temperature,
        },
        Some(other) => {
            return Err(InferError::InvalidConfig(format!(
                "invalid --mode '{other}', expected scalar-rkl|topk-hybrid"
            )));
        }
        None => {
            return Err(InferError::InvalidConfig(
                "train-opd requires --mode scalar-rkl|topk-hybrid".into(),
            ));
        }
    };

    Ok(Command::TrainOpd(TrainOpdArgs {
        model_dir,
        rollouts,
        out_adapter,
        in_adapter,
        mode,
        rank,
        alpha,
        lr,
        max_grad_norm,
        steps,
    }))
}

fn parse_merge_adapter_args(mut args: impl Iterator<Item = String>) -> Result<Command, InferError> {
    let mut model_dir = None;
    let mut adapter = None;
    let mut out_dir = None;
    let mut format = MergeOutputFormat::Preserve;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                model_dir = Some(PathBuf::from(args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--model-dir requires a path".into())
                })?));
            }
            "--adapter" => {
                adapter = Some(PathBuf::from(args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--adapter requires a path".into())
                })?));
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--out-dir requires a path".into())
                })?));
            }
            "--format" => {
                let val = args.next().ok_or_else(|| {
                    InferError::InvalidConfig("--format requires preserve|bf16|w8".into())
                })?;
                format = MergeOutputFormat::parse(&val)?;
            }
            other => {
                return Err(InferError::InvalidConfig(format!(
                    "unexpected merge-adapter argument '{other}'"
                )));
            }
        }
    }

    let model_dir = model_dir
        .ok_or_else(|| InferError::InvalidConfig("merge-adapter requires --model-dir".into()))?;
    let adapter = adapter
        .ok_or_else(|| InferError::InvalidConfig("merge-adapter requires --adapter".into()))?;
    let out_dir = out_dir
        .ok_or_else(|| InferError::InvalidConfig("merge-adapter requires --out-dir".into()))?;

    Ok(Command::MergeAdapter {
        model_dir,
        adapter,
        out_dir,
        format,
    })
}

fn run_train_opd(args: TrainOpdArgs) -> Result<(), InferError> {
    pool::pin_current_to_core0();
    let model = Qwen4Model::load_for_training(&args.model_dir)?;
    let vocab_size = model.config.vocab_size;
    let require_topk = matches!(args.mode, OpdLossMode::TopKHybridKl { .. });

    let reader = BufReader::new(File::open(&args.rollouts)?);
    let mut dataset: Vec<(Vec<u32>, Vec<OpdTarget>)> = Vec::new();
    let mut n_rollouts = 0usize;
    let mut n_passed = 0usize;
    let mut n_failed = 0usize;
    let mut n_tokens = 0usize;
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rollout: ScoredOpdRollout = serde_json::from_str(trimmed).map_err(|err| {
            InferError::InvalidConfig(format!(
                "invalid rollout JSON on line {}: {err}",
                line_idx + 1
            ))
        })?;
        rollout.validate()?;
        for (i, &tok) in rollout.token_ids.iter().enumerate() {
            if (tok as usize) >= vocab_size {
                return Err(InferError::InvalidConfig(format!(
                    "rollout {}: token_ids[{i}] ({tok}) >= vocab_size {vocab_size}",
                    rollout.task_id
                )));
            }
        }
        n_rollouts += 1;
        if rollout.passed {
            n_passed += 1;
        } else {
            n_failed += 1;
        }

        let mut targets = Vec::with_capacity(rollout.teacher_scores.len());
        for ts in &rollout.teacher_scores {
            targets.push(resolve_opd_target(
                &rollout.task_id,
                ts,
                require_topk,
                |gid| model.map_global_to_local(gid),
            )?);
        }
        if !targets.is_empty() {
            n_tokens += targets.len();
            dataset.push((rollout.token_ids, targets));
        }
    }

    if dataset.is_empty() {
        return Err(InferError::InvalidConfig(
            "train-opd found no scored tokens in rollouts file".into(),
        ));
    }
    eprintln!("rollouts={n_rollouts} passed={n_passed} failed={n_failed} tokens={n_tokens}");

    let mut adapter = match &args.in_adapter {
        Some(path) => Qwen4BackboneLora::load_from_file(path, &model)?,
        None => Qwen4BackboneLora::new(
            &model,
            BackboneLoraConfig {
                rank: args.rank,
                alpha: args.alpha,
                seed: 42,
                include_routed_experts: false,
            },
        ),
    };
    let mut opt = BackboneLoraOptimizer::new(&adapter);

    for step in 0..args.steps {
        opt.zero_grad(&mut adapter);
        let mut loss_sum = 0.0_f64;
        let mut total_toks = 0usize;
        for (token_ids, targets) in &dataset {
            let seq_loss = opt.accumulate_opd_sequence(
                &model,
                &mut adapter,
                token_ids,
                targets,
                args.mode,
            );
            loss_sum += (seq_loss as f64) * (targets.len() as f64);
            total_toks += targets.len();
        }
        let mean_loss = (loss_sum / (total_toks as f64)) as f32;
        if !mean_loss.is_finite() {
            return Err(InferError::InvalidConfig(format!(
                "train-opd produced non-finite loss {mean_loss} at step {}",
                step + 1
            )));
        }
        let grad_norm = opt.step(&mut adapter, args.lr, args.max_grad_norm);
        if !grad_norm.is_finite() {
            return Err(InferError::InvalidConfig(format!(
                "train-opd produced non-finite grad_norm {grad_norm} at step {}",
                step + 1
            )));
        }
        eprintln!(
            "step={}/{} loss={mean_loss:.6} grad_norm={grad_norm:.6}",
            step + 1,
            args.steps
        );
    }

    adapter.save_to_file(&args.out_adapter)?;
    Ok(())
}

fn run() -> Result<(), InferError> {
    let cmd = parse_args()?;
    let cli = match cmd {
        Command::Serve {
            model_dir,
            listen,
            max_slots,
            adapter,
            moe_routing,
            backend,
        } => {
            let model_dir = match model_dir {
                Some(dir) => dir,
                None => resolve_hf_snapshot(DEFAULT_MODEL_REPO)?,
            };
            return run_server_with_backend(
                &model_dir,
                &listen,
                max_slots,
                adapter.as_deref(),
                moe_routing,
                &backend,
            );
        }
        Command::TrainOpd(args) => return run_train_opd(args),
        Command::MergeAdapter {
            model_dir,
            adapter,
            out_dir,
            format,
        } => {
            let summary = merge_adapter_into_checkpoint(&model_dir, &adapter, &out_dir, format)?;
            eprintln!(
                "merged={} copied={} format={} shards={} bytes={} ple_base_snapshot={}",
                summary.tensors_merged,
                summary.tensors_copied,
                summary.adapter_format,
                summary.num_shards,
                summary.output_bytes,
                summary.ple_base_snapshot.as_deref().unwrap_or("none")
            );
            return Ok(());
        }
        Command::Generate(cli) => cli,
    };
    let model_dir = match cli.model_dir {
        Some(dir) => dir,
        None => resolve_hf_snapshot(DEFAULT_MODEL_REPO)?,
    };

    droska_infer::pool::pin_current_to_core0();
    let load_start = Instant::now();
    let tokenizer = Qwen4Tokenizer::load(&model_dir)?;
    let model = Qwen4Model::load_with_backend(&model_dir, &cli.backend)?;
    let load_s = load_start.elapsed().as_secs_f64();

    let prompt_tokens = if cli.raw {
        tokenizer.tokenize_segment(&cli.prompt, false)?
    } else {
        let msgs = [ChatMessage::user(cli.prompt)];
        tokenizer.encode_chat(&msgs, &[], true, cli.reasoning_effort, true)?
    };

    let sampling = SamplingConfig::qwen4_with_temperature(cli.reasoning_effort, cli.temperature);

    let mut cache = model.new_cache_with_routing(cli.moe_routing)?;
    let mut stdout = io::stdout().lock();
    let stats = generate(
        &model,
        &tokenizer,
        &mut cache,
        &prompt_tokens,
        cli.max_tokens,
        &sampling,
        |chunk| {
            let _ = stdout.write_all(chunk.as_bytes());
            let _ = stdout.flush();
        },
    )?;
    println!();

    let prefill_tps = (stats.prompt_tokens as f64) / (stats.prefill_ms / 1000.0).max(1e-9);
    let decode_tps = if stats.generated_tokens > 0 {
        (stats.generated_tokens as f64) / (stats.decode_ms / 1000.0).max(1e-9)
    } else {
        0.0
    };
    eprintln!(
        "load={load_s:.2}s | prefill={} tok ({:.2} tok/s) | decode={} tok ({:.2} tok/s)",
        stats.prompt_tokens, prefill_tps, stats.generated_tokens, decode_tps
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_flags(args: &[&str], allow_multi: bool) -> Result<InferenceBackend, InferError> {
        let mut iter = args.iter().map(|s| (*s).to_owned());
        let mut backend_name = None;
        let mut vulkan_devices = Vec::new();
        while let Some(flag) = iter.next() {
            assert!(parse_backend_flag(&flag, &mut iter, &mut backend_name, &mut vulkan_devices)?);
        }
        finalize_backend(backend_name, vulkan_devices, allow_multi)
    }

    #[test]
    fn cli_vulkan_device_flag_variants_and_validation() {
        assert_eq!(parse_flags(&[], true).unwrap(), InferenceBackend::Cpu);
        assert_eq!(
            parse_flags(&["--backend", "vulkan"], true).unwrap(),
            InferenceBackend::Vulkan {
                devices: vec!["auto".into()]
            }
        );
        assert_eq!(
            parse_flags(&["--backend", "vulkan", "--vulkan-device", "0"], false).unwrap(),
            InferenceBackend::Vulkan {
                devices: vec!["0".into()]
            }
        );
        assert_eq!(
            parse_flags(&["--backend", "vulkan", "--vulkan-device", "1,2"], true).unwrap(),
            InferenceBackend::Vulkan {
                devices: vec!["1".into(), "2".into()]
            }
        );
        assert_eq!(
            parse_flags(
                &[
                    "--backend",
                    "vulkan",
                    "--vulkan-device",
                    "1",
                    "--vulkan-device",
                    "2"
                ],
                true
            )
            .unwrap(),
            InferenceBackend::Vulkan {
                devices: vec!["1".into(), "2".into()]
            }
        );
        assert_eq!(
            parse_flags(&["--backend", "vulkan", "--vulkan-device", "all"], true).unwrap(),
            InferenceBackend::Vulkan {
                devices: vec!["all".into()]
            }
        );
        assert!(parse_flags(&["--backend", "cpu", "--vulkan-device", "0"], true).is_err());
        assert!(parse_flags(&["--backend", "vulkan", "--vulkan-device", "1,2"], false).is_err());
        assert!(parse_flags(&["--backend", "vulkan", "--vulkan-device", "all"], false).is_err());
        assert!(parse_flags(&["--backend", "vulkan", "--vulkan-device", "1,"], true).is_err());
        assert!(parse_flags(&["--backend", "vulkan", "--vulkan-device", "1,,2"], true).is_err());
        assert!(
            parse_flags(&["--backend", "vulkan", "--vulkan-device", "all,1"], true).is_err()
        );
        assert!(
            parse_flags(
                &[
                    "--backend",
                    "vulkan",
                    "--vulkan-device",
                    "all",
                    "--vulkan-device",
                    "1"
                ],
                true
            )
            .is_err()
        );
    }
}
