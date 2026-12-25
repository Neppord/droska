use std::fs;
use std::io::Write;
use std::process::Command;

use droska_agent::verifier::{VerifierConfig, VerificationOutcome, run_verifier};
use droska_agent::executor::{ExecutorConfig, ExecutionOutcome, run_executor};
use droska_infer_proto::tokenizer::ReasoningEffort;
use droska_protocol::{
    Role, TicketAction, TicketOpenArgs, TicketOutput, TicketRequestRevertArgs, TicketStatus, TicketToolCall,
};
use droska_store::ticket;

#[test]
#[ignore]
fn real_qwen4_executor_execute_and_revert_e2e() {
    let dir = std::env::temp_dir().join(format!("droska-executor-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let dir_str = dir.to_string_lossy().into_owned();
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "init", "-q"])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "config", "user.email", "e2e@droska.local"])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "config", "user.name", "Droska E2E"])
            .status()
            .unwrap()
            .success()
    );

    fs::write(dir.join("hello.txt"), "hello world\n").unwrap();
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "add", "hello.txt"])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "commit", "-q", "-m", "init"])
            .status()
            .unwrap()
            .success()
    );

    let opened = match ticket::dispatch(
        Role::Requester,
        &TicketAction::Open(TicketOpenArgs {
            root: dir_str.clone(),
            subject: "Replace world with droska in hello.txt".to_owned(),
            rationale: "Update greeting from world to droska in hello.txt.".to_owned(),
            tool_call: None,
            predicted_outcome: "hello.txt contains 'hello droska'".to_owned(),
            parents: None,
            model: None,
        }),
    )
    .unwrap()
    {
        TicketOutput::Open(t) => t,
        other => panic!("unexpected Open output: {other:?}"),
    };

    let cfg = ExecutorConfig {
        root: dir.clone(),
        ticket_id: None,
        model_dir: None,
        openai: None,
        reasoning_effort: ReasoningEffort::High,
        max_tokens: 512,
        temperature: None,
    };

    let outcome = run_executor(&cfg, &mut |chunk| {
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(chunk.as_bytes());
        let _ = err.flush();
    })
    .unwrap();
    eprintln!();

    match &outcome {
        ExecutionOutcome::Executed {
            ticket,
            bash_command,
            bash_exit_code,
            diff_stat,
        } => {
            eprintln!("Executed ticket {} cmd={bash_command:?} exit={bash_exit_code}\n{diff_stat}", ticket.id);
            assert_eq!(ticket.id, opened.id);
            assert_eq!(ticket.status, TicketStatus::AwaitingVerification);
            assert_eq!(*bash_exit_code, 0);
            let summary = ticket.execution_summary.as_deref().unwrap();
            eprintln!("{summary}");
            assert!(summary.contains("### Command"));
            assert!(summary.contains("### Exit Code"));
            assert!(summary.contains("`0`"));
            assert!(summary.contains("### Git Diff Stat"));
            assert!(summary.contains("hello.txt"));
            assert!(summary.contains("### Stdout"));
            assert!(summary.contains("### Stderr"));
        }
        other => panic!("expected Executed, got {other:?}"),
    }

    assert_eq!(
        fs::read_to_string(dir.join("hello.txt")).unwrap(),
        "hello droska\n"
    );

    ticket::dispatch(
        Role::Verifier,
        &TicketAction::RequestRevert(TicketRequestRevertArgs {
            root: dir_str,
            id: opened.id.clone(),
            observed_outcome: "test revert path".to_owned(),
            failure_hypothesis: "verifying deterministic snapshot restoration".to_owned(),
        }),
    )
    .unwrap();

    let rev = run_executor(&cfg, &mut |_| {}).unwrap();
    match rev {
        ExecutionOutcome::Reverted {
            ticket,
            revert_summary,
        } => {
            eprintln!("Reverted ticket {}: {revert_summary}", ticket.id);
            assert_eq!(ticket.status, TicketStatus::Reverted);
        }
        other => panic!("expected Reverted, got {other:?}"),
    }

    assert_eq!(
        fs::read_to_string(dir.join("hello.txt")).unwrap(),
        "hello world\n"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[ignore]
fn real_qwen4_touch_file_agents_md_e2e() {
    let dir = std::env::temp_dir().join(format!("droska-touch-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let dir_str = dir.to_string_lossy().into_owned();
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "init", "-q"])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "config", "user.email", "e2e@droska.local"])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "config", "user.name", "Droska E2E"])
            .status()
            .unwrap()
            .success()
    );

    fs::write(dir.join("README.md"), "# Demo Repo\n").unwrap();
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "add", "README.md"])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("git")
            .args(["-C", &dir_str, "commit", "-q", "-m", "init"])
            .status()
            .unwrap()
            .success()
    );

    let opened = match ticket::dispatch(
        Role::Requester,
        &TicketAction::Open(TicketOpenArgs {
            root: dir_str.clone(),
            subject: "Add an empty AGENTS.md file".to_owned(),
            rationale:
                "This is so that we have a place to put instructions for agents working in the repository."
                    .to_owned(),
            tool_call: Some(TicketToolCall {
                tool: "touch_file".to_owned(),
                args: serde_json::json!({ "path": "AGENTS.md" }),
            }),
            predicted_outcome:
                "An empty AGENTS.md file should be created with no other changes to the repository or environment."
                    .to_owned(),
            parents: None,
            model: None,
        }),
    )
    .unwrap()
    {
        TicketOutput::Open(t) => t,
        other => panic!("unexpected Open output: {other:?}"),
    };

    let cfg = ExecutorConfig {
        root: dir.clone(),
        ticket_id: Some(opened.id.clone()),
        model_dir: None,
        openai: None,
        reasoning_effort: ReasoningEffort::High,
        max_tokens: 512,
        temperature: None,
    };

    let outcome = run_executor(&cfg, &mut |chunk| {
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(chunk.as_bytes());
        let _ = err.flush();
    })
    .unwrap();
    eprintln!();

    match &outcome {
        ExecutionOutcome::Executed {
            ticket,
            bash_command,
            bash_exit_code,
            diff_stat,
        } => {
            eprintln!("Executed touch_file ticket {} cmd={bash_command:?} exit={bash_exit_code}\n{diff_stat}", ticket.id);
            assert_eq!(ticket.id, opened.id);
            assert_eq!(ticket.status, TicketStatus::AwaitingVerification);
            assert_eq!(*bash_exit_code, 0);
            let summary = ticket.execution_summary.as_deref().unwrap();
            eprintln!("{summary}");
            assert!(summary.contains("AGENTS.md"));
        }
        other => panic!("expected Executed, got {other:?}"),
    }

    assert_eq!(fs::read_to_string(dir.join("AGENTS.md")).unwrap(), "");
    assert_eq!(fs::read_to_string(dir.join("README.md")).unwrap(), "# Demo Repo\n");

    ticket::dispatch(
        Role::Verifier,
        &TicketAction::RequestRevert(TicketRequestRevertArgs {
            root: dir_str,
            id: opened.id.clone(),
            observed_outcome: "Verified empty AGENTS.md creation; testing revert".to_owned(),
            failure_hypothesis: "Exercise deterministic revert on touch_file".to_owned(),
        }),
    )
    .unwrap();

    let rev = run_executor(&cfg, &mut |_| {}).unwrap();
    match rev {
        ExecutionOutcome::Reverted {
            ticket,
            revert_summary,
        } => {
            eprintln!("Reverted touch_file ticket {}: {revert_summary}", ticket.id);
            assert_eq!(ticket.status, TicketStatus::Reverted);
        }
        other => panic!("expected Reverted, got {other:?}"),
    }

    assert!(!dir.join("AGENTS.md").exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[ignore]
fn real_qwen4_touch_file_executor_and_review_e2e() {
    let dir = std::env::temp_dir().join(format!("droska-executor-review-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let dir_str = dir.to_string_lossy().into_owned();
    for git_args in [
        vec!["init", "-q"],
        vec!["config", "user.email", "e2e@droska.local"],
        vec!["config", "user.name", "Droska E2E"],
    ] {
        assert!(
            Command::new("git")
                .args(["-C", &dir_str])
                .args(git_args)
                .status()
                .unwrap()
                .success()
        );
    }

    fs::write(dir.join("README.md"), "# Demo Repo\n").unwrap();
    for git_args in [vec!["add", "README.md"], vec!["commit", "-q", "-m", "init"]] {
        assert!(
            Command::new("git")
                .args(["-C", &dir_str])
                .args(git_args)
                .status()
                .unwrap()
                .success()
        );
    }

    let opened = match ticket::dispatch(
        Role::Requester,
        &TicketAction::Open(TicketOpenArgs {
            root: dir_str,
            subject: "Add an empty AGENTS.md file".to_owned(),
            rationale:
                "This is so that we have a place to put instructions for agents working in the repository."
                    .to_owned(),
            tool_call: Some(TicketToolCall {
                tool: "touch_file".to_owned(),
                args: serde_json::json!({ "path": "AGENTS.md" }),
            }),
            predicted_outcome:
                "An empty AGENTS.md file should be created with no other changes to the repository or environment."
                    .to_owned(),
            parents: None,
            model: None,
        }),
    )
    .unwrap()
    {
        TicketOutput::Open(t) => t,
        other => panic!("unexpected Open output: {other:?}"),
    };

    let woot_cfg = ExecutorConfig {
        root: dir.clone(),
        ticket_id: Some(opened.id.clone()),
        model_dir: None,
        openai: None,
        reasoning_effort: ReasoningEffort::High,
        max_tokens: 512,
        temperature: None,
    };
    let woot_out = run_executor(&woot_cfg, &mut |chunk| {
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(chunk.as_bytes());
        let _ = err.flush();
    })
    .unwrap();
    eprintln!();
    assert!(matches!(woot_out, ExecutionOutcome::Executed { .. }));

    let review_cfg = VerifierConfig {
        root: dir.clone(),
        ticket_id: Some(opened.id.clone()),
        model_dir: None,
        openai: None,
        reasoning_effort: ReasoningEffort::High,
        max_tokens: 512,
        temperature: None,
    };
    let review_out = run_verifier(&review_cfg, &mut |chunk| {
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(chunk.as_bytes());
        let _ = err.flush();
    })
    .unwrap();
    eprintln!();
    match review_out {
        VerificationOutcome::Kept { ticket, turns } => {
            eprintln!("Kept ticket {} after {turns} review turn(s)", ticket.id);
            assert_eq!(ticket.id, opened.id);
            assert_eq!(ticket.status, TicketStatus::Kept);
        }
        other => panic!("expected Kept, got {other:?}"),
    }

    assert_eq!(fs::read_to_string(dir.join("AGENTS.md")).unwrap(), "");
    assert_eq!(ticket::worktree_status(&dir).unwrap(), "");

    let _ = fs::remove_dir_all(&dir);
}
