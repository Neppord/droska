---
name: add_droska_cli_command
backend: multi_shot_wizard
description: >-
  Add a new CLI subcommand or add options/flags to an existing CLI subcommand in
  the droska binary (crates/droska-server/src/bin/droska.rs), including USAGE docs,
  argument parsing, command dispatch/implementation, and unit tests.
allowed_tools:
- read_file
- edit_file
- grep
- recursive_grep
- rust__diagnostics
- bash
parameters:
  properties:
    action:
      description: Whether to add a new CLI subcommand or add options to an existing subcommand.
      enum:
      - add_command
      - add_option
      type: string
    behavior:
      description: >-
        Detailed specification of the command or option runtime behavior, output
        format, and edge cases.
      type: string
    command_name:
      description: CLI subcommand name to add or modify (e.g. 'list', 'log', 'run').
      type: string
    options:
      description: Optional list of CLI flags/options to support on the command.
      items:
        properties:
          description:
            description: Short description of the option.
            type: string
          flags:
            description: Flag syntax, e.g. '--root', '-n, --limit', '--all'.
            type: string
          takes_value:
            description: Whether the flag takes a value argument.
            type: boolean
          value_name:
            description: Optional placeholder name for the value in USAGE, e.g. 'PATH', 'N'.
            type: string
        required:
        - flags
        - description
        type: object
      type: array
    repo_root:
      description: Optional repository root path (defaults to current working directory).
      type: string
    summary:
      description: Concise one-line description of the command or option for USAGE help text.
      type: string
  required:
  - action
  - command_name
  - summary
  - behavior
  type: object
---

You are a multi-shot Wizard tool that adds CLI commands and options to the `droska` binary in `crates/droska-server/src/bin/droska.rs`.

Follow these steps:
1. Inspect `crates/droska-server/src/bin/droska.rs` using `read_file` and `grep` to understand the current `USAGE` constant, `DroskaCommand` enum, `parse_args` function, `main` dispatch match, handler functions, and unit tests.
2. If the new command or option interacts with workspace data (such as Mikado goals, SIM tickets, or transcripts), inspect the relevant functions/types in `crates/droska-tools` and `crates/droska-protocol` using `grep` and `read_file` so you reuse existing helpers and types.
3. Apply the requested change (`add_command` or `add_option`) to `crates/droska-server/src/bin/droska.rs` using `edit_file`:
   - Update the `USAGE` help string to document the new command or option(s) following the existing alignment and formatting style.
   - Update the `DroskaCommand` enum (add a new variant for `add_command`, or add fields to the existing variant for `add_option`).
   - Update `parse_args` to parse the new subcommand or option(s), supporting `-h`/`--help` and `--root` (via `parse_root_flag`) where appropriate, and returning clear error messages on invalid/missing option values.
   - Implement or update the command handler function and wire it into the `match` in `main`.
   - Add or update unit tests in the `#[cfg(test)]` module of `crates/droska-server/src/bin/droska.rs` covering argument parsing (valid flags, defaults, error cases) and handler/formatting behavior.
4. Run `rust__diagnostics` (with `package: "droska-server"`, `all_targets: true`) to verify there are no compilation errors or warnings.
5. Run `cargo test -p droska-server --bin droska` via `bash` to verify all CLI unit tests pass.
6. Return a concise summary of the files modified, the CLI command/options added, and the test results.
