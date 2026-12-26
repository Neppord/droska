#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    Rust,
    Python,
    JavaScript,
    TypeScript,
    Json,
    Toml,
    Yaml,
    Shell,
    Html,
    Css,
    Markdown,
    CFamily,
    Dockerfile,
    Sql,
    Plain,
}

impl Language {
    pub fn label(self) -> &'static str {
        match self {
            Self::Rust => "Rust",
            Self::Python => "Python",
            Self::JavaScript => "JavaScript",
            Self::TypeScript => "TypeScript",
            Self::Json => "JSON",
            Self::Toml => "TOML",
            Self::Yaml => "YAML",
            Self::Shell => "Shell",
            Self::Html => "HTML",
            Self::Css => "CSS",
            Self::Markdown => "Markdown",
            Self::CFamily => "C / GLSL",
            Self::Dockerfile => "Dockerfile",
            Self::Sql => "SQL",
            Self::Plain => "Plain",
        }
    }

    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn indent(self) -> &'static str {
        match self {
            Self::Rust | Self::Python | Self::CFamily | Self::Shell | Self::Sql => "    ",
            Self::JavaScript
            | Self::TypeScript
            | Self::Json
            | Self::Toml
            | Self::Yaml
            | Self::Html
            | Self::Css
            | Self::Markdown
            | Self::Dockerfile
            | Self::Plain => "  ",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Plain,
    Keyword,
    Type,
    Function,
    String,
    Number,
    Comment,
    Macro,
    Attribute,
    Key,
    Tag,
    Heading,
    Operator,
    Punct,
}

impl TokenKind {
    pub fn css_class(self) -> Option<&'static str> {
        match self {
            Self::Plain => None,
            Self::Keyword => Some("tok-kw"),
            Self::Type => Some("tok-type"),
            Self::Function => Some("tok-fn"),
            Self::String => Some("tok-str"),
            Self::Number => Some("tok-num"),
            Self::Comment => Some("tok-comment"),
            Self::Macro => Some("tok-macro"),
            Self::Attribute => Some("tok-attr"),
            Self::Key => Some("tok-key"),
            Self::Tag => Some("tok-tag"),
            Self::Heading => Some("tok-heading"),
            Self::Operator => Some("tok-op"),
            Self::Punct => Some("tok-punct"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
}

pub fn detect_language(path: &str) -> Language {
    let filename = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let lower_name = filename.to_ascii_lowercase();

    match lower_name.as_str() {
        "cargo.lock" => return Language::Toml,
        "dockerfile" => return Language::Dockerfile,
        "makefile" | "gnumakefile" => return Language::Shell,
        ".gitignore" | ".gitattributes" => return Language::Plain,
        _ => {}
    }
    if lower_name.ends_with(".dockerfile") {
        return Language::Dockerfile;
    }
    if lower_name.ends_with(".mk") {
        return Language::Shell;
    }

    let Some((_, ext)) = lower_name.rsplit_once('.') else {
        return Language::Plain;
    };

    detect_by_tag(ext)
}

fn detect_by_tag(ext: &str) -> Language {
    match ext.trim().to_ascii_lowercase().as_str() {
        "rs" | "rust" => Language::Rust,
        "py" | "pyi" | "python" => Language::Python,
        "js" | "mjs" | "cjs" | "jsx" | "javascript" => Language::JavaScript,
        "ts" | "tsx" | "mts" | "cts" | "typescript" => Language::TypeScript,
        "json" | "jsonc" | "jsonl" => Language::Json,
        "toml" => Language::Toml,
        "yml" | "yaml" => Language::Yaml,
        "sh" | "bash" | "zsh" | "shell" => Language::Shell,
        "html" | "htm" | "xml" | "svg" => Language::Html,
        "css" | "scss" => Language::Css,
        "md" | "markdown" => Language::Markdown,
        "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "hh" | "comp" | "vert" | "frag" | "glsl" => {
            Language::CFamily
        }
        "dockerfile" | "docker" => Language::Dockerfile,
        "sql" => Language::Sql,
        _ => Language::Plain,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LexerState {
    Normal,
    BlockComment { depth: usize },
    RawString { hashes: usize },
    TripleString { quote: char },
    TemplateString,
    HtmlComment,
    MarkdownFrontmatter,
    MarkdownFence { lang: Language, inner: Box<LexerState> },
}

fn push_tok(out: &mut Vec<Token>, kind: TokenKind, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.kind == kind
    {
        last.text.push_str(text);
        return;
    }
    out.push(Token {
        kind,
        text: text.to_owned(),
    });
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_pascal_type(ident: &str) -> bool {
    let mut chars = ident.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_uppercase() && ident.chars().any(|c| c.is_ascii_lowercase())
}

fn next_non_ws_byte(s: &str, mut i: usize) -> Option<u8> {
    let bytes = s.as_bytes();
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    bytes.get(i).copied()
}

fn next_char_len(s: &str, i: usize) -> usize {
    s[i..].chars().next().map_or(0, char::len_utf8)
}

fn consume_number(s: &str, start: usize, allow_hex: bool, allow_rust_suffix: bool) -> usize {
    let bytes = s.as_bytes();
    let mut i = start;
    if allow_hex && bytes[i] == b'0' && i + 1 < bytes.len() {
        match bytes[i + 1] {
            b'x' | b'X' => {
                i += 2;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            b'b' | b'B' => {
                i += 2;
                while i < bytes.len() && matches!(bytes[i], b'0' | b'1' | b'_') {
                    i += 1;
                }
            }
            b'o' | b'O' => {
                i += 2;
                while i < bytes.len() && (matches!(bytes[i], b'0'..=b'7' | b'_')) {
                    i += 1;
                }
            }
            _ => {
                i = consume_decimal_float(bytes, i);
            }
        }
    } else {
        i = consume_decimal_float(bytes, i);
    }
    if allow_rust_suffix && i < bytes.len() && is_ident_start(bytes[i]) {
        while i < bytes.len() && is_ident_cont(bytes[i]) {
            i += 1;
        }
    }
    i
}

fn consume_decimal_float(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        let exp_start = i;
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        if i < bytes.len() && bytes[i].is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        } else {
            i = exp_start;
        }
    }
    i
}

fn consume_quoted(s: &str, start: usize, quote: u8) -> usize {
    let bytes = s.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1;
            if i < bytes.len() {
                i += next_char_len(s, i);
            }
            continue;
        }
        if bytes[i] == quote {
            return i + 1;
        }
        i += next_char_len(s, i);
    }
    bytes.len()
}

pub fn highlight_lines(lang: Language, content: &str) -> Vec<Vec<Token>> {
    let mut state = LexerState::Normal;
    content
        .split('\n')
        .enumerate()
        .map(|(line_idx, line)| highlight_single_line(lang, line_idx, line, &mut state))
        .collect()
}

fn highlight_single_line(
    lang: Language,
    line_idx: usize,
    line: &str,
    state: &mut LexerState,
) -> Vec<Token> {
    if line.is_empty() {
        return Vec::new();
    }
    match lang {
        Language::Rust => lex_rust(line, state),
        Language::Python => lex_python(line, state),
        Language::JavaScript | Language::TypeScript => lex_js_ts(line, state, lang == Language::TypeScript),
        Language::Json => lex_json(line, state),
        Language::Toml => lex_toml(line, state),
        Language::Yaml => lex_yaml(line),
        Language::Shell => lex_shell(line, false),
        Language::Dockerfile => lex_shell(line, true),
        Language::Html => lex_html(line, state),
        Language::Css => lex_css(line, state),
        Language::Markdown => lex_markdown(line_idx, line, state),
        Language::CFamily => lex_c_family(line, state),
        Language::Sql => lex_sql(line, state),
        Language::Plain => vec![Token {
            kind: TokenKind::Plain,
            text: line.to_owned(),
        }],
    }
}

fn consume_block_comment(
    line: &str,
    start: usize,
    state: &mut LexerState,
    nested: bool,
    out: &mut Vec<Token>,
) -> usize {
    let bytes = line.as_bytes();
    let mut i = start;
    let mut depth = match *state {
        LexerState::BlockComment { depth } => depth,
        _ => {
            i += 2;
            1
        }
    };
    while i < bytes.len() {
        if nested && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
            depth -= 1;
            i += 2;
            if depth == 0 {
                *state = LexerState::Normal;
                push_tok(out, TokenKind::Comment, &line[start..i]);
                return i;
            }
            continue;
        }
        i += next_char_len(line, i);
    }
    *state = LexerState::BlockComment { depth };
    push_tok(out, TokenKind::Comment, &line[start..bytes.len()]);
    bytes.len()
}

fn consume_raw_rust_string(
    line: &str,
    start: usize,
    hashes: usize,
    state: &mut LexerState,
    out: &mut Vec<Token>,
) -> usize {
    let bytes = line.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let mut h = 0usize;
            while i + 1 + h < bytes.len() && bytes[i + 1 + h] == b'#' && h < hashes {
                h += 1;
            }
            if h == hashes {
                let end = i + 1 + h;
                *state = LexerState::Normal;
                push_tok(out, TokenKind::String, &line[start..end]);
                return end;
            }
        }
        i += next_char_len(line, i);
    }
    *state = LexerState::RawString { hashes };
    push_tok(out, TokenKind::String, &line[start..bytes.len()]);
    bytes.len()
}

fn try_rust_raw_string_prefix(bytes: &[u8], i: usize) -> Option<(usize, usize)> {
    let after_prefix = if bytes[i] == b'r' {
        i + 1
    } else if matches!(bytes[i], b'b' | b'c') && i + 1 < bytes.len() && bytes[i + 1] == b'r' {
        i + 2
    } else {
        return None;
    };
    let mut j = after_prefix;
    while j < bytes.len() && bytes[j] == b'#' {
        j += 1;
    }
    if j < bytes.len() && bytes[j] == b'"' {
        Some((j + 1, j - after_prefix))
    } else {
        None
    }
}

fn is_rust_keyword(word: &str) -> bool {
    matches!(
        word,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "union"
    )
}

fn is_rust_type(word: &str) -> bool {
    matches!(
        word,
        "bool"
            | "char"
            | "f32"
            | "f64"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "str"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "Self"
            | "Option"
            | "Result"
            | "Vec"
            | "String"
            | "Box"
            | "Arc"
            | "Rc"
            | "Mutex"
            | "RwLock"
            | "Path"
            | "PathBuf"
            | "HashMap"
            | "HashSet"
            | "BTreeMap"
            | "BTreeSet"
            | "Cow"
    ) || is_pascal_type(word)
}

fn lex_rust(line: &str, state: &mut LexerState) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut prev_word_is_fn = false;

    match *state {
        LexerState::BlockComment { .. } => {
            i = consume_block_comment(line, 0, state, true, &mut out);
        }
        LexerState::RawString { hashes } => {
            i = consume_raw_rust_string(line, 0, hashes, state, &mut out);
        }
        _ => {}
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i = consume_block_comment(line, i, state, true, &mut out);
            continue;
        }
        if b == b'#'
            && (i + 1 < bytes.len() && bytes[i + 1] == b'['
                || (i + 2 < bytes.len() && bytes[i + 1] == b'!' && bytes[i + 2] == b'['))
        {
            let mut j = if bytes[i + 1] == b'!' { i + 3 } else { i + 2 };
            let mut depth = 1usize;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    b'"' => {
                        j = consume_quoted(line, j, b'"');
                        continue;
                    }
                    _ => {}
                }
                j += next_char_len(line, j);
            }
            push_tok(&mut out, TokenKind::Attribute, &line[i..j]);
            i = j;
            continue;
        }
        if let Some((content_start, hashes)) = try_rust_raw_string_prefix(bytes, i) {
            push_tok(&mut out, TokenKind::String, &line[i..content_start]);
            i = consume_raw_rust_string(line, content_start, hashes, state, &mut out);
            continue;
        }
        if b == b'"' || (matches!(b, b'b' | b'c') && i + 1 < bytes.len() && bytes[i + 1] == b'"') {
            let q_pos = if b == b'"' { i } else { i + 1 };
            let end = consume_quoted(line, q_pos, b'"');
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            continue;
        }
        if b == b'\'' || (b == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'\'') {
            let q_pos = if b == b'\'' { i } else { i + 1 };
            if q_pos + 1 < bytes.len() && is_ident_start(bytes[q_pos + 1]) && b == b'\'' {
                let mut j = q_pos + 1;
                while j < bytes.len() && is_ident_cont(bytes[j]) {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\'' {
                    push_tok(&mut out, TokenKind::String, &line[i..=j]);
                    i = j + 1;
                    continue;
                }
                push_tok(&mut out, TokenKind::Type, &line[i..j]);
                i = j;
                continue;
            }
            let end = consume_quoted(line, q_pos, b'\'');
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            continue;
        }
        if b.is_ascii_digit() {
            let end = consume_number(line, i, true, true);
            push_tok(&mut out, TokenKind::Number, &line[i..end]);
            i = end;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < bytes.len() && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let word = &line[i..j];
            if j < bytes.len() && bytes[j] == b'!' && !matches!(bytes.get(j + 1), Some(b'=')) {
                push_tok(&mut out, TokenKind::Macro, &line[i..=j]);
                i = j + 1;
                continue;
            }
            let kind = if prev_word_is_fn {
                TokenKind::Function
            } else if is_rust_keyword(word) {
                TokenKind::Keyword
            } else if is_rust_type(word) {
                TokenKind::Type
            } else if next_non_ws_byte(line, j) == Some(b'(') {
                TokenKind::Function
            } else {
                TokenKind::Plain
            };
            prev_word_is_fn = word == "fn";
            push_tok(&mut out, kind, word);
            i = j;
            continue;
        }
        if !b.is_ascii_whitespace() {
            prev_word_is_fn = false;
        }
        let step = next_char_len(line, i);
        let kind = classify_punct_or_op(b);
        push_tok(&mut out, kind, &line[i..i + step]);
        i += step;
    }

    out
}

fn consume_triple_string(
    line: &str,
    start: usize,
    quote: char,
    state: &mut LexerState,
    out: &mut Vec<Token>,
) -> usize {
    let bytes = line.as_bytes();
    let qb = quote as u8;
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1;
            if i < bytes.len() {
                i += next_char_len(line, i);
            }
            continue;
        }
        if i + 2 < bytes.len() && bytes[i] == qb && bytes[i + 1] == qb && bytes[i + 2] == qb {
            let end = i + 3;
            *state = LexerState::Normal;
            push_tok(out, TokenKind::String, &line[start..end]);
            return end;
        }
        i += next_char_len(line, i);
    }
    *state = LexerState::TripleString { quote };
    push_tok(out, TokenKind::String, &line[start..bytes.len()]);
    bytes.len()
}

fn is_python_keyword(word: &str) -> bool {
    matches!(
        word,
        "and" | "as"
            | "assert"
            | "async"
            | "await"
            | "break"
            | "class"
            | "continue"
            | "def"
            | "del"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "from"
            | "global"
            | "if"
            | "import"
            | "in"
            | "is"
            | "lambda"
            | "match"
            | "case"
            | "nonlocal"
            | "not"
            | "or"
            | "pass"
            | "raise"
            | "return"
            | "try"
            | "while"
            | "with"
            | "yield"
            | "True"
            | "False"
            | "None"
            | "self"
            | "cls"
    )
}

fn lex_python(line: &str, state: &mut LexerState) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut prev_word_is_def_or_class = false;

    if let LexerState::TripleString { quote } = *state {
        i = consume_triple_string(line, 0, quote, state, &mut out);
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if b == b'@' && (i == 0 || line[..i].bytes().all(|c| c.is_ascii_whitespace())) {
            let mut j = i + 1;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'.') {
                j += 1;
            }
            push_tok(&mut out, TokenKind::Attribute, &line[i..j]);
            i = j;
            continue;
        }
        if matches!(b, b'r' | b'R' | b'f' | b'F' | b'b' | b'B' | b'u' | b'U')
            && i + 1 < bytes.len()
        {
            let mut j = i;
            while j < bytes.len()
                && j - i < 2
                && matches!(
                    bytes[j],
                    b'r' | b'R' | b'f' | b'F' | b'b' | b'B' | b'u' | b'U'
                )
            {
                j += 1;
            }
            if j < bytes.len() && matches!(bytes[j], b'"' | b'\'') {
                let q = bytes[j];
                if j + 2 < bytes.len() && bytes[j + 1] == q && bytes[j + 2] == q {
                    push_tok(&mut out, TokenKind::String, &line[i..j + 3]);
                    i = consume_triple_string(line, j + 3, q as char, state, &mut out);
                    prev_word_is_def_or_class = false;
                    continue;
                }
                let end = consume_quoted(line, j, q);
                push_tok(&mut out, TokenKind::String, &line[i..end]);
                i = end;
                prev_word_is_def_or_class = false;
                continue;
            }
        }
        if matches!(b, b'"' | b'\'') {
            if i + 2 < bytes.len() && bytes[i + 1] == b && bytes[i + 2] == b {
                push_tok(&mut out, TokenKind::String, &line[i..i + 3]);
                i = consume_triple_string(line, i + 3, b as char, state, &mut out);
                prev_word_is_def_or_class = false;
                continue;
            }
            let end = consume_quoted(line, i, b);
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            prev_word_is_def_or_class = false;
            continue;
        }
        if b.is_ascii_digit() {
            let end = consume_number(line, i, true, false);
            push_tok(&mut out, TokenKind::Number, &line[i..end]);
            i = end;
            prev_word_is_def_or_class = false;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < bytes.len() && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let word = &line[i..j];
            let kind = if prev_word_is_def_or_class {
                if is_pascal_type(word) {
                    TokenKind::Type
                } else {
                    TokenKind::Function
                }
            } else if is_python_keyword(word) {
                TokenKind::Keyword
            } else if is_pascal_type(word) {
                TokenKind::Type
            } else if next_non_ws_byte(line, j) == Some(b'(') {
                TokenKind::Function
            } else {
                TokenKind::Plain
            };
            prev_word_is_def_or_class = matches!(word, "def" | "class");
            push_tok(&mut out, kind, word);
            i = j;
            continue;
        }
        if !b.is_ascii_whitespace() {
            prev_word_is_def_or_class = false;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn consume_template_string(
    line: &str,
    start: usize,
    state: &mut LexerState,
    out: &mut Vec<Token>,
) -> usize {
    let bytes = line.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1;
            if i < bytes.len() {
                i += next_char_len(line, i);
            }
            continue;
        }
        if bytes[i] == b'`' {
            let end = i + 1;
            *state = LexerState::Normal;
            push_tok(out, TokenKind::String, &line[start..end]);
            return end;
        }
        i += next_char_len(line, i);
    }
    *state = LexerState::TemplateString;
    push_tok(out, TokenKind::String, &line[start..bytes.len()]);
    bytes.len()
}

fn is_js_keyword(word: &str, is_ts: bool) -> bool {
    let common = matches!(
        word,
        "async"
            | "await"
            | "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "continue"
            | "default"
            | "delete"
            | "do"
            | "else"
            | "export"
            | "extends"
            | "false"
            | "finally"
            | "for"
            | "from"
            | "function"
            | "if"
            | "import"
            | "in"
            | "instanceof"
            | "let"
            | "new"
            | "null"
            | "of"
            | "return"
            | "static"
            | "super"
            | "switch"
            | "this"
            | "throw"
            | "true"
            | "try"
            | "typeof"
            | "undefined"
            | "var"
            | "void"
            | "while"
            | "yield"
    );
    common
        || (is_ts
            && matches!(
                word,
                "as" | "declare"
                    | "enum"
                    | "implements"
                    | "interface"
                    | "keyof"
                    | "namespace"
                    | "private"
                    | "protected"
                    | "public"
                    | "readonly"
                    | "satisfies"
                    | "type"
            ))
}

fn lex_js_ts(line: &str, state: &mut LexerState, is_ts: bool) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    match *state {
        LexerState::BlockComment { .. } => {
            i = consume_block_comment(line, 0, state, false, &mut out);
        }
        LexerState::TemplateString => {
            i = consume_template_string(line, 0, state, &mut out);
        }
        _ => {}
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i = consume_block_comment(line, i, state, false, &mut out);
            continue;
        }
        if b == b'`' {
            push_tok(&mut out, TokenKind::String, "`");
            i = consume_template_string(line, i + 1, state, &mut out);
            continue;
        }
        if matches!(b, b'"' | b'\'') {
            let end = consume_quoted(line, i, b);
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            continue;
        }
        if b == b'@' && i + 1 < bytes.len() && is_ident_start(bytes[i + 1]) {
            let mut j = i + 2;
            while j < bytes.len() && is_ident_cont(bytes[j]) {
                j += 1;
            }
            push_tok(&mut out, TokenKind::Attribute, &line[i..j]);
            i = j;
            continue;
        }
        if b.is_ascii_digit() {
            let end = consume_number(line, i, true, false);
            push_tok(&mut out, TokenKind::Number, &line[i..end]);
            i = end;
            continue;
        }
        if is_ident_start(b) || b == b'$' {
            let mut j = i + 1;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'$') {
                j += 1;
            }
            let word = &line[i..j];
            let kind = if is_js_keyword(word, is_ts) {
                TokenKind::Keyword
            } else if (is_ts
                && matches!(
                    word,
                    "string" | "number" | "boolean" | "any" | "unknown" | "never" | "bigint"
                ))
                || is_pascal_type(word)
            {
                TokenKind::Type
            } else if next_non_ws_byte(line, j) == Some(b'(') {
                TokenKind::Function
            } else {
                TokenKind::Plain
            };
            push_tok(&mut out, kind, word);
            i = j;
            continue;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn lex_json(line: &str, state: &mut LexerState) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    if matches!(*state, LexerState::BlockComment { .. }) {
        i = consume_block_comment(line, 0, state, false, &mut out);
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i = consume_block_comment(line, i, state, false, &mut out);
            continue;
        }
        if b == b'"' {
            let end = consume_quoted(line, i, b'"');
            let kind = if next_non_ws_byte(line, end) == Some(b':') {
                TokenKind::Key
            } else {
                TokenKind::String
            };
            push_tok(&mut out, kind, &line[i..end]);
            i = end;
            continue;
        }
        if b.is_ascii_digit()
            || (b == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let num_start = if b == b'-' { i + 1 } else { i };
            let end = consume_number(line, num_start, false, false);
            push_tok(&mut out, TokenKind::Number, &line[i..end]);
            i = end;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < bytes.len() && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let word = &line[i..j];
            let kind = if matches!(word, "true" | "false" | "null") {
                TokenKind::Keyword
            } else {
                TokenKind::Plain
            };
            push_tok(&mut out, kind, word);
            i = j;
            continue;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn lex_toml(line: &str, state: &mut LexerState) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    if let LexerState::TripleString { quote } = *state {
        i = consume_triple_string(line, 0, quote, state, &mut out);
    }

    let trimmed = line.trim_start();
    if i == 0 && trimmed.starts_with('[') {
        let lead = line.len() - trimmed.len();
        if lead > 0 {
            push_tok(&mut out, TokenKind::Plain, &line[..lead]);
        }
        let mut j = lead;
        let close = if trimmed.starts_with("[[") { "]]" } else { "]" };
        if let Some(rel_end) = line[j..].find(close) {
            let end = j + rel_end + close.len();
            push_tok(&mut out, TokenKind::Heading, &line[j..end]);
            j = end;
        }
        if j < bytes.len() {
            let rest_trim = line[j..].trim_start();
            let ws_end = line.len() - rest_trim.len();
            if ws_end > j {
                push_tok(&mut out, TokenKind::Plain, &line[j..ws_end]);
            }
            if rest_trim.starts_with('#') {
                push_tok(&mut out, TokenKind::Comment, &line[ws_end..]);
            } else {
                push_tok(&mut out, TokenKind::Plain, &line[ws_end..]);
            }
        }
        return out;
    }

    let mut seen_eq = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if matches!(b, b'"' | b'\'') {
            if i + 2 < bytes.len() && bytes[i + 1] == b && bytes[i + 2] == b {
                push_tok(&mut out, TokenKind::String, &line[i..i + 3]);
                i = consume_triple_string(line, i + 3, b as char, state, &mut out);
                continue;
            }
            let end = consume_quoted(line, i, b);
            let kind = if !seen_eq && next_non_ws_byte(line, end) == Some(b'=') {
                TokenKind::Key
            } else {
                TokenKind::String
            };
            push_tok(&mut out, kind, &line[i..end]);
            i = end;
            continue;
        }
        if b == b'=' {
            seen_eq = true;
            push_tok(&mut out, TokenKind::Operator, "=");
            i += 1;
            continue;
        }
        if seen_eq && (b.is_ascii_digit() || (b == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())) {
            let mut j = i + 1;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric()
                    || matches!(bytes[j], b'_' | b'.' | b'-' | b':' | b'+' | b'Z'))
            {
                j += 1;
            }
            push_tok(&mut out, TokenKind::Number, &line[i..j]);
            i = j;
            continue;
        }
        if is_ident_start(b) || (!seen_eq && b.is_ascii_alphanumeric()) {
            let mut j = i + 1;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            let word = &line[i..j];
            let kind = if !seen_eq {
                TokenKind::Key
            } else if matches!(word, "true" | "false") {
                TokenKind::Keyword
            } else {
                TokenKind::Plain
            };
            push_tok(&mut out, kind, word);
            i = j;
            continue;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn lex_yaml(line: &str) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let trimmed = line.trim_start();
    let lead = line.len() - trimmed.len();
    if lead > 0 {
        push_tok(&mut out, TokenKind::Plain, &line[..lead]);
    }
    if matches!(trimmed, "---" | "...")
        || trimmed.starts_with("--- ")
        || trimmed.starts_with("... ")
    {
        push_tok(&mut out, TokenKind::Heading, trimmed);
        return out;
    }
    if trimmed.starts_with('#') {
        push_tok(&mut out, TokenKind::Comment, trimmed);
        return out;
    }

    let mut i = lead;
    if trimmed.starts_with("- ") || trimmed == "-" {
        push_tok(&mut out, TokenKind::Operator, "-");
        i += 1;
        while i < bytes.len() && bytes[i] == b' ' {
            push_tok(&mut out, TokenKind::Plain, " ");
            i += 1;
        }
    }

    if i < bytes.len() {
        let rest = &line[i..];
        if !rest.starts_with('#')
            && !rest.starts_with('"')
            && !rest.starts_with('\'')
            && let Some(colon_rel) = rest.find(':')
        {
            let after_colon = colon_rel + 1;
            let valid_key_sep =
                after_colon == rest.len() || rest.as_bytes()[after_colon].is_ascii_whitespace();
            let key_part = &rest[..colon_rel];
            if valid_key_sep && !key_part.is_empty() && !key_part.contains(" #") {
                push_tok(&mut out, TokenKind::Key, key_part);
                push_tok(&mut out, TokenKind::Punct, ":");
                i += after_colon;
            }
        }
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if matches!(b, b'"' | b'\'') {
            let end = consume_quoted(line, i, b);
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            continue;
        }
        if b.is_ascii_digit()
            || (b == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let num_start = if b == b'-' { i + 1 } else { i };
            let end = consume_number(line, num_start, true, false);
            push_tok(&mut out, TokenKind::Number, &line[i..end]);
            i = end;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            let word = &line[i..j];
            let kind = if matches!(word, "true" | "false" | "null" | "yes" | "no" | "~") {
                TokenKind::Keyword
            } else {
                TokenKind::Plain
            };
            push_tok(&mut out, kind, word);
            i = j;
            continue;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn lex_shell(line: &str, is_dockerfile: bool) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut first_word = true;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' && (i == 0 || bytes[i - 1].is_ascii_whitespace()) {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if matches!(b, b'"' | b'\'') {
            let end = consume_quoted(line, i, b);
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            first_word = false;
            continue;
        }
        if b == b'$' {
            let mut j = i + 1;
            if j < bytes.len() && bytes[j] == b'{' {
                while j < bytes.len() && bytes[j] != b'}' {
                    j += next_char_len(line, j);
                }
                if j < bytes.len() {
                    j += 1;
                }
            } else {
                while j < bytes.len() && is_ident_cont(bytes[j]) {
                    j += 1;
                }
            }
            push_tok(&mut out, TokenKind::Type, &line[i..j]);
            i = j;
            first_word = false;
            continue;
        }
        if b.is_ascii_digit() {
            let end = consume_number(line, i, false, false);
            push_tok(&mut out, TokenKind::Number, &line[i..end]);
            i = end;
            first_word = false;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            let word = &line[i..j];
            let is_kw = if is_dockerfile && first_word {
                matches!(
                    word.to_ascii_uppercase().as_str(),
                    "FROM"
                        | "RUN"
                        | "CMD"
                        | "LABEL"
                        | "EXPOSE"
                        | "ENV"
                        | "ADD"
                        | "COPY"
                        | "ENTRYPOINT"
                        | "VOLUME"
                        | "USER"
                        | "WORKDIR"
                        | "ARG"
                        | "ONBUILD"
                        | "STOPSIGNAL"
                        | "HEALTHCHECK"
                        | "SHELL"
                )
            } else {
                matches!(
                    word,
                    "if" | "then"
                        | "else"
                        | "elif"
                        | "fi"
                        | "for"
                        | "in"
                        | "do"
                        | "done"
                        | "while"
                        | "until"
                        | "case"
                        | "esac"
                        | "function"
                        | "return"
                        | "local"
                        | "export"
                        | "set"
                        | "exec"
                        | "exit"
                        | "true"
                        | "false"
                )
            };
            push_tok(
                &mut out,
                if is_kw {
                    TokenKind::Keyword
                } else {
                    TokenKind::Plain
                },
                word,
            );
            i = j;
            first_word = false;
            continue;
        }
        if !b.is_ascii_whitespace() {
            first_word = false;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn consume_html_comment(
    line: &str,
    start: usize,
    state: &mut LexerState,
    out: &mut Vec<Token>,
) -> usize {
    if let Some(rel) = line[start..].find("-->") {
        let end = start + rel + 3;
        *state = LexerState::Normal;
        push_tok(out, TokenKind::Comment, &line[start..end]);
        end
    } else {
        *state = LexerState::HtmlComment;
        push_tok(out, TokenKind::Comment, &line[start..]);
        line.len()
    }
}

fn lex_html(line: &str, state: &mut LexerState) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    if matches!(*state, LexerState::HtmlComment) {
        i = consume_html_comment(line, 0, state, &mut out);
    }

    while i < bytes.len() {
        if line[i..].starts_with("<!--") {
            i = consume_html_comment(line, i, state, &mut out);
            continue;
        }
        if bytes[i] == b'<' {
            let mut j = i + 1;
            if j < bytes.len() && bytes[j] == b'!' {
                while j < bytes.len() && bytes[j] != b'>' {
                    j += next_char_len(line, j);
                }
                if j < bytes.len() {
                    j += 1;
                }
                push_tok(&mut out, TokenKind::Attribute, &line[i..j]);
                i = j;
                continue;
            }
            if j < bytes.len() && bytes[j] == b'/' {
                j += 1;
            }
            let tag_start = j;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'-' | b'_' | b':'))
            {
                j += 1;
            }
            if j > tag_start {
                push_tok(&mut out, TokenKind::Tag, &line[i..j]);
                i = j;
                while i < bytes.len() {
                    let b = bytes[i];
                    if b == b'>' {
                        push_tok(&mut out, TokenKind::Tag, ">");
                        i += 1;
                        break;
                    }
                    if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
                        push_tok(&mut out, TokenKind::Tag, "/>");
                        i += 2;
                        break;
                    }
                    if matches!(b, b'"' | b'\'') {
                        let end = consume_quoted(line, i, b);
                        push_tok(&mut out, TokenKind::String, &line[i..end]);
                        i = end;
                        continue;
                    }
                    if b == b'=' {
                        push_tok(&mut out, TokenKind::Operator, "=");
                        i += 1;
                        continue;
                    }
                    if b.is_ascii_alphabetic() || b == b'_' || b == b':' {
                        let mut k = i + 1;
                        while k < bytes.len()
                            && (bytes[k].is_ascii_alphanumeric()
                                || matches!(bytes[k], b'-' | b'_' | b':' | b'.'))
                        {
                            k += 1;
                        }
                        push_tok(&mut out, TokenKind::Key, &line[i..k]);
                        i = k;
                        continue;
                    }
                    let step = next_char_len(line, i);
                    push_tok(&mut out, TokenKind::Plain, &line[i..i + step]);
                    i += step;
                }
                continue;
            }
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, TokenKind::Plain, &line[i..i + step]);
        i += step;
    }

    out
}

fn lex_css(line: &str, state: &mut LexerState) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    if matches!(*state, LexerState::BlockComment { .. }) {
        i = consume_block_comment(line, 0, state, false, &mut out);
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i = consume_block_comment(line, i, state, false, &mut out);
            continue;
        }
        if matches!(b, b'"' | b'\'') {
            let end = consume_quoted(line, i, b);
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            continue;
        }
        if b == b'@' && i + 1 < bytes.len() && is_ident_start(bytes[i + 1]) {
            let mut j = i + 2;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            push_tok(&mut out, TokenKind::Keyword, &line[i..j]);
            i = j;
            continue;
        }
        if b == b'#' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphanumeric() {
            let mut j = i + 1;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            let slice = &line[i + 1..j];
            let kind = if slice.bytes().all(|c| c.is_ascii_hexdigit())
                && matches!(slice.len(), 3 | 4 | 6 | 8)
            {
                TokenKind::Number
            } else {
                TokenKind::Tag
            };
            push_tok(&mut out, kind, &line[i..j]);
            i = j;
            continue;
        }
        if b == b'.' && i + 1 < bytes.len() && is_ident_start(bytes[i + 1]) {
            let mut j = i + 2;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            push_tok(&mut out, TokenKind::Type, &line[i..j]);
            i = j;
            continue;
        }
        if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
            let mut j = i + 2;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            push_tok(&mut out, TokenKind::Key, &line[i..j]);
            i = j;
            continue;
        }
        if b.is_ascii_digit()
            || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let mut j = consume_decimal_float(bytes, i);
            if j < bytes.len() && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'%') {
                while j < bytes.len() && (bytes[j].is_ascii_alphabetic() || bytes[j] == b'%') {
                    j += 1;
                }
            }
            push_tok(&mut out, TokenKind::Number, &line[i..j]);
            i = j;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < bytes.len() && (is_ident_cont(bytes[j]) || bytes[j] == b'-') {
                j += 1;
            }
            let word = &line[i..j];
            let kind = if next_non_ws_byte(line, j) == Some(b':') && line[j..].contains(';') {
                TokenKind::Key
            } else if next_non_ws_byte(line, j) == Some(b'(') {
                TokenKind::Function
            } else {
                TokenKind::Plain
            };
            push_tok(&mut out, kind, word);
            i = j;
            continue;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn lex_markdown(line_idx: usize, line: &str, state: &mut LexerState) -> Vec<Token> {
    if line_idx == 0 && line.trim() == "---" {
        *state = LexerState::MarkdownFrontmatter;
        return vec![Token {
            kind: TokenKind::Heading,
            text: line.to_owned(),
        }];
    }
    if matches!(*state, LexerState::MarkdownFrontmatter) {
        if line.trim() == "---" {
            *state = LexerState::Normal;
            return vec![Token {
                kind: TokenKind::Heading,
                text: line.to_owned(),
            }];
        }
        return lex_yaml(line);
    }

    let trimmed = line.trim_start();
    if let LexerState::MarkdownFence { lang, mut inner } = std::mem::replace(state, LexerState::Normal) {
        if trimmed.starts_with("```") {
            return vec![Token {
                kind: TokenKind::Comment,
                text: line.to_owned(),
            }];
        }
        let tokens = highlight_single_line(lang, 1, line, &mut inner);
        *state = LexerState::MarkdownFence { lang, inner };
        return tokens;
    }

    if let Some(after_fence) = trimmed.strip_prefix("```") {
        let lang_tag = after_fence.split_whitespace().next().unwrap_or("");
        let lang = detect_by_tag(lang_tag);
        *state = LexerState::MarkdownFence {
            lang,
            inner: Box::new(LexerState::Normal),
        };
        return vec![Token {
            kind: TokenKind::Comment,
            text: line.to_owned(),
        }];
    }

    if trimmed.starts_with('#') {
        return vec![Token {
            kind: TokenKind::Heading,
            text: line.to_owned(),
        }];
    }

    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0usize;
    if trimmed.starts_with('>') {
        let lead = line.len() - trimmed.len();
        if lead > 0 {
            push_tok(&mut out, TokenKind::Plain, &line[..lead]);
        }
        push_tok(&mut out, TokenKind::Comment, &line[lead..lead + 1]);
        i = lead + 1;
    }

    while i < bytes.len() {
        if bytes[i] == b'`' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] != b'`' {
                j += next_char_len(line, j);
            }
            if j < bytes.len() {
                j += 1;
            }
            push_tok(&mut out, TokenKind::String, &line[i..j]);
            i = j;
            continue;
        }
        if bytes[i] == b'*'
            && i + 1 < bytes.len()
            && bytes[i + 1] == b'*'
            && let Some(rel) = line[i + 2..].find("**")
        {
            let end = i + 2 + rel + 2;
            push_tok(&mut out, TokenKind::Keyword, &line[i..end]);
            i = end;
            continue;
        }
        if bytes[i] == b'['
            && let Some(close_bracket) = line[i..].find("](")
            && let Some(close_paren) = line[i + close_bracket + 2..].find(')')
        {
            let text_end = i + close_bracket + 1;
            let url_end = i + close_bracket + 2 + close_paren + 1;
            push_tok(&mut out, TokenKind::Function, &line[i..text_end]);
            push_tok(&mut out, TokenKind::String, &line[text_end..url_end]);
            i = url_end;
            continue;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, TokenKind::Plain, &line[i..i + step]);
        i += step;
    }

    out
}

fn is_c_keyword(word: &str) -> bool {
    matches!(
        word,
        "auto"
            | "break"
            | "case"
            | "catch"
            | "class"
            | "const"
            | "constexpr"
            | "continue"
            | "default"
            | "discard"
            | "do"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "for"
            | "goto"
            | "if"
            | "in"
            | "inline"
            | "inout"
            | "layout"
            | "namespace"
            | "new"
            | "nullptr"
            | "out"
            | "private"
            | "protected"
            | "public"
            | "return"
            | "sizeof"
            | "static"
            | "struct"
            | "switch"
            | "template"
            | "this"
            | "throw"
            | "true"
            | "typedef"
            | "typename"
            | "uniform"
            | "union"
            | "using"
            | "virtual"
            | "volatile"
            | "while"
            | "buffer"
            | "readonly"
            | "writeonly"
            | "shared"
            | "std430"
    )
}

fn is_c_type(word: &str) -> bool {
    matches!(
        word,
        "void"
            | "bool"
            | "char"
            | "short"
            | "int"
            | "long"
            | "float"
            | "double"
            | "signed"
            | "unsigned"
            | "uint"
            | "int8_t"
            | "int16_t"
            | "int32_t"
            | "int64_t"
            | "uint8_t"
            | "uint16_t"
            | "uint32_t"
            | "uint64_t"
            | "size_t"
            | "vec2"
            | "vec3"
            | "vec4"
            | "ivec2"
            | "ivec3"
            | "ivec4"
            | "uvec2"
            | "uvec3"
            | "uvec4"
            | "mat2"
            | "mat3"
            | "mat4"
            | "float16_t"
            | "bfloat16_t"
    ) || is_pascal_type(word)
}

fn lex_c_family(line: &str, state: &mut LexerState) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    if matches!(*state, LexerState::BlockComment { .. }) {
        i = consume_block_comment(line, 0, state, false, &mut out);
    }

    let trimmed = line[i..].trim_start();
    if i == 0 && trimmed.starts_with('#') {
        let lead = line.len() - trimmed.len();
        if lead > 0 {
            push_tok(&mut out, TokenKind::Plain, &line[..lead]);
        }
        push_tok(&mut out, TokenKind::Macro, trimmed);
        return out;
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i = consume_block_comment(line, i, state, false, &mut out);
            continue;
        }
        if matches!(b, b'"' | b'\'') {
            let end = consume_quoted(line, i, b);
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            continue;
        }
        if b.is_ascii_digit() {
            let end = consume_number(line, i, true, true);
            push_tok(&mut out, TokenKind::Number, &line[i..end]);
            i = end;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < bytes.len() && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let word = &line[i..j];
            let kind = if is_c_keyword(word) {
                TokenKind::Keyword
            } else if is_c_type(word) {
                TokenKind::Type
            } else if next_non_ws_byte(line, j) == Some(b'(') {
                TokenKind::Function
            } else {
                TokenKind::Plain
            };
            push_tok(&mut out, kind, word);
            i = j;
            continue;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn lex_sql(line: &str, state: &mut LexerState) -> Vec<Token> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;

    if matches!(*state, LexerState::BlockComment { .. }) {
        i = consume_block_comment(line, 0, state, false, &mut out);
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
            push_tok(&mut out, TokenKind::Comment, &line[i..]);
            break;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i = consume_block_comment(line, i, state, false, &mut out);
            continue;
        }
        if b == b'\'' {
            let end = consume_quoted(line, i, b'\'');
            push_tok(&mut out, TokenKind::String, &line[i..end]);
            i = end;
            continue;
        }
        if b.is_ascii_digit() {
            let end = consume_number(line, i, false, false);
            push_tok(&mut out, TokenKind::Number, &line[i..end]);
            i = end;
            continue;
        }
        if is_ident_start(b) {
            let mut j = i + 1;
            while j < bytes.len() && is_ident_cont(bytes[j]) {
                j += 1;
            }
            let word = &line[i..j];
            let is_kw = matches!(
                word.to_ascii_uppercase().as_str(),
                "SELECT"
                    | "FROM"
                    | "WHERE"
                    | "INSERT"
                    | "INTO"
                    | "VALUES"
                    | "UPDATE"
                    | "SET"
                    | "DELETE"
                    | "CREATE"
                    | "DROP"
                    | "ALTER"
                    | "TABLE"
                    | "INDEX"
                    | "JOIN"
                    | "LEFT"
                    | "RIGHT"
                    | "INNER"
                    | "OUTER"
                    | "ON"
                    | "AND"
                    | "OR"
                    | "NOT"
                    | "NULL"
                    | "IS"
                    | "AS"
                    | "ORDER"
                    | "BY"
                    | "GROUP"
                    | "HAVING"
                    | "LIMIT"
                    | "OFFSET"
                    | "DISTINCT"
                    | "PRIMARY"
                    | "KEY"
                    | "FOREIGN"
                    | "REFERENCES"
                    | "BEGIN"
                    | "COMMIT"
                    | "ROLLBACK"
                    | "TRUE"
                    | "FALSE"
            );
            push_tok(
                &mut out,
                if is_kw {
                    TokenKind::Keyword
                } else {
                    TokenKind::Plain
                },
                word,
            );
            i = j;
            continue;
        }
        let step = next_char_len(line, i);
        push_tok(&mut out, classify_punct_or_op(b), &line[i..i + step]);
        i += step;
    }

    out
}

fn classify_punct_or_op(b: u8) -> TokenKind {
    match b {
        b'(' | b')' | b'{' | b'}' | b'[' | b']' | b',' | b';' | b':' | b'.' => TokenKind::Punct,
        b'+' | b'-' | b'*' | b'/' | b'%' | b'=' | b'!' | b'<' | b'>' | b'&' | b'|' | b'^'
        | b'~' | b'?' => TokenKind::Operator,
        _ => TokenKind::Plain,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_roundtrip(lang: Language, src: &str) {
        let lines = highlight_lines(lang, src);
        let expected: Vec<&str> = src.split('\n').collect();
        assert_eq!(lines.len(), expected.len(), "line count mismatch for {lang:?}");
        for (idx, (toks, exp)) in lines.iter().zip(expected.iter()).enumerate() {
            let joined: String = toks.iter().map(|t| t.text.as_str()).collect();
            assert_eq!(
                &joined, exp,
                "roundtrip mismatch on {lang:?} line {idx}: got {joined:?}, expected {exp:?}"
            );
        }
    }

    fn has_token(lines: &[Vec<Token>], kind: TokenKind, text: &str) -> bool {
        lines
            .iter()
            .flatten()
            .any(|tok| tok.kind == kind && tok.text == text)
    }

    #[test]
    fn detect_language_covers_extensions_and_filenames() {
        assert_eq!(detect_language("crates/droska-web/src/app.rs"), Language::Rust);
        assert_eq!(detect_language("scripts/eval.py"), Language::Python);
        assert_eq!(detect_language("scripts/types.pyi"), Language::Python);
        assert_eq!(detect_language("web/index.mjs"), Language::JavaScript);
        assert_eq!(detect_language("ext/droska.ts"), Language::TypeScript);
        assert_eq!(detect_language("ext/app.tsx"), Language::TypeScript);
        assert_eq!(detect_language("config/data.JSON"), Language::Json);
        assert_eq!(detect_language("Cargo.toml"), Language::Toml);
        assert_eq!(detect_language("Cargo.lock"), Language::Toml);
        assert_eq!(detect_language(".droska.yml"), Language::Yaml);
        assert_eq!(detect_language("install.sh"), Language::Shell);
        assert_eq!(detect_language("Makefile"), Language::Shell);
        assert_eq!(detect_language("index.html"), Language::Html);
        assert_eq!(detect_language("styles.css"), Language::Css);
        assert_eq!(detect_language("README.md"), Language::Markdown);
        assert_eq!(detect_language("shaders/matvec_bf16.comp"), Language::CFamily);
        assert_eq!(detect_language("docker/humaneval/Dockerfile"), Language::Dockerfile);
        assert_eq!(detect_language("schema.sql"), Language::Sql);
        assert_eq!(detect_language(".gitignore"), Language::Plain);
        assert_eq!(detect_language("notes.txt"), Language::Plain);
        assert_eq!(Language::Rust.indent(), "    ");
        assert_eq!(Language::TypeScript.indent(), "  ");
    }

    #[test]
    fn highlights_rust_constructs_and_multiline_state() {
        let src = "\
#[derive(Debug)]
/* outer /* nested */ still comment
   end */
pub fn greet<'a>(name: &'a str) -> String {
    let raw = r#\"line 1
line 2\"#;
    println!(\"{name}: {raw} → {}\", 42u32);
    // trailing comment
    String::from(\"ok\")
}";
        assert_roundtrip(Language::Rust, src);
        let lines = highlight_lines(Language::Rust, src);
        assert!(has_token(&lines, TokenKind::Attribute, "#[derive(Debug)]"));
        assert!(has_token(&lines, TokenKind::Comment, "/* outer /* nested */ still comment"));
        assert!(has_token(&lines, TokenKind::Comment, "   end */"));
        assert!(has_token(&lines, TokenKind::Keyword, "pub"));
        assert!(has_token(&lines, TokenKind::Keyword, "fn"));
        assert!(has_token(&lines, TokenKind::Function, "greet"));
        assert!(has_token(&lines, TokenKind::Type, "'a"));
        assert!(has_token(&lines, TokenKind::Type, "String"));
        assert!(has_token(&lines, TokenKind::String, "line 2\"#"));
        assert!(has_token(&lines, TokenKind::Macro, "println!"));
        assert!(has_token(&lines, TokenKind::Number, "42u32"));
        assert!(has_token(&lines, TokenKind::Comment, "// trailing comment"));
    }

    #[test]
    fn highlights_python_js_json_toml_yaml_html_css_sql_shell_c_and_markdown() {
        let py = "@cache\ndef foo(x):\n    s = \"\"\"multi\nline\"\"\"\n    return True\n";
        assert_roundtrip(Language::Python, py);
        let py_lines = highlight_lines(Language::Python, py);
        assert!(has_token(&py_lines, TokenKind::Attribute, "@cache"));
        assert!(has_token(&py_lines, TokenKind::Function, "foo"));
        assert!(has_token(&py_lines, TokenKind::String, "line\"\"\""));
        assert!(has_token(&py_lines, TokenKind::Keyword, "True"));

        let ts = "/* a\nb */\nconst s = `hi\nthere`;\ninterface Foo { n: number }";
        assert_roundtrip(Language::TypeScript, ts);
        let ts_lines = highlight_lines(Language::TypeScript, ts);
        assert!(has_token(&ts_lines, TokenKind::Comment, "b */"));
        assert!(has_token(&ts_lines, TokenKind::String, "there`"));
        assert!(has_token(&ts_lines, TokenKind::Keyword, "interface"));
        assert!(has_token(&ts_lines, TokenKind::Type, "number"));

        let json = "{\n  \"key\": \"val\",\n  \"n\": -3.14,\n  \"ok\": true\n}";
        assert_roundtrip(Language::Json, json);
        let json_lines = highlight_lines(Language::Json, json);
        assert!(has_token(&json_lines, TokenKind::Key, "\"key\""));
        assert!(has_token(&json_lines, TokenKind::String, "\"val\""));
        assert!(has_token(&json_lines, TokenKind::Number, "-3.14"));
        assert!(has_token(&json_lines, TokenKind::Keyword, "true"));

        let toml = "[package]\nname = \"droska\" # comment\nflag = true\n";
        assert_roundtrip(Language::Toml, toml);
        let toml_lines = highlight_lines(Language::Toml, toml);
        assert!(has_token(&toml_lines, TokenKind::Heading, "[package]"));
        assert!(has_token(&toml_lines, TokenKind::Key, "name"));
        assert!(has_token(&toml_lines, TokenKind::String, "\"droska\""));
        assert!(has_token(&toml_lines, TokenKind::Comment, "# comment"));

        let yaml = "---\nname: droska\nenabled: true\n# note\n";
        assert_roundtrip(Language::Yaml, yaml);
        let yaml_lines = highlight_lines(Language::Yaml, yaml);
        assert!(has_token(&yaml_lines, TokenKind::Heading, "---"));
        assert!(has_token(&yaml_lines, TokenKind::Key, "name"));
        assert!(has_token(&yaml_lines, TokenKind::Keyword, "true"));

        let html = "<!-- a\nb -->\n<div class=\"x\">hi</div>";
        assert_roundtrip(Language::Html, html);
        let html_lines = highlight_lines(Language::Html, html);
        assert!(has_token(&html_lines, TokenKind::Comment, "b -->"));
        assert!(has_token(&html_lines, TokenKind::Tag, "<div"));
        assert!(has_token(&html_lines, TokenKind::Key, "class"));
        assert!(has_token(&html_lines, TokenKind::String, "\"x\""));

        let css = ".btn { color: #e08c48; padding: 8px; --bg: #141117; }";
        assert_roundtrip(Language::Css, css);
        let css_lines = highlight_lines(Language::Css, css);
        assert!(has_token(&css_lines, TokenKind::Type, ".btn"));
        assert!(has_token(&css_lines, TokenKind::Key, "color"));
        assert!(has_token(&css_lines, TokenKind::Number, "#e08c48"));
        assert!(has_token(&css_lines, TokenKind::Key, "--bg"));

        let sh = "# hi\nexport FOO=\"$BAR\"\n";
        assert_roundtrip(Language::Shell, sh);
        let sh_lines = highlight_lines(Language::Shell, sh);
        assert!(has_token(&sh_lines, TokenKind::Keyword, "export"));
        assert!(has_token(&sh_lines, TokenKind::String, "\"$BAR\""));

        let glsl = "#version 450\nlayout(local_size_x = 64) in;\nvec4 f(uint i) { return vec4(0.0); }";
        assert_roundtrip(Language::CFamily, glsl);
        let glsl_lines = highlight_lines(Language::CFamily, glsl);
        assert!(has_token(&glsl_lines, TokenKind::Macro, "#version 450"));
        assert!(has_token(&glsl_lines, TokenKind::Type, "vec4"));
        assert!(has_token(&glsl_lines, TokenKind::Function, "f"));

        let sql = "-- note\nselect id from users where id = 1;";
        assert_roundtrip(Language::Sql, sql);
        let sql_lines = highlight_lines(Language::Sql, sql);
        assert!(has_token(&sql_lines, TokenKind::Comment, "-- note"));
        assert!(has_token(&sql_lines, TokenKind::Keyword, "select"));

        let md = "# Title\n\nUse `code` and **bold**.\n\n```rust\nfn main() {}\n```\n";
        assert_roundtrip(Language::Markdown, md);
        let md_lines = highlight_lines(Language::Markdown, md);
        assert!(has_token(&md_lines, TokenKind::Heading, "# Title"));
        assert!(has_token(&md_lines, TokenKind::String, "`code`"));
        assert!(has_token(&md_lines, TokenKind::Keyword, "**bold**"));
        assert!(has_token(&md_lines, TokenKind::Keyword, "fn"));
        assert!(has_token(&md_lines, TokenKind::Function, "main"));
    }

    #[test]
    fn roundtrip_preserves_unicode_and_trailing_blank_lines() {
        let unicode = "let s = \"→ … —\";\n\n";
        for lang in [
            Language::Rust,
            Language::Python,
            Language::JavaScript,
            Language::TypeScript,
            Language::Json,
            Language::Toml,
            Language::Yaml,
            Language::Shell,
            Language::Html,
            Language::Css,
            Language::Markdown,
            Language::CFamily,
            Language::Dockerfile,
            Language::Sql,
            Language::Plain,
        ] {
            assert_roundtrip(lang, unicode);
        }
    }
}
