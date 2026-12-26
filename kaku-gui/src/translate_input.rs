//! Turns text written in any language into English through the assistant
//! model the user already configured with `kaku ai`, and on request breaks that
//! English down into its sentence pattern, verbs and parts.
//!
//! The buffer that edits and sends the result is
//! `termwindow/translate_input.rs`; this module only talks to the model.

use crate::ai_client::{AiClient, ApiMessage, AssistantConfig};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use std::time::Duration;

const PROMPT: &str = "Translate the user's text into English. Output only the translation.";
const BREAK_DOWN_PROMPT: &str = include_str!("../../assets/prompts/break_down.txt");
const TIMEOUT: Duration = Duration::from_secs(30);
pub(crate) const MAX_SOURCE_CHARS: usize = 8000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Language {
    English,
    Chinese,
    Japanese,
    Korean,
    Other,
}

impl Language {
    pub fn detect(text: &str) -> Self {
        let mut han = false;
        let mut other = false;
        for c in text.chars() {
            match c {
                '\u{3041}'..='\u{30ff}' | '\u{ff66}'..='\u{ff9f}' => return Self::Japanese,
                '\u{1100}'..='\u{11ff}' | '\u{3130}'..='\u{318f}' | '\u{ac00}'..='\u{d7af}' => {
                    return Self::Korean
                }
                '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{3ffff}' => {
                    han = true
                }
                c if !c.is_ascii() && c.is_alphabetic() => other = true,
                _ => {}
            }
        }
        if han {
            Self::Chinese
        } else if other {
            Self::Other
        } else {
            Self::English
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Self::English => "EN",
            Self::Chinese => "ZH",
            Self::Japanese => "JA",
            Self::Korean => "KO",
            Self::Other => "--",
        }
    }
}

/// One sentence of the English, taken apart for someone learning from it.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub(crate) struct Sentence {
    pub kind: String,
    pub pattern: String,
    pub chunks: Vec<Chunk>,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub(crate) struct Chunk {
    /// The chunk's words in order, each piece marked as verb or not.
    pub parts: Vec<(String, bool)>,
    pub role: String,
    pub meaning: String,
}

#[derive(Deserialize)]
struct Reply {
    sentences: Vec<ReplySentence>,
}

#[derive(Deserialize)]
struct ReplySentence {
    #[serde(default, rename = "type")]
    kind: String,
    #[serde(default)]
    pattern: String,
    chunks: Vec<ReplyChunk>,
}

#[derive(Deserialize)]
struct ReplyChunk {
    text: String,
    #[serde(default)]
    role: String,
    #[serde(default)]
    verb: String,
    #[serde(default)]
    meaning: String,
}

/// The language to explain in is the one the source was written in. English
/// says nothing about its reader, so it follows the last other language.
fn explain_language(source: &str) -> String {
    static LAST: Mutex<Option<Language>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|err| err.into_inner());
    let mut language = Language::detect(source);
    match language {
        Language::English => language = last.unwrap_or(language),
        Language::Other => {}
        _ => *last = Some(language),
    }
    match language {
        Language::English => "English".to_string(),
        Language::Chinese => "Chinese, in the script the learner uses".to_string(),
        Language::Japanese => "Japanese".to_string(),
        Language::Korean => "Korean".to_string(),
        Language::Other => {
            let sample: String = one_line(source).chars().take(60).collect();
            format!("the language of \"{sample}\"")
        }
    }
}

/// A slash command reaches the program as typed, whatever language its
/// arguments are in. So does a `!` shell escape, unless it is not ASCII: that
/// is more likely a sentence.
pub(crate) fn is_plain_command(text: &str) -> bool {
    text.starts_with('/') || (text.is_ascii() && text.starts_with('!'))
}

fn messages(source: &str) -> Vec<ApiMessage> {
    vec![ApiMessage::system(PROMPT), ApiMessage::user(source)]
}

fn break_down_messages(english: &str, language: &str) -> Vec<ApiMessage> {
    let prompt = BREAK_DOWN_PROMPT
        .split_once("-->")
        .map_or(BREAK_DOWN_PROMPT, |(_, body)| body)
        .trim();
    vec![
        ApiMessage::system(prompt),
        ApiMessage::user(format!("Explain in: {language}\n\n{english}")),
    ]
}

/// The text without a leading slash command, which is no part of a sentence.
fn without_command(english: &str) -> &str {
    let english = english.trim();
    if !english.starts_with('/') {
        return english;
    }
    english
        .split_once(char::is_whitespace)
        .map_or("", |(_, rest)| rest.trim())
}

/// Splits a chunk around its verb. A verb the model split up ("does ... pass")
/// is matched word by word; words that are not there mark nothing.
fn mark_verb(text: &str, verb: &str) -> Vec<(String, bool)> {
    let is_word = |c: char| c.is_alphanumeric() || c == '\'';
    let find = |from: usize, needle: &str| {
        text[from..].match_indices(needle).find_map(|(at, _)| {
            let (start, end) = (from + at, from + at + needle.len());
            let whole = !text[..start].ends_with(is_word) && !text[end..].starts_with(is_word);
            whole.then_some((start, end))
        })
    };
    let mut marks = vec![];
    if !verb.is_empty() {
        match find(0, verb) {
            Some(mark) => marks.push(mark),
            None => {
                let mut from = 0;
                for word in verb.split(|c| !is_word(c)).filter(|word| !word.is_empty()) {
                    if let Some(mark) = find(from, word) {
                        from = mark.1;
                        marks.push(mark);
                    }
                }
            }
        }
    }
    let mut parts = vec![];
    let mut at = 0;
    for (start, end) in marks {
        parts.push((text[at..start].to_string(), false));
        parts.push((text[start..end].to_string(), true));
        at = end;
    }
    parts.push((text[at..].to_string(), false));
    parts.retain(|(text, _)| !text.is_empty());
    parts
}

fn parse_breakdown(raw: &str, english: &str) -> Option<Vec<Sentence>> {
    let json = raw.get(raw.find('{')?..=raw.rfind('}')?)?;
    let reply: Reply = serde_json::from_str(json).ok()?;
    // Letters only: the model may leave out list numbers and punctuation, but
    // a word it dropped, changed or repeated would teach something wrong.
    let letters = |text: &str| -> String { text.chars().filter(|c| c.is_alphabetic()).collect() };
    let covered: String = reply
        .sentences
        .iter()
        .flat_map(|sentence| &sentence.chunks)
        .map(|chunk| letters(&chunk.text))
        .collect();
    if covered.is_empty() || covered != letters(english) {
        return None;
    }
    Some(
        reply
            .sentences
            .into_iter()
            .map(|sentence| Sentence {
                kind: one_line(&sentence.kind),
                pattern: one_line(&sentence.pattern),
                chunks: sentence
                    .chunks
                    .into_iter()
                    .map(|chunk| Chunk {
                        parts: mark_verb(&one_line(&chunk.text), &one_line(&chunk.verb)),
                        role: one_line(&chunk.role),
                        meaning: one_line(&chunk.meaning),
                    })
                    .filter(|chunk| !chunk.parts.is_empty())
                    .collect(),
            })
            .collect(),
    )
}

/// The text goes to a terminal, so nothing but line breaks and tabs may pass
/// as a control character.
pub(crate) fn strip_controls(text: &str) -> String {
    text.replace("\r\n", "\n")
        .replace('\r', "\n")
        .chars()
        .filter(|c| matches!(c, '\n' | '\t') || !c.is_control())
        .collect()
}

pub(crate) fn sanitize(text: &str) -> String {
    strip_controls(text).trim().to_string()
}

fn one_line(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_control() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Blocks on the network; call it from a worker thread. The error is a short
/// sentence for the buffer.
fn ask(messages: &[ApiMessage]) -> Result<String, String> {
    const NOT_CONFIGURED: &str = "No model is set up. Run `kaku ai` in a new tab";
    if !AssistantConfig::file_exists() {
        return Err(NOT_CONFIGURED.to_string());
    }
    let config = AssistantConfig::load().map_err(|err| {
        log::warn!("translate input: {err:#}");
        "assistant.toml could not be loaded".to_string()
    })?;
    if !crate::inline_ai::auth_is_configured(&config.auth_type, &config.api_key) {
        return Err(NOT_CONFIGURED.to_string());
    }
    let model = config
        .fast_model
        .clone()
        .unwrap_or_else(|| config.chat_model.clone());
    AiClient::new_with_timeout(config, TIMEOUT)
        .complete_once(&model, messages)
        .map_err(|err| {
            log::warn!("translate input request failed: {err:#}");
            let message: String = one_line(&err.to_string()).chars().take(120).collect();
            format!("The model request failed: {message}")
        })
}

pub(crate) fn translate(source: &str) -> Result<String, String> {
    let reply = ask(&messages(source))?;
    let english = sanitize(&reply);
    if english.is_empty() {
        return Err("The model returned no translation".to_string());
    }
    Ok(english)
}

/// `source` is what the English was translated from.
pub(crate) fn break_down(english: &str, source: &str) -> Result<Vec<Sentence>, String> {
    let english = without_command(english);
    if !english.contains(char::is_alphabetic) {
        return Err("There is no sentence to break down".to_string());
    }
    let reply = ask(&break_down_messages(english, &explain_language(source)))?;
    parse_breakdown(&reply, english).ok_or_else(|| {
        log::warn!("translate input: the breakdown does not match the text");
        "The model returned no usable breakdown".to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_detection_separates_japanese_from_chinese() {
        for (text, expected) in [
            ("このテストを直して", Language::Japanese),
            ("テスト失敗", Language::Japanese),
            ("查一下 parse_date 为什么失败", Language::Chinese),
            ("테스트를 고쳐줘", Language::Korean),
            ("почини тест", Language::Other),
            ("fix the test", Language::English),
            ("fix “this” test…", Language::English),
            ("", Language::English),
        ] {
            assert_eq!(Language::detect(text), expected, "{text}");
        }
    }

    #[test]
    fn plain_commands_skip_translation() {
        assert!(is_plain_command("/help"));
        assert!(is_plain_command("/model opus"));
        assert!(is_plain_command("!ls -la"));
        assert!(is_plain_command("/review 帮我看下这个改动"));
        assert!(!is_plain_command("!修复"));
        assert!(!is_plain_command("修复 /tmp"));
        assert!(!is_plain_command("fix it"));
    }

    #[test]
    fn the_model_gets_one_instruction_and_the_bare_text() {
        let messages = messages("直して");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].0["content"], PROMPT);
        assert_eq!(messages[1].0["content"], "直して");
    }

    #[test]
    fn breakdown_marks_verbs_and_must_match_the_text() {
        let raw = r#"```json
{"sentences":[{"type":"祈使句","pattern":"Check ...","chunks":[
{"text":"Check","role":"谓语","verb":"Check","meaning":"检查"},
{"text":"why it is failing.","role":"宾语从句","verb":"is failing","meaning":"为什么\n失败"}]}]}
```"#;
        let sentences = parse_breakdown(raw, "1. Check why it is failing.").unwrap();
        assert_eq!(sentences[0].kind, "祈使句");
        assert_eq!(sentences[0].chunks[0].parts, [("Check".to_string(), true)]);
        assert_eq!(
            sentences[0].chunks[1].parts,
            [
                ("why it ".to_string(), false),
                ("is failing".to_string(), true),
                (".".to_string(), false)
            ]
        );
        assert_eq!(sentences[0].chunks[1].meaning, "为什么 失败");
        for other in ["Check why it is failing. Fix it.", "Check why it fails."] {
            assert_eq!(parse_breakdown(raw, other), None, "{other}");
        }
        for raw in ["", "Sure!", "} {", "{\"sentences\":[]}"] {
            assert_eq!(parse_breakdown(raw, "Fix it."), None, "{raw}");
        }
    }

    #[test]
    fn verbs_are_whole_words_even_when_split_up() {
        let verbs = |text: &str, verb: &str| -> Vec<String> {
            let parts = mark_verb(text, verb);
            assert_eq!(
                parts
                    .iter()
                    .map(|(text, _)| text.as_str())
                    .collect::<String>(),
                text
            );
            parts
                .into_iter()
                .filter_map(|(text, verb)| verb.then_some(text))
                .collect()
        };
        assert_eq!(verbs("this is it", "is"), ["is"]);
        assert_eq!(verbs("does it still pass", "does pass"), ["does", "pass"]);
        assert_eq!(verbs("这个 fix 好", "fix"), ["fix"]);
        assert!(verbs("the list", "is").is_empty());
        assert!(verbs("the list", "").is_empty());
    }

    #[test]
    fn breakdown_request_names_the_language_and_skips_a_command() {
        let messages = break_down_messages("Fix it.", "Japanese");
        let system = messages[0].0["content"].as_str().unwrap();
        assert!(system.starts_with("Break the English"));
        assert_eq!(messages[1].0["content"], "Explain in: Japanese\n\nFix it.");
        assert_eq!(without_command("/review Look at this."), "Look at this.");
        assert_eq!(without_command("/help"), "");
        assert_eq!(without_command(" Fix it. "), "Fix it.");
        assert_eq!(explain_language("直して"), "Japanese");
        // English follows the last language written.
        assert_eq!(explain_language("fix it"), "Japanese");
        assert!(explain_language("почини тест").contains("почини"));
    }

    #[test]
    fn terminal_controls_never_reach_the_program() {
        assert_eq!(
            sanitize("a\u{1b}[201~\rrm\u{7}\u{9b} b\n\tc\n"),
            "a[201~\nrm b\n\tc"
        );
    }
}
