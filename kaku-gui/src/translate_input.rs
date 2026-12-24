//! Turns text written in any language into English through the assistant
//! model the user already configured with `kaku ai`.
//!
//! The buffer that edits and sends the result is
//! `termwindow/translate_input.rs`; this module only talks to the model.

use crate::ai_client::{AiClient, ApiMessage, AssistantConfig};
use serde::Deserialize;
use std::sync::Mutex;
use std::time::Duration;

const PROMPT: &str = include_str!("../../assets/prompts/translate_input.txt");
const TIMEOUT: Duration = Duration::from_secs(30);
const MAX_VARIANTS: usize = 3;
pub(crate) const MAX_SOURCE_CHARS: usize = 8000;

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
pub(crate) struct Variant {
    pub text: String,
    #[serde(default)]
    pub phrase: String,
    #[serde(default)]
    pub note: String,
}

#[derive(Deserialize)]
struct Reply {
    variants: Vec<Variant>,
}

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

    fn note_language(self) -> &'static str {
        match self {
            Self::English => "English",
            Self::Chinese => "Chinese, in the script the text uses",
            Self::Japanese => "Japanese",
            Self::Korean => "Korean",
            Self::Other => "the language of the text",
        }
    }
}

/// English input says nothing about the reader's own language, so notes on it
/// follow the last language they wrote.
fn note_language(source: &str) -> &'static str {
    static LAST: Mutex<Option<Language>> = Mutex::new(None);
    let detected = Language::detect(source);
    let mut last = LAST.lock().unwrap_or_else(|err| err.into_inner());
    match detected {
        Language::English => last.unwrap_or(Language::English).note_language(),
        // "The language of the text" means nothing for a later English text.
        Language::Other => detected.note_language(),
        _ => {
            *last = Some(detected);
            detected.note_language()
        }
    }
}

/// A slash command or `!` shell escape already in ASCII has nothing to
/// translate and must reach the program as typed.
pub(crate) fn is_plain_command(text: &str) -> bool {
    text.is_ascii() && text.starts_with(['/', '!'])
}

fn prompt_body() -> &'static str {
    PROMPT
        .split_once("-->")
        .map_or(PROMPT, |(_, body)| body)
        .trim()
}

fn messages(source: &str, note_language: &str) -> Vec<ApiMessage> {
    vec![
        ApiMessage::system(prompt_body()),
        ApiMessage::user(format!(
            "Note language: {note_language}\n---TEXT START---\n{source}\n---TEXT END---"
        )),
    ]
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

fn parse_reply(raw: &str) -> Result<Vec<Variant>, String> {
    let unusable = || "The model returned no usable translation".to_string();
    let json = match (raw.find('{'), raw.rfind('}')) {
        (Some(start), Some(end)) if start < end => &raw[start..=end],
        _ => return Err(unusable()),
    };
    let reply: Reply = serde_json::from_str(json).map_err(|_| unusable())?;
    let mut variants: Vec<Variant> = Vec::new();
    for variant in reply.variants {
        let text = sanitize(&variant.text);
        if text.is_empty() || variants.iter().any(|seen| seen.text == text) {
            continue;
        }
        variants.push(Variant {
            text,
            phrase: one_line(&variant.phrase),
            note: one_line(&variant.note),
        });
        if variants.len() == MAX_VARIANTS {
            break;
        }
    }
    if variants.is_empty() {
        return Err(unusable());
    }
    Ok(variants)
}

/// Blocks on the network; call it from a worker thread. The error is a short
/// sentence for the buffer.
pub(crate) fn translate(source: &str) -> Result<Vec<Variant>, String> {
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
    let reply = AiClient::new_with_timeout(config, TIMEOUT)
        .complete_once(&model, &messages(source, note_language(source)))
        .map_err(|err| {
            log::warn!("translate input request failed: {err:#}");
            let message: String = one_line(&err.to_string()).chars().take(120).collect();
            format!("Translation failed: {message}")
        })?;
    parse_reply(&reply)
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
        assert!(!is_plain_command("/review 帮我看下这个改动"));
        assert!(!is_plain_command("fix it"));
    }

    #[test]
    fn prompt_header_is_not_sent_and_source_is_fenced() {
        assert!(prompt_body().starts_with("You translate"));
        let messages = messages("直して", "Japanese");
        let user = messages[1].0["content"].as_str().unwrap();
        assert!(user.starts_with("Note language: Japanese\n"));
        assert!(user.contains("---TEXT START---\n直して\n---TEXT END---"));
    }

    #[test]
    fn reply_accepts_fences_and_drops_duplicates() {
        let raw = "```json\n{\"variants\":[\
            {\"text\":\"Fix it.\",\"phrase\":\"fix\",\"note\":\"a\\nb\"},\
            {\"text\":\"Fix it.\"},{\"text\":\"  \"},{\"text\":\"Repair it.\"}]}\n```";
        let variants = parse_reply(raw).unwrap();
        assert_eq!(variants.len(), 2);
        assert_eq!(variants[0].note, "a b");
        assert_eq!(variants[1].text, "Repair it.");
        assert_eq!(variants[1].phrase, "");
    }

    #[test]
    fn reply_without_a_translation_is_an_error_not_text_to_send() {
        for raw in ["", "Sure! Here you go", "{\"variants\":[]}", "{\"x\":1}"] {
            assert!(parse_reply(raw).is_err(), "{}", raw);
        }
    }

    #[test]
    fn terminal_controls_never_reach_the_program() {
        let raw = r#"{"variants":[{"text":"a\u001b[201~\rrm\u0007\u009b b\n\tc"}]}"#;
        assert_eq!(parse_reply(raw).unwrap()[0].text, "a[201~\nrm b\n\tc");
    }
}
