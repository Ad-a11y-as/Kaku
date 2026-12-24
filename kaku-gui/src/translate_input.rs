//! Turns text written in any language into English through the assistant
//! model the user already configured with `kaku ai`.
//!
//! The buffer that edits and sends the result is
//! `termwindow/translate_input.rs`; this module only talks to the model.

use crate::ai_client::{AiClient, ApiMessage, AssistantConfig};
use std::time::Duration;

const PROMPT: &str = "Translate the user's text into English. Output only the translation.";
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

/// A slash command or `!` shell escape already in ASCII has nothing to
/// translate and must reach the program as typed.
pub(crate) fn is_plain_command(text: &str) -> bool {
    text.is_ascii() && text.starts_with(['/', '!'])
}

fn messages(source: &str) -> Vec<ApiMessage> {
    vec![ApiMessage::system(PROMPT), ApiMessage::user(source)]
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
pub(crate) fn translate(source: &str) -> Result<String, String> {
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
        .complete_once(&model, &messages(source))
        .map_err(|err| {
            log::warn!("translate input request failed: {err:#}");
            let message: String = one_line(&err.to_string()).chars().take(120).collect();
            format!("Translation failed: {message}")
        })?;
    let english = sanitize(&reply);
    if english.is_empty() {
        return Err("The model returned no translation".to_string());
    }
    Ok(english)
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
    fn the_model_gets_one_instruction_and_the_bare_text() {
        let messages = messages("直して");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].0["content"], PROMPT);
        assert_eq!(messages[1].0["content"], "直して");
    }

    #[test]
    fn terminal_controls_never_reach_the_program() {
        assert_eq!(
            sanitize("a\u{1b}[201~\rrm\u{7}\u{9b} b\n\tc\n"),
            "a[201~\nrm b\n\tc"
        );
    }
}
