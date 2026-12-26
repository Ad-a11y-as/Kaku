//! Translate Input: a buffer at the bottom of a pane. Text written in any
//! language is translated to English, shown for review, and only then pasted
//! into the program and submitted. Tab on the English asks for a breakdown of
//! its sentences; nothing requests one by itself.
//!
//! Cmd+E opens it and turns it on for that pane. While it is on and an agent
//! CLI is in the foreground, starting an input method composition opens it
//! too. Plain keys always go straight to the program, so agent menus and
//! shortcuts need no special handling here.
//!
//! A slash command is never translated: `/` typed into an empty buffer closes
//! it and goes to the program, whose own command menu then opens, and a
//! composition on a line that began with `/` does not open the buffer.

use crate::termwindow::box_model::*;
use crate::termwindow::modal::Modal;
use crate::termwindow::{TermWindow, TermWindowNotif};
use crate::translate_input::{self, Chunk, Language, Sentence, MAX_SOURCE_CHARS};
use crate::utilsprites::RenderMetrics;
use anyhow::Context;
use config::keyassignment::{ClipboardPasteSource, KeyAssignment};
use config::{Dimension, DimensionContext};
use mux::pane::{Pane, PaneId};
use mux::Mux;
use smol::Timer;
use std::cell::{Cell, Ref, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use termwiz::cell::{grapheme_column_width, unicode_column_width};
use wezterm_dynamic::Value;
use wezterm_term::color::SrgbaTuple;
use wezterm_term::{KeyCode, KeyModifiers, MouseEvent};
use window::color::LinearRgba;
use window::{
    Clipboard, DeadKeyStatus, Modifiers, PhysKeyCode, Point, RawKeyEvent, Rect, RectF, Size,
    WindowOps,
};

pub const EVENT_NAME: &str = "kaku-translate-input";

/// Width of the language tag column, in cells.
const TAG_COLS: usize = 4;
/// Rows the box may always take, as far as the pane has them.
const MIN_BOX_ROWS: usize = 8;
/// Cells between two chunks of a breakdown.
const CHUNK_GAP: usize = 2;
/// Enter follows the paste as its own event, late enough that a program
/// reading both at once does not take it for part of the pasted text.
const SUBMIT_DELAY: Duration = Duration::from_millis(60);

static NEXT_REQUEST: AtomicU64 = AtomicU64::new(1);

/// What was typed straight into a pane since its last submit. The program owns
/// the real line, so this only has to answer whether it began with `/`.
#[derive(Debug, Default)]
pub(super) struct TypedLine {
    chars: usize,
    command: bool,
}

impl TypedLine {
    fn push(&mut self, c: char) {
        if self.chars == 0 {
            self.command = c == '/';
        }
        self.chars += 1;
    }

    /// Leaves at most `chars` characters of the line.
    fn shorten(&mut self, chars: usize) {
        self.chars = self.chars.min(chars);
        self.command &= self.chars > 0;
    }

    pub(super) fn key(&mut self, key: KeyCode, mods: KeyModifiers) {
        const CTRL: KeyModifiers = KeyModifiers::CTRL;
        match (key, mods.remove_positional_mods()) {
            (KeyCode::Enter | KeyCode::Escape, KeyModifiers::NONE)
            | (KeyCode::Char('c' | 'C' | 'u' | 'U'), CTRL) => self.shorten(0),
            // With a modifier, agents take Enter as a line break.
            (KeyCode::Enter, _) => self.push('\n'),
            // How long the deleted word was is unknown.
            (KeyCode::Backspace, KeyModifiers::ALT) | (KeyCode::Char('w' | 'W'), CTRL) => {
                self.shorten(1)
            }
            (KeyCode::Backspace, _) => self.shorten(self.chars.saturating_sub(1)),
            (KeyCode::Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                self.text(&c.to_string())
            }
            _ => {}
        }
    }

    /// Text or control bytes sent as a string. Escape sequences move the
    /// cursor and type nothing.
    pub(super) fn text(&mut self, text: &str) {
        if text.starts_with('\u{1b}') {
            return;
        }
        for c in text.chars() {
            match c {
                '\r' | '\u{3}' | '\u{15}' => self.shorten(0),
                '\u{8}' | '\u{7f}' => self.shorten(self.chars.saturating_sub(1)),
                c if c == '\n' || !c.is_control() => self.push(c),
                _ => {}
            }
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Editor {
    text: String,
    /// In characters, not bytes.
    cursor: usize,
    all_selected: bool,
}

impl Editor {
    fn new(text: String) -> Self {
        let cursor = text.chars().count();
        Self {
            text,
            cursor,
            all_selected: false,
        }
    }

    fn len(&self) -> usize {
        self.text.chars().count()
    }

    fn byte_idx(&self, idx: usize) -> usize {
        self.text
            .char_indices()
            .nth(idx)
            .map_or(self.text.len(), |(byte, _)| byte)
    }

    fn remove(&mut self, start: usize, end: usize) {
        let range = self.byte_idx(start)..self.byte_idx(end);
        self.text.replace_range(range, "");
        self.cursor = start;
    }

    fn take_selection(&mut self) -> bool {
        if !std::mem::take(&mut self.all_selected) {
            return false;
        }
        self.text.clear();
        self.cursor = 0;
        true
    }

    fn insert(&mut self, text: &str) {
        self.take_selection();
        let at = self.byte_idx(self.cursor);
        self.text.insert_str(at, text);
        self.cursor += text.chars().count();
    }

    fn word_start(&self) -> usize {
        let chars: Vec<char> = self.text.chars().take(self.cursor).collect();
        let mut idx = chars.len();
        while idx > 0 && chars[idx - 1].is_whitespace() {
            idx -= 1;
        }
        while idx > 0 && !chars[idx - 1].is_whitespace() {
            idx -= 1;
        }
        idx
    }

    fn line_start(&self) -> usize {
        let before: Vec<char> = self.text.chars().take(self.cursor).collect();
        before.iter().rposition(|c| *c == '\n').map_or(0, |i| i + 1)
    }

    fn line_end(&self) -> usize {
        self.text
            .chars()
            .skip(self.cursor)
            .position(|c| c == '\n')
            .map_or(self.len(), |offset| self.cursor + offset)
    }

    fn vertical(&self, delta: isize) -> usize {
        let start = self.line_start();
        let column = self.cursor - start;
        let mut probe = Editor {
            text: self.text.clone(),
            cursor: self.cursor,
            all_selected: false,
        };
        if delta < 0 {
            if start == 0 {
                return 0;
            }
            probe.cursor = start - 1;
        } else {
            let end = self.line_end();
            if end == self.len() {
                return end;
            }
            probe.cursor = end + 1;
        }
        (probe.line_start() + column).min(probe.line_end())
    }

    /// Returns None when the key is not an editing key, otherwise whether
    /// the text changed.
    fn key(&mut self, key: KeyCode, mods: KeyModifiers) -> Option<bool> {
        const NONE: KeyModifiers = KeyModifiers::NONE;
        const SHIFT: KeyModifiers = KeyModifiers::SHIFT;
        const CTRL: KeyModifiers = KeyModifiers::CTRL;
        const ALT: KeyModifiers = KeyModifiers::ALT;
        const SUPER: KeyModifiers = KeyModifiers::SUPER;

        let delete_to = match (key, mods) {
            (KeyCode::Backspace, NONE | SHIFT) => Some(self.cursor.saturating_sub(1)),
            (KeyCode::Backspace, ALT) | (KeyCode::Char('w'), CTRL) => Some(self.word_start()),
            (KeyCode::Backspace, SUPER) | (KeyCode::Char('u'), CTRL) => Some(self.line_start()),
            (KeyCode::Delete, NONE) => Some((self.cursor + 1).min(self.len())),
            (KeyCode::Char('k'), CTRL) => Some(self.line_end()),
            _ => None,
        };
        if let Some(to) = delete_to {
            if !self.take_selection() {
                if to == self.cursor {
                    return Some(false);
                }
                self.remove(to.min(self.cursor), to.max(self.cursor));
            }
            return Some(true);
        }

        let selected = self.all_selected;
        let target = match (key, mods) {
            (KeyCode::LeftArrow | KeyCode::ApplicationLeftArrow, NONE) if selected => 0,
            (KeyCode::RightArrow | KeyCode::ApplicationRightArrow, NONE) if selected => self.len(),
            (KeyCode::LeftArrow | KeyCode::ApplicationLeftArrow, NONE) => {
                self.cursor.saturating_sub(1)
            }
            (KeyCode::RightArrow | KeyCode::ApplicationRightArrow, NONE) => {
                (self.cursor + 1).min(self.len())
            }
            (KeyCode::LeftArrow | KeyCode::ApplicationLeftArrow, ALT) => self.word_start(),
            (KeyCode::UpArrow | KeyCode::ApplicationUpArrow, NONE) => self.vertical(-1),
            (KeyCode::DownArrow | KeyCode::ApplicationDownArrow, NONE) => self.vertical(1),
            (KeyCode::LeftArrow | KeyCode::ApplicationLeftArrow, SUPER)
            | (KeyCode::Home, NONE)
            | (KeyCode::Char('a'), CTRL) => self.line_start(),
            (KeyCode::RightArrow | KeyCode::ApplicationRightArrow, SUPER)
            | (KeyCode::End, NONE)
            | (KeyCode::Char('e'), CTRL) => self.line_end(),
            (KeyCode::Char('a'), SUPER) => {
                self.all_selected = !self.text.is_empty();
                self.cursor = self.len();
                return Some(false);
            }
            (KeyCode::Char(c), NONE | SHIFT) if !c.is_control() => {
                self.insert(&c.to_string());
                return Some(true);
            }
            _ => return None,
        };
        self.cursor = target;
        self.all_selected = false;
        Some(false)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Phase {
    Compose,
    Translating { request: u64 },
    Review,
}

/// The breakdown of the English on screen. Changing the English drops it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Breakdown {
    None,
    Loading {
        request: u64,
    },
    Ready {
        sentences: Vec<Sentence>,
        shown: bool,
    },
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    None,
    Translate {
        request: u64,
        source: String,
    },
    BreakDown {
        request: u64,
        english: String,
        source: String,
    },
    Send(String),
    /// Close the buffer and type this into the program instead.
    Type(char),
    Close,
}

#[derive(Debug)]
struct State {
    source: Editor,
    english: Editor,
    phase: Phase,
    breakdown: Breakdown,
    view: View,
    /// Why the last request or send did not go through.
    status: Option<String>,
    /// A `/` closed the buffer. The rest of a text committed in one piece
    /// still arrives here and has to follow it.
    handed_over: bool,
}

impl State {
    fn new(draft: String) -> Self {
        Self {
            source: Editor::new(draft),
            english: Editor::default(),
            phase: Phase::Compose,
            breakdown: Breakdown::None,
            view: View::new(),
            status: None,
            handed_over: false,
        }
    }

    fn editor(&self) -> &Editor {
        match self.phase {
            Phase::Review => &self.english,
            _ => &self.source,
        }
    }

    fn editor_mut(&mut self) -> &mut Editor {
        match self.phase {
            Phase::Review => &mut self.english,
            _ => &mut self.source,
        }
    }

    /// Editing a text makes an answer about it stale.
    fn text_changed(&mut self) {
        self.view.anchor = Anchor::Cursor;
        self.status = None;
        self.breakdown = Breakdown::None;
        if matches!(self.phase, Phase::Translating { .. }) {
            self.phase = Phase::Compose;
        }
    }

    fn insert(&mut self, text: &str) {
        self.editor_mut()
            .insert(&translate_input::strip_controls(text));
        self.text_changed();
    }

    fn submit(&mut self) -> Action {
        match &self.phase {
            Phase::Translating { .. } => Action::None,
            Phase::Review => Self::send(&self.english),
            Phase::Compose => {
                let source = self.source.text.trim().to_string();
                if source.is_empty() {
                    return Action::None;
                }
                if translate_input::is_plain_command(&source) {
                    return Action::Send(source);
                }
                if source.chars().count() > MAX_SOURCE_CHARS {
                    self.status = Some(format!(
                        "Text is over {MAX_SOURCE_CHARS} characters. Nothing was sent"
                    ));
                    return Action::None;
                }
                let request = NEXT_REQUEST.fetch_add(1, Ordering::Relaxed);
                self.status = None;
                self.phase = Phase::Translating { request };
                Action::Translate { request, source }
            }
        }
    }

    fn send(editor: &Editor) -> Action {
        let text = translate_input::sanitize(&editor.text);
        if text.is_empty() {
            Action::None
        } else {
            Action::Send(text)
        }
    }

    fn finish(&mut self, request: u64, result: Result<String, String>) {
        if self.phase != (Phase::Translating { request }) {
            return;
        }
        match result {
            Ok(english) => {
                self.english = Editor::new(english);
                self.phase = Phase::Review;
                self.view.anchor = Anchor::English;
                self.breakdown = Breakdown::None;
            }
            Err(message) => {
                self.phase = Phase::Compose;
                self.status = Some(format!("{message}. Nothing was sent"));
            }
        }
    }

    /// Tab on the English: ask for its breakdown, or hide and show the one
    /// already here.
    fn toggle_breakdown(&mut self) -> Action {
        if self.phase != Phase::Review {
            return Action::None;
        }
        self.status = None;
        match &mut self.breakdown {
            Breakdown::Ready { shown, .. } => {
                *shown = !*shown;
                self.view.anchor = if *shown {
                    Anchor::Breakdown
                } else {
                    Anchor::English
                };
            }
            Breakdown::Loading { .. } => self.breakdown = Breakdown::None,
            Breakdown::None => {
                let english = translate_input::sanitize(&self.english.text);
                if english.is_empty() {
                    return Action::None;
                }
                let request = NEXT_REQUEST.fetch_add(1, Ordering::Relaxed);
                self.breakdown = Breakdown::Loading { request };
                return Action::BreakDown {
                    request,
                    english,
                    source: self.source.text.clone(),
                };
            }
        }
        Action::None
    }

    fn finish_breakdown(&mut self, request: u64, result: Result<Vec<Sentence>, String>) {
        if self.breakdown != (Breakdown::Loading { request }) {
            return;
        }
        match result {
            Ok(sentences) => {
                self.breakdown = Breakdown::Ready {
                    sentences,
                    shown: true,
                };
                self.view.anchor = Anchor::Breakdown;
            }
            Err(message) => {
                self.breakdown = Breakdown::None;
                self.status = Some(message);
            }
        }
    }

    fn shown_breakdown(&self) -> &[Sentence] {
        match &self.breakdown {
            Breakdown::Ready {
                sentences,
                shown: true,
            } if self.phase == Phase::Review => sentences,
            _ => &[],
        }
    }

    fn key(&mut self, key: KeyCode, mods: KeyModifiers) -> Action {
        match (key, mods) {
            (KeyCode::Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT)
                if self.handed_over
                    || (c == '/'
                        && self.phase == Phase::Compose
                        && self.source.text.is_empty()) =>
            {
                self.handed_over = true;
                return Action::Type(c);
            }
            (KeyCode::Enter, KeyModifiers::NONE) => return self.submit(),
            (KeyCode::Enter, KeyModifiers::ALT) => return Self::send(&self.source),
            (KeyCode::Enter, KeyModifiers::SHIFT | KeyModifiers::SUPER) => self.insert("\n"),
            (KeyCode::Tab, KeyModifiers::NONE) => return self.toggle_breakdown(),
            (KeyCode::PageUp, KeyModifiers::NONE) => self.view.scroll_by(-self.view.page()),
            (KeyCode::PageDown, KeyModifiers::NONE) => self.view.scroll_by(self.view.page()),
            (KeyCode::Escape, KeyModifiers::NONE) => {
                if self.phase == Phase::Compose {
                    // Leaving with Esc discards the text. Other ways out, such
                    // as switching tabs, keep it as the pane's draft.
                    self.source = Editor::default();
                    return Action::Close;
                }
                self.breakdown = Breakdown::None;
                self.phase = Phase::Compose;
                self.view.anchor = Anchor::Cursor;
            }
            // An empty buffer has nothing to delete, so Backspace leaves it.
            (KeyCode::Backspace, KeyModifiers::NONE)
                if self.phase == Phase::Compose && self.source.text.is_empty() =>
            {
                return Action::Close
            }
            _ => match self.editor_mut().key(key, mods) {
                Some(true) => self.text_changed(),
                Some(false) => self.view.anchor = Anchor::Cursor,
                None => {}
            },
        }
        Action::None
    }

    fn hints(&self) -> &'static str {
        match &self.phase {
            Phase::Compose if translate_input::is_plain_command(self.source.text.trim()) => {
                "Enter send as typed   Shift+Enter new line   Esc discard"
            }
            Phase::Compose => {
                "Enter translate   Shift+Enter new line   Opt+Enter send original   Esc discard"
            }
            Phase::Translating { .. } => "Translating…   Esc cancel",
            Phase::Review => match self.breakdown {
                Breakdown::None => {
                    "Enter send   Tab break down   Opt+Enter send original   Esc edit source"
                }
                Breakdown::Loading { .. } => "Breaking down…   Enter send   Tab cancel",
                Breakdown::Ready { shown: true, .. } => {
                    "Enter send   Tab hide breakdown   Opt+Enter send original   Esc edit source"
                }
                Breakdown::Ready { shown: false, .. } => {
                    "Enter send   Tab show breakdown   Opt+Enter send original   Esc edit source"
                }
            },
        }
    }
}

/// Splits text into rows of at most `cols` cells, breaking at spaces or
/// around wide characters where possible. Rows are character ranges; a line break belongs to no row.
fn wrap(text: &str, cols: usize) -> Vec<(usize, usize)> {
    let cols = cols.max(2);
    let mut rows = vec![];
    let mut start = 0;
    for line in text.split('\n') {
        let chars: Vec<char> = line.chars().collect();
        let mut row = 0;
        let mut width = 0;
        let mut last_break = None;
        let mut idx = 0;
        while idx < chars.len() {
            let cell = grapheme_column_width(&chars[idx].to_string(), None);
            if width + cell > cols && idx > row {
                let end = last_break.filter(|at| *at > row).unwrap_or(idx);
                rows.push((start + row, start + end));
                row = end;
                idx = end;
                width = 0;
                last_break = None;
                continue;
            }
            if cell > 1 {
                last_break = Some(idx);
            }
            width += cell;
            idx += 1;
            if cell > 1 || chars[idx - 1] == ' ' {
                last_break = Some(idx);
            }
        }
        rows.push((start + row, start + chars.len()));
        start += chars.len() + 1;
    }
    rows
}

/// Cells a chunk's column takes: its words, or the role or meaning if longer.
fn chunk_width(chunk: &Chunk) -> usize {
    let words = chunk.parts.iter().map(|(text, _)| cells(text)).sum();
    cells(&chunk.role).max(cells(&chunk.meaning)).max(words)
}

fn cells(text: &str) -> usize {
    unicode_column_width(text, None)
}

/// Groups columns of these widths into lines of at most `cols` cells. A
/// column wider than that gets a line of its own.
fn column_lines(widths: &[usize], cols: usize) -> Vec<std::ops::Range<usize>> {
    let mut lines = vec![];
    let mut start = 0;
    let mut used = 0;
    for (idx, width) in widths.iter().enumerate() {
        if idx > start && used + width > cols {
            lines.push(start..idx);
            start = idx;
            used = 0;
        }
        used += width + CHUNK_GAP;
    }
    if start < widths.len() {
        lines.push(start..widths.len());
    }
    lines
}

/// The row a cursor is drawn on. At a soft wrap that is the start of the
/// next row, where the next character will land.
fn cursor_row(rows: &[(usize, usize)], cursor: usize) -> usize {
    rows.iter()
        .rposition(|(start, end)| (*start..=*end).contains(&cursor))
        .unwrap_or(rows.len().saturating_sub(1))
}

/// Rows the box may take of the `fits` its pane has. Long text leaves the
/// program's last output in sight; a breakdown may use the whole pane.
fn box_rows(fits: usize, breakdown: bool) -> usize {
    if breakdown {
        fits
    } else {
        (fits * 2 / 3).max(fits.min(MIN_BOX_ROWS))
    }
}

/// Where the parts of the body start, in rows.
struct Layout {
    total: usize,
    cursor: usize,
    english: usize,
    breakdown: usize,
}

/// What the view keeps in sight until the user scrolls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Anchor {
    Cursor,
    English,
    Breakdown,
    Free,
}

/// The part of the body on screen.
#[derive(Debug)]
struct View {
    anchor: Anchor,
    scroll: usize,
    rows: usize,
    total: usize,
}

impl View {
    fn new() -> Self {
        Self {
            anchor: Anchor::Cursor,
            scroll: 0,
            rows: 0,
            total: 0,
        }
    }

    fn overflows(&self) -> bool {
        self.total > self.rows
    }

    fn range(&self) -> std::ops::Range<usize> {
        self.scroll..(self.scroll + self.rows).min(self.total)
    }

    /// Fits the body into `room` rows, one of which says there is more if
    /// it does not fit.
    fn place(&mut self, room: usize, layout: &Layout) {
        self.total = layout.total;
        self.rows = if layout.total <= room {
            layout.total
        } else {
            room.saturating_sub(1).max(1)
        };
        self.scroll = match self.anchor {
            Anchor::Cursor => self
                .scroll
                .min(layout.cursor)
                .max((layout.cursor + 1).saturating_sub(self.rows)),
            Anchor::English => layout.english,
            // Under the English it explains, unless that leaves little of it.
            Anchor::Breakdown if layout.breakdown - layout.english <= self.rows / 2 => {
                layout.english
            }
            Anchor::Breakdown => layout.breakdown,
            Anchor::Free => self.scroll,
        }
        .min(self.total - self.rows);
    }

    fn scroll_by(&mut self, rows: isize) {
        if self.overflows() {
            self.anchor = Anchor::Free;
            self.scroll = self
                .scroll
                .saturating_add_signed(rows)
                .min(self.total - self.rows);
        }
    }

    fn page(&self) -> isize {
        self.rows.saturating_sub(1).max(1) as isize
    }
}

fn slice(text: &str, start: usize, end: usize) -> String {
    text.chars()
        .skip(start)
        .take(end.saturating_sub(start))
        .map(|c| if c == '\t' { ' ' } else { c })
        .collect()
}

/// Option+E and friends report their pending accent as a composition too.
/// Those type a single letter and must keep going to the program.
fn is_input_method_text(composing: &str) -> bool {
    composing
        .chars()
        .any(|c| c.is_alphanumeric() && !('\u{02b0}'..='\u{02ff}').contains(&c))
}

/// Cmd shortcuts that edit the buffer itself. Their bindings, such as Cmd+Left
/// sending Ctrl+A, are written for the shell.
fn edits_buffer(phys: Option<PhysKeyCode>, mods: Modifiers, action: &KeyAssignment) -> bool {
    (mods == Modifiers::SUPER && matches!(phys, Some(PhysKeyCode::A | PhysKeyCode::X)))
        || matches!(
            action,
            KeyAssignment::SendKey(_)
                | KeyAssignment::SendString(_)
                | KeyAssignment::Nop
                | KeyAssignment::DisableDefaultAssignment
        )
}

fn is_password_input(pane: &dyn Pane) -> bool {
    match pane.get_metadata() {
        Value::Object(meta) => matches!(
            meta.get(&Value::String("password_input".to_string())),
            Some(Value::Bool(true))
        ),
        _ => false,
    }
}

struct Colors {
    text: LinearRgba,
    muted: LinearRgba,
    accent: LinearRgba,
    role: LinearRgba,
    background: LinearRgba,
    border: LinearRgba,
}

fn blend(from: SrgbaTuple, to: SrgbaTuple, amount: f32) -> LinearRgba {
    let mix = |a: f32, b: f32| a + (b - a) * amount;
    SrgbaTuple(mix(from.0, to.0), mix(from.1, to.1), mix(from.2, to.2), 1.0).to_linear()
}

pub struct TranslateInput {
    element: RefCell<Option<Vec<ComputedElement>>>,
    /// Where the box was last drawn, in window pixels.
    bounds: Cell<RectF>,
    pane_id: PaneId,
    state: RefCell<State>,
}

/// One text of the body, wrapped, with any composition in progress in it.
struct Field {
    tag: &'static str,
    text: String,
    rows: Vec<(usize, usize)>,
    cursor: usize,
    /// None while the text is not the one being edited.
    cursor_row: Option<usize>,
    preedit: std::ops::Range<usize>,
    selected: bool,
}

impl Field {
    /// `composing` is None for a text that is not being edited.
    fn new(tag: &'static str, editor: &Editor, composing: Option<&str>, cols: usize) -> Self {
        let mut text = editor.text.clone();
        let mut cursor = editor.cursor;
        let mut preedit = 0..0;
        if let Some(composing) = composing.filter(|text| !text.is_empty()) {
            if editor.all_selected {
                text.clear();
                cursor = 0;
            }
            let at = text
                .char_indices()
                .nth(cursor)
                .map_or(text.len(), |(byte, _)| byte);
            text.insert_str(at, composing);
            preedit = cursor..cursor + composing.chars().count();
            cursor = preedit.end;
        }
        let rows = wrap(&text, cols);
        Self {
            tag,
            cursor_row: composing.map(|_| cursor_row(&rows, cursor)),
            selected: editor.all_selected && composing == Some(""),
            text,
            rows,
            cursor,
            preedit,
        }
    }

    /// The element for one row, and which of its children is the caret.
    fn row(
        &self,
        row: usize,
        label: &str,
        font: &Rc<wezterm_font::LoadedFont>,
        metrics: &RenderMetrics,
        colors: &Colors,
    ) -> (Element, Option<usize>) {
        let (start, end) = self.rows[row];
        let mut kids = vec![TranslateInput::text(
            font,
            format!("{label:<TAG_COLS$}"),
            colors.muted,
        )];
        let mut caret_kid = None;
        let caret = (self.cursor_row == Some(row)).then_some(self.cursor);
        let mut cuts = vec![start, end];
        cuts.extend(
            [Some(self.preedit.start), Some(self.preedit.end), caret]
                .iter()
                .flatten()
                .copied()
                .filter(|cut| (start..=end).contains(cut)),
        );
        cuts.sort_unstable();
        cuts.dedup();
        if caret == Some(start) {
            caret_kid = Some(kids.len());
            kids.push(TranslateInput::caret(font, metrics, colors.accent));
        }
        for pair in cuts.windows(2) {
            let color = if self.preedit.contains(&pair[0]) {
                colors.accent
            } else if self.cursor_row.is_some() {
                colors.text
            } else {
                colors.muted
            };
            let mut element =
                TranslateInput::text(font, slice(&self.text, pair[0], pair[1]), color);
            if self.selected {
                element = element.colors(ElementColors {
                    border: BorderColor::default(),
                    bg: colors.text.into(),
                    text: colors.background.into(),
                });
            }
            kids.push(element);
            if caret == Some(pair[1]) {
                caret_kid = Some(kids.len());
                kids.push(TranslateInput::caret(font, metrics, colors.accent));
            }
        }
        (TranslateInput::row(font, kids), caret_kid)
    }
}

impl TranslateInput {
    fn save_draft(&self, term_window: &TermWindow) {
        let draft = self.state.borrow().source.text.clone();
        term_window.pane_state(self.pane_id).translate_draft = draft;
    }

    fn act(&self, action: Action, term_window: &mut TermWindow) {
        match action {
            Action::None => {}
            Action::Close => term_window.cancel_modal(),
            Action::Type(c) => {
                term_window.cancel_modal();
                let Some(pane) = Mux::get().get_pane(self.pane_id) else {
                    return;
                };
                match term_window.send_terminal_input_key(
                    &pane,
                    KeyCode::Char(c),
                    KeyModifiers::NONE,
                    true,
                    None,
                ) {
                    Ok(()) => term_window.maybe_scroll_to_bottom_for_input(&pane),
                    Err(err) => log::error!("translate input: {err:#}"),
                }
            }
            Action::Translate { request, source } => self.run(
                term_window,
                move || translate_input::translate(&source),
                move |state, result| state.finish(request, result),
            ),
            Action::BreakDown {
                request,
                english,
                source,
            } => self.run(
                term_window,
                move || translate_input::break_down(&english, &source),
                move |state, result| state.finish_breakdown(request, result),
            ),
            Action::Send(text) => {
                if let Err(err) = self.send(&text, term_window) {
                    log::error!("translate input: {err:#}");
                    self.state.borrow_mut().status = Some(format!("Could not send: {err}"));
                }
            }
        }
    }

    /// Runs `work` on a worker thread and hands its result to the buffer.
    fn run<T: Send + Sync + 'static>(
        &self,
        term_window: &TermWindow,
        work: impl FnOnce() -> T + Send + 'static,
        done: impl FnOnce(&mut State, T) + Send + Sync + 'static,
    ) {
        let Some(window) = term_window.window.clone() else {
            return;
        };
        let pane_id = self.pane_id;
        crate::thread_util::spawn_with_pool(move || {
            let result = work();
            window.notify(TermWindowNotif::Apply(Box::new(move |term_window| {
                Self::with_open(term_window, pane_id, |input| {
                    done(&mut input.state.borrow_mut(), result)
                });
            })));
        });
    }

    /// Runs `f` if this pane's buffer is still open when a worker or the
    /// clipboard answers.
    fn with_open(term_window: &mut TermWindow, pane_id: PaneId, f: impl FnOnce(&Self)) {
        let Some(modal) = term_window.get_modal() else {
            return;
        };
        if let Some(input) = modal
            .downcast_ref::<TranslateInput>()
            .filter(|input| input.pane_id == pane_id)
        {
            f(input);
            input.save_draft(term_window);
            term_window.invalidate_modal();
        }
    }

    fn send(&self, text: &str, term_window: &mut TermWindow) -> anyhow::Result<()> {
        let pane = Mux::get()
            .get_pane(self.pane_id)
            .context("the pane is gone")?;
        anyhow::ensure!(
            !is_password_input(&*pane),
            "the program is asking for a password"
        );
        let window = term_window.window.clone().context("the window is gone")?;
        let result = pane.send_paste(text);
        term_window.finish_terminal_input(&pane, result)?;

        {
            let mut state = term_window.pane_state(self.pane_id);
            state.translate_draft.clear();
            state.typed_line = TypedLine::default();
        }
        term_window.cancel_modal();
        term_window.maybe_scroll_to_bottom_for_input(&pane);

        let pane_id = self.pane_id;
        promise::spawn::spawn(async move {
            Timer::after(SUBMIT_DELAY).await;
            window.notify(TermWindowNotif::Apply(Box::new(move |term_window| {
                let Some(pane) = Mux::get().get_pane(pane_id) else {
                    return;
                };
                // Through the key encoder, so programs that turned on an
                // extended keyboard protocol see the Enter they expect.
                let result = pane
                    .key_down(KeyCode::Enter, KeyModifiers::NONE)
                    .and_then(|()| pane.key_up(KeyCode::Enter, KeyModifiers::NONE));
                if let Err(err) = term_window.finish_terminal_input(&pane, result) {
                    log::error!("translate input: submit failed: {err:#}");
                }
            })));
        })
        .detach();
        Ok(())
    }

    fn paste_from(&self, source: ClipboardPasteSource, term_window: &TermWindow) {
        let Some(window) = term_window.window.clone() else {
            return;
        };
        let clipboard = match source {
            ClipboardPasteSource::Clipboard => Clipboard::Clipboard,
            ClipboardPasteSource::PrimarySelection => Clipboard::PrimarySelection,
        };
        let pane_id = self.pane_id;
        let future = window.get_clipboard(clipboard);
        promise::spawn::spawn(async move {
            match future.await {
                Ok(text) => {
                    window.notify(TermWindowNotif::Apply(Box::new(move |term_window| {
                        Self::with_open(term_window, pane_id, |input| {
                            input.state.borrow_mut().insert(&text)
                        });
                    })));
                }
                Err(err) => log::warn!("failed to read clipboard for translate input: {err:#}"),
            }
        })
        .detach();
    }

    /// Whether the buffer's pane is still the one the user is looking at.
    /// Tabs can also change from the remote page or a script, which never
    /// pass through `perform_assignment`.
    fn is_current(&self, term_window: &TermWindow) -> bool {
        term_window
            .get_active_pane_no_overlay()
            .is_some_and(|pane| pane.pane_id() == self.pane_id)
            && term_window.pane_state(self.pane_id).overlay.is_none()
    }

    fn compute(&self, term_window: &mut TermWindow) -> anyhow::Result<Vec<ComputedElement>> {
        let Some(pos) = term_window
            .get_panes_to_render()
            .into_iter()
            .find(|pos| pos.pane.pane_id() == self.pane_id)
        else {
            return Ok(vec![]);
        };
        let font = term_window
            .fonts
            .default_font()
            .context("resolve translate input font")?;
        let metrics = RenderMetrics::with_font_metrics(&font.metrics());
        let cell_width = metrics.cell_size.width as f32;
        let cell_height = metrics.cell_size.height as f32;

        let palette = term_window.palette().clone();
        let colors = Colors {
            text: blend(palette.foreground, palette.background, 0.0),
            muted: blend(palette.foreground, palette.background, 0.3),
            accent: blend(palette.colors.0[3], palette.foreground, 0.2),
            role: blend(palette.colors.0[5], palette.foreground, 0.2),
            background: blend(palette.background, palette.foreground, 0.07),
            border: blend(palette.background, palette.foreground, 0.3),
        };

        let pane_cell = term_window.render_metrics.cell_size;
        let (_, padding_top) = term_window.padding_left_top();
        let origin_y = term_window.terminal_first_row_offset() + padding_top;
        let left = term_window.content_left_inset() + (pos.left as isize * pane_cell.width) as f32;
        let top = origin_y + (pos.top as isize * pane_cell.height) as f32;
        let bottom = top + (pos.height as isize * pane_cell.height) as f32;
        let width = (pos.width as isize * pane_cell.width) as f32;

        let pad_x = cell_width;
        let pad_y = (cell_height * 0.3).round();
        // One cell spare: the box layout drops a glyph that touches the edge.
        let cols = (((width - 2.0 * pad_x - 2.0) / cell_width) as usize).saturating_sub(1);
        let text_cols = cols.saturating_sub(TAG_COLS).max(2);

        let composing = match term_window.composition_status() {
            DeadKeyStatus::Composing(text) => text.clone(),
            DeadKeyStatus::None => String::new(),
        };

        let mut state = self.state.borrow_mut();
        let reviewing = state.phase == Phase::Review;
        let mut fields = vec![Field::new(
            Language::detect(&format!("{}{composing}", state.source.text)).tag(),
            &state.source,
            (!reviewing).then_some(composing.as_str()),
            text_cols,
        )];
        if reviewing {
            fields.push(Field::new(
                "EN",
                &state.english,
                Some(composing.as_str()),
                text_cols,
            ));
        }
        let breakdown = Self::breakdown_rows(
            &font,
            &colors,
            state.shown_breakdown(),
            text_cols,
            cell_width,
        );

        // The source, the English and the breakdown scroll as one body; the
        // status and the hints under them always show.
        let active = fields.len() - 1;
        let active_start: usize = fields[..active].iter().map(|f| f.rows.len()).sum();
        let text_rows = active_start + fields[active].rows.len();
        let layout = Layout {
            total: text_rows + breakdown.len(),
            cursor: active_start + fields[active].cursor_row.unwrap_or(0),
            english: active_start,
            breakdown: text_rows,
        };
        let footer = state
            .status
            .iter()
            .map(|status| wrap(status, text_cols).len())
            .sum::<usize>()
            + wrap(state.hints(), text_cols).len();
        // An underlined verb makes its row one pixel taller.
        let height = bottom - top - 2.0 * pad_y - 2.0;
        let fits = (height / (cell_height + 1.0)) as usize;
        let room = box_rows(fits, !breakdown.is_empty()).saturating_sub(footer);
        state.view.place(room, &layout);
        let shown = state.view.range();

        let mut rows: Vec<Element> = vec![];
        let mut caret_at = None;
        let mut first = 0;
        for field in &fields {
            let last = first + field.rows.len();
            for at in shown.start.max(first)..shown.end.min(last) {
                // The first row in sight carries the language tag.
                let label = if at == shown.start.max(first) {
                    field.tag
                } else {
                    ""
                };
                let (row, caret) = field.row(at - first, label, &font, &metrics, &colors);
                if let Some(kid) = caret {
                    caret_at = Some((rows.len(), kid));
                }
                rows.push(row);
            }
            first = last;
        }
        rows.extend(
            breakdown
                .into_iter()
                .enumerate()
                .filter(|(at, _)| shown.contains(&(text_rows + at)))
                .map(|(_, row)| row),
        );
        if state.view.overflows() {
            rows.push(Self::row(
                &font,
                vec![Self::text(
                    &font,
                    format!(
                        "{:TAG_COLS$}{}-{} of {}   Scroll or PgUp/PgDn for more",
                        "",
                        shown.start + 1,
                        shown.end,
                        layout.total
                    ),
                    colors.muted,
                )],
            ));
        }

        let mut line = |text: &str, color: LinearRgba| {
            for (start, end) in wrap(text, text_cols) {
                rows.push(Self::row(
                    &font,
                    vec![
                        Self::text(&font, " ".repeat(TAG_COLS), colors.muted),
                        Self::text(&font, slice(text, start, end), color),
                    ],
                ));
            }
        };
        if let Some(status) = &state.status {
            line(status, colors.accent);
        }
        line(state.hints(), colors.muted);
        drop(state);

        let element = Element::new(&font, ElementContent::Children(rows))
            .colors(ElementColors {
                border: BorderColor::new(colors.border),
                bg: colors.background.into(),
                text: colors.text.into(),
            })
            .padding(BoxDimension {
                left: Dimension::Pixels(pad_x),
                right: Dimension::Pixels(pad_x),
                top: Dimension::Pixels(pad_y),
                bottom: Dimension::Pixels(pad_y),
            })
            .border(BoxDimension::new(Dimension::Pixels(1.0)))
            .min_width(Some(Dimension::Pixels(width - 2.0 * pad_x - 2.0)))
            .display(DisplayType::Block);

        let dimensions = term_window.dimensions;
        let mut computed = term_window.compute_element(
            &LayoutContext {
                height: DimensionContext {
                    dpi: dimensions.dpi as f32,
                    pixel_max: dimensions.pixel_height as f32,
                    pixel_cell: cell_height,
                },
                width: DimensionContext {
                    dpi: dimensions.dpi as f32,
                    pixel_max: dimensions.pixel_width as f32,
                    pixel_cell: cell_width,
                },
                bounds: euclid::rect(left, 0.0, width, dimensions.pixel_height as f32),
                metrics: &metrics,
                gl_state: term_window
                    .render_state
                    .as_ref()
                    .context("no render state")?,
                zindex: 100,
            },
            &element,
        )?;
        let y = (bottom - computed.bounds.height()).max(top).round();
        computed.translate(euclid::vec2(0.0, y - computed.bounds.min_y()));
        self.bounds.set(computed.bounds);

        if let Some(caret) = caret_at.and_then(|(row, kid)| {
            let row = Self::child(&computed, row)?;
            Self::child(row, kid)
        }) {
            // The input method places its candidate window from this.
            let rect = Rect::new(
                Point::new(
                    caret.content_rect.min_x().floor() as isize,
                    caret.content_rect.min_y().floor() as isize,
                ),
                Size::new(2, metrics.cell_size.height),
            );
            if let Some(window) = &term_window.window {
                window.set_text_cursor_position(rect);
            }
        }
        Ok(vec![computed])
    }

    /// Each sentence as its pattern, then its chunks side by side with their
    /// role and meaning under them.
    fn breakdown_rows(
        font: &Rc<wezterm_font::LoadedFont>,
        colors: &Colors,
        sentences: &[Sentence],
        cols: usize,
        cell_width: f32,
    ) -> Vec<Element> {
        let indent = || Self::text(font, " ".repeat(TAG_COLS), colors.muted);
        let mut rows = vec![];
        for sentence in sentences {
            rows.push(Self::row(font, vec![indent()]));
            let heading = [
                (&sentence.kind, colors.accent),
                (&sentence.pattern, colors.text),
            ];
            if cells(&sentence.kind) + CHUNK_GAP + cells(&sentence.pattern) <= cols {
                let mut kids = vec![indent()];
                for (text, color) in heading {
                    if !text.is_empty() {
                        kids.push(Self::text(font, text, color));
                        kids.push(Self::text(font, " ".repeat(CHUNK_GAP), color));
                    }
                }
                rows.push(Self::row(font, kids));
            } else {
                for (text, color) in heading {
                    for (start, end) in wrap(text, cols) {
                        let text = Self::text(font, slice(text, start, end), color);
                        rows.push(Self::row(font, vec![indent(), text]));
                    }
                }
            }
            let widths: Vec<usize> = sentence.chunks.iter().map(chunk_width).collect();
            for line in column_lines(&widths, cols) {
                // One chunk wider than the box: wrap it instead of clipping.
                if widths[line.start] > cols {
                    let chunk = &sentence.chunks[line.start];
                    for (text, color) in [
                        (
                            chunk.parts.iter().map(|(text, _)| text.as_str()).collect(),
                            colors.text,
                        ),
                        (chunk.role.clone(), colors.role),
                        (chunk.meaning.clone(), colors.muted),
                    ] {
                        for (start, end) in wrap(&text, cols) {
                            let text = Self::text(font, slice(&text, start, end), color);
                            rows.push(Self::row(font, vec![indent(), text]));
                        }
                    }
                    continue;
                }
                let columns = |cell: &dyn Fn(&Chunk) -> Vec<Element>| {
                    let mut kids = vec![indent()];
                    for idx in line.clone() {
                        let width = (widths[idx] + CHUNK_GAP) as f32 * cell_width;
                        kids.push(
                            Element::new(
                                font,
                                ElementContent::Children(cell(&sentence.chunks[idx])),
                            )
                            .min_width(Some(Dimension::Pixels(width))),
                        );
                    }
                    Self::row(font, kids)
                };
                rows.push(columns(&|chunk| {
                    chunk
                        .parts
                        .iter()
                        .map(|(text, verb)| {
                            if *verb {
                                Self::underlined(font, text, colors.accent)
                            } else {
                                Self::text(font, text, colors.text)
                            }
                        })
                        .collect()
                }));
                rows.push(columns(&|chunk| {
                    vec![Self::text(font, &chunk.role, colors.role)]
                }));
                rows.push(columns(&|chunk| {
                    vec![Self::text(font, &chunk.meaning, colors.muted)]
                }));
            }
        }
        rows
    }

    fn child(element: &ComputedElement, idx: usize) -> Option<&ComputedElement> {
        match &element.content {
            ComputedElementContent::Children(kids) => kids.get(idx),
            _ => None,
        }
    }

    fn text(
        font: &Rc<wezterm_font::LoadedFont>,
        text: impl Into<String>,
        color: LinearRgba,
    ) -> Element {
        Element::new(font, ElementContent::Text(text.into())).colors(ElementColors {
            border: BorderColor::default(),
            bg: InheritableColor::Inherited,
            text: color.into(),
        })
    }

    /// Makes its row one pixel taller: a line drawn inside the row's height
    /// would be covered by the background of the next one.
    fn underlined(font: &Rc<wezterm_font::LoadedFont>, text: &str, color: LinearRgba) -> Element {
        Self::text(font, text, color)
            .colors(ElementColors {
                border: BorderColor::new(color),
                bg: InheritableColor::Inherited,
                text: color.into(),
            })
            .border(BoxDimension {
                bottom: Dimension::Pixels(1.0),
                ..BoxDimension::default()
            })
    }

    fn row(font: &Rc<wezterm_font::LoadedFont>, kids: Vec<Element>) -> Element {
        Element::new(font, ElementContent::Children(kids)).display(DisplayType::Block)
    }

    /// Drawn over the insertion point; the negative margin keeps it from
    /// taking layout width.
    fn caret(
        font: &Rc<wezterm_font::LoadedFont>,
        metrics: &RenderMetrics,
        color: LinearRgba,
    ) -> Element {
        Element::new(font, ElementContent::Text(String::new()))
            .min_width(Some(Dimension::Pixels(2.0)))
            .min_height(Some(Dimension::Pixels(metrics.cell_size.height as f32)))
            .margin(BoxDimension {
                left: Dimension::Pixels(0.0),
                right: Dimension::Pixels(-2.0),
                top: Dimension::Pixels(0.0),
                bottom: Dimension::Pixels(0.0),
            })
            .colors(ElementColors {
                border: BorderColor::default(),
                bg: color.into(),
                text: color.into(),
            })
    }
}

impl Modal for TranslateInput {
    /// Menu key equivalents reach us here before `keyDown`. Anything declined
    /// closes the buffer; the draft is kept and Cmd+E brings it back.
    fn perform_assignment(&self, assignment: &KeyAssignment, term_window: &mut TermWindow) -> bool {
        match assignment {
            KeyAssignment::CopyTo(destination) => {
                let state = self.state.borrow();
                let editor = state.editor();
                if editor.all_selected {
                    term_window.copy_to_clipboard(*destination, editor.text.clone());
                }
                true
            }
            KeyAssignment::PasteFrom(source) => {
                self.paste_from(*source, term_window);
                true
            }
            KeyAssignment::EmitEvent(name) if name == EVENT_NAME => {
                term_window.pane_state(self.pane_id).translate_armed = false;
                term_window.cancel_modal();
                term_window.show_toast("Translate Input off for this pane".to_string());
                true
            }
            _ => false,
        }
    }

    fn mouse_event(&self, event: MouseEvent, term_window: &mut TermWindow) -> anyhow::Result<()> {
        // Clicks must not lose what was typed. The wheel scrolls a buffer that
        // does not fit, and elsewhere the reply above it, which still has to
        // scroll while writing the next message.
        let rows = match event.button {
            wezterm_term::MouseButton::WheelUp(rows) => -(rows as isize),
            wezterm_term::MouseButton::WheelDown(rows) => rows as isize,
            _ => return Ok(()),
        };
        if matches!(event.kind, wezterm_term::MouseEventKind::Press) {
            let over = term_window
                .mouse
                .current_mouse_event
                .as_ref()
                .is_some_and(|event| {
                    let (x, y) = (event.coords.x as f32, event.coords.y as f32);
                    self.bounds.get().contains(euclid::point2(x, y))
                });
            if over && self.state.borrow().view.overflows() {
                self.state.borrow_mut().view.scroll_by(rows);
                term_window.invalidate_modal();
                return Ok(());
            }
            if let Some(pane) = Mux::get().get_pane(self.pane_id) {
                if !pane.is_alt_screen_active() {
                    term_window.scroll_by_current_event_wheel_delta(&pane)?;
                }
            }
        }
        Ok(())
    }

    fn key_down(
        &self,
        key: KeyCode,
        mods: KeyModifiers,
        term_window: &mut TermWindow,
    ) -> anyhow::Result<bool> {
        if !self.is_current(term_window) {
            term_window.cancel_modal();
            return Ok(true);
        }
        let action = self.state.borrow_mut().key(key, mods);
        self.save_draft(term_window);
        self.act(action, term_window);
        term_window.invalidate_modal();
        Ok(true)
    }

    fn computed_element(
        &self,
        term_window: &mut TermWindow,
    ) -> anyhow::Result<Ref<'_, [ComputedElement]>> {
        if !self.is_current(term_window) {
            self.element.borrow_mut().replace(vec![]);
            term_window.cancel_modal();
        } else if self.element.borrow().is_none() {
            let element = self.compute(term_window)?;
            self.element.borrow_mut().replace(element);
        }
        Ok(Ref::map(self.element.borrow(), |value| {
            value.as_deref().unwrap_or(&[])
        }))
    }

    fn reconfigure(&self, _term_window: &mut TermWindow) {
        self.element.borrow_mut().take();
    }
}

impl TermWindow {
    fn open_translate_input(&mut self, pane_id: PaneId) {
        let draft = self.pane_state(pane_id).translate_draft.clone();
        self.set_modal(Rc::new(TranslateInput {
            element: RefCell::new(None),
            bounds: Cell::new(RectF::default()),
            pane_id,
            state: RefCell::new(State::new(draft)),
        }));
    }

    /// Cmd+E with the buffer closed. With it open, the modal handles the
    /// event first and turns it off.
    pub(super) fn show_translate_input(&mut self, pane: &Arc<dyn Pane>) {
        let pane_id = pane.pane_id();
        if self.pane_state(pane_id).overlay.is_some() {
            return;
        }
        if is_password_input(&**pane) {
            self.show_toast("Translate Input is unavailable at a password prompt".to_string());
            return;
        }
        self.pane_state(pane_id).translate_armed = true;
        self.open_translate_input(pane_id);
    }

    /// Keys the modal would otherwise get wrong, taken from the raw event.
    ///
    /// Shift+Enter: with an input method active, AppKit turns it into
    /// `insertNewline:`, which arrives as a plain Enter and would submit.
    ///
    /// Cmd shortcuts: the window intercepts Cmd+letter ahead of the menu, so
    /// Cmd+V arrives as a key and never as the menu's `PasteFrom`.
    pub(super) fn translate_input_raw_key(&mut self, key: &RawKeyEvent) {
        if !key.key_is_down || *self.composition_status() != DeadKeyStatus::None {
            return;
        }
        let Some(modal) = self.get_modal() else {
            return;
        };
        if modal.downcast_ref::<TranslateInput>().is_none() {
            return;
        }
        let mods = key.modifiers.remove_positional_mods();
        if mods == Modifiers::SHIFT && key.phys_code == Some(PhysKeyCode::Return) {
            match modal.key_down(KeyCode::Enter, KeyModifiers::SHIFT, self) {
                Ok(_) => key.set_handled(),
                Err(err) => log::error!("translate input: {err:#}"),
            }
            return;
        }
        if !mods.contains(Modifiers::SUPER) {
            return;
        }
        let Some(pane) = self.get_active_pane_no_overlay() else {
            return;
        };
        let Some(action) = self.raw_key_assignment(&pane, key) else {
            return;
        };
        if edits_buffer(key.phys_code, mods, &action) {
            return;
        }
        if let Err(err) = self.perform_key_assignment(&pane, &action) {
            log::error!("translate input: {action:?} failed: {err:#}");
        }
        key.set_handled();
    }

    /// Called for every composition change, before it is drawn.
    pub(super) fn translate_input_composition_changed(&mut self) {
        if let Some(modal) = self.get_modal() {
            if let Some(input) = modal.downcast_ref::<TranslateInput>() {
                if *self.composition_status() != DeadKeyStatus::None {
                    input.state.borrow_mut().view.anchor = Anchor::Cursor;
                }
                self.invalidate_modal();
            }
            return;
        }
        let starts_text = matches!(
            self.composition_status(),
            DeadKeyStatus::Composing(text) if is_input_method_text(text)
        );
        if !starts_text {
            return;
        }
        let Some(pane) = self.get_active_pane_no_overlay() else {
            return;
        };
        let pane_id = pane.pane_id();
        {
            let state = self.pane_state(pane_id);
            if !state.translate_armed || state.overlay.is_some() || state.typed_line.command {
                return;
            }
        }
        if crate::tabbar::foreground_agent_cli(&*pane).is_some() && !is_password_input(&*pane) {
            self.open_translate_input(pane_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: KeyModifiers = KeyModifiers::NONE;

    fn type_text(state: &mut State, text: &str) {
        for c in text.chars() {
            assert_eq!(state.key(KeyCode::Char(c), NONE), Action::None);
        }
    }

    fn sentence() -> Sentence {
        Sentence {
            kind: "祈使句".to_string(),
            pattern: "Fix ...".to_string(),
            chunks: vec![],
        }
    }

    fn break_down(state: &mut State, expected: &str) -> u64 {
        match state.key(KeyCode::Tab, NONE) {
            Action::BreakDown {
                request, english, ..
            } => {
                assert_eq!(english, expected);
                request
            }
            other => panic!("expected a breakdown request, got {:?}", other),
        }
    }

    fn translate(state: &mut State) -> u64 {
        match state.key(KeyCode::Enter, NONE) {
            Action::Translate { request, .. } => request,
            other => panic!("expected a request, got {:?}", other),
        }
    }

    #[test]
    fn enter_translates_then_sends_the_english() {
        let mut state = State::new(String::new());
        type_text(&mut state, "直して");
        let request = translate(&mut state);
        // A second Enter while waiting must not send anything.
        assert_eq!(state.key(KeyCode::Enter, NONE), Action::None);
        state.finish(request, Ok("Fix it".to_string()));
        type_text(&mut state, "!");
        assert_eq!(
            state.key(KeyCode::Enter, NONE),
            Action::Send("Fix it!".to_string())
        );
        assert_eq!(state.source.text, "直して");
    }

    #[test]
    fn failure_keeps_the_source_and_sends_nothing() {
        let mut state = State::new("直して".to_string());
        let request = translate(&mut state);
        state.finish(request, Err("Timed out".to_string()));
        assert_eq!(state.phase, Phase::Compose);
        assert_eq!(state.source.text, "直して");
        assert_eq!(state.status.as_deref(), Some("Timed out. Nothing was sent"));
        assert_ne!(translate(&mut state), request);
    }

    #[test]
    fn stale_answers_are_ignored() {
        let mut state = State::new("直して".to_string());
        let first = translate(&mut state);
        type_text(&mut state, "ね");
        assert_eq!(state.phase, Phase::Compose);
        state.finish(first, Ok("Fix it".to_string()));
        assert_eq!(state.phase, Phase::Compose);

        let second = translate(&mut state);
        assert_eq!(state.key(KeyCode::Escape, NONE), Action::None);
        state.finish(second, Ok("Fix it".to_string()));
        assert_eq!(state.phase, Phase::Compose);
    }

    #[test]
    fn only_tab_asks_for_a_breakdown_and_then_toggles_it() {
        let mut state = State::new("直して".to_string());
        assert_eq!(state.key(KeyCode::Tab, NONE), Action::None);
        let request = translate(&mut state);
        assert_eq!(state.key(KeyCode::Tab, NONE), Action::None);
        state.finish(request, Ok("Fix it".to_string()));
        assert_eq!(state.breakdown, Breakdown::None);

        let first = break_down(&mut state, "Fix it");
        // A second Tab cancels, and its late answer changes nothing.
        assert_eq!(state.key(KeyCode::Tab, NONE), Action::None);
        state.finish_breakdown(first, Ok(vec![sentence()]));
        assert!(state.shown_breakdown().is_empty());

        let second = break_down(&mut state, "Fix it");
        state.finish_breakdown(second, Ok(vec![sentence()]));
        assert_eq!(state.shown_breakdown().len(), 1);
        // Hiding and showing it again needs no new request.
        assert_eq!(state.key(KeyCode::Tab, NONE), Action::None);
        assert!(state.shown_breakdown().is_empty());
        assert_eq!(state.key(KeyCode::Tab, NONE), Action::None);
        assert_eq!(state.shown_breakdown().len(), 1);

        type_text(&mut state, "!");
        assert!(state.shown_breakdown().is_empty());
        let third = break_down(&mut state, "Fix it!");
        // A failure leaves the English ready to send.
        state.finish_breakdown(third, Err("Timed out".to_string()));
        assert_eq!(state.status.as_deref(), Some("Timed out"));
        assert_eq!(
            state.key(KeyCode::Enter, NONE),
            Action::Send("Fix it!".to_string())
        );
    }

    #[test]
    fn a_running_breakdown_does_not_hold_up_sending() {
        let mut state = State::new("直して".to_string());
        let request = translate(&mut state);
        state.finish(request, Ok("Fix it".to_string()));
        break_down(&mut state, "Fix it");
        assert_eq!(
            state.key(KeyCode::Enter, NONE),
            Action::Send("Fix it".to_string())
        );
        state.key(KeyCode::Escape, NONE);
        assert_eq!(state.breakdown, Breakdown::None);
    }

    #[test]
    fn breakdown_columns_fill_a_line_before_the_next() {
        assert_eq!(column_lines(&[5, 5, 5, 5], 19), [0..3, 3..4]);
        assert_eq!(column_lines(&[5, 5, 5], 18), [0..2, 2..3]);
        assert_eq!(column_lines(&[30, 5], 18), [0..1, 1..2]);
        assert!(column_lines(&[], 18).is_empty());

        let chunk = |parts: &[(&str, bool)], role: &str, meaning: &str| Chunk {
            parts: parts
                .iter()
                .map(|(t, verb)| (t.to_string(), *verb))
                .collect(),
            role: role.to_string(),
            meaning: meaning.to_string(),
        };
        let words = [("to ", false), ("support", true), (" zones,", false)];
        assert_eq!(chunk_width(&chunk(&words, "目的状语", "以支持时区")), 17);
        assert_eq!(chunk_width(&chunk(&[("it", false)], "宾语从句", "它")), 8);
    }

    #[test]
    fn escape_steps_back_before_closing() {
        let mut state = State::new("直して".to_string());
        let request = translate(&mut state);
        state.finish(request, Ok("Fix it".to_string()));
        assert_eq!(state.key(KeyCode::Escape, NONE), Action::None);
        assert_eq!(state.editor().text, "直して");
        assert_eq!(state.key(KeyCode::Escape, NONE), Action::Close);
        // Leaving discards the text, so no draft of it is kept.
        assert_eq!(state.source.text, "");
    }

    #[test]
    fn commands_and_originals_skip_the_model() {
        let mut state = State::new("/help".to_string());
        assert_eq!(
            state.key(KeyCode::Enter, NONE),
            Action::Send("/help".to_string())
        );
        let mut state = State::new("直して".to_string());
        assert_eq!(
            state.key(KeyCode::Enter, KeyModifiers::ALT),
            Action::Send("直して".to_string())
        );
        let mut state = State::new("  \n ".to_string());
        assert_eq!(state.key(KeyCode::Enter, NONE), Action::None);
        assert_eq!(state.key(KeyCode::Enter, KeyModifiers::ALT), Action::None);
    }

    #[test]
    fn a_slash_in_an_empty_buffer_goes_to_the_program() {
        let mut state = State::new(String::new());
        assert_eq!(state.key(KeyCode::Char('/'), NONE), Action::Type('/'));
        // The rest of a text committed together with it follows.
        assert_eq!(state.key(KeyCode::Char('看'), NONE), Action::Type('看'));
        assert_eq!(state.source.text, "");

        let mut state = State::new(String::new());
        type_text(&mut state, "看 /tmp");
        translate(&mut state);

        // Pasted, it stays in the buffer and is sent untranslated.
        let mut state = State::new(String::new());
        state.insert("/review 帮我看下");
        assert!(state.hints().starts_with("Enter send as typed"));
        assert_eq!(
            state.key(KeyCode::Enter, NONE),
            Action::Send("/review 帮我看下".to_string())
        );
    }

    #[test]
    fn typed_line_knows_a_slash_command() {
        const CTRL: KeyModifiers = KeyModifiers::CTRL;
        let typed = |text: &str| {
            let mut line = TypedLine::default();
            for c in text.chars() {
                line.key(KeyCode::Char(c), NONE);
            }
            line
        };
        assert!(typed("/rev").command);
        assert!(!typed("a/b").command);

        // Leaving the line, by any of these, ends the command.
        for (key, mods) in [
            (KeyCode::Enter, NONE),
            (KeyCode::Escape, NONE),
            (KeyCode::Char('c'), CTRL),
            (KeyCode::Char('u'), CTRL),
        ] {
            let mut line = typed("/rev");
            line.key(key, mods);
            assert!(!line.command, "{:?}", key);
            line.key(KeyCode::Char('/'), NONE);
            assert!(line.command, "{:?}", key);
        }
        let mut line = typed("/r");
        line.key(KeyCode::Backspace, NONE);
        assert!(line.command);
        line.key(KeyCode::Backspace, NONE);
        assert!(!line.command);

        // Keys that type nothing or continue the message change nothing.
        let mut line = typed("/review");
        line.key(KeyCode::Tab, NONE);
        line.key(KeyCode::LeftArrow, NONE);
        line.key(KeyCode::Enter, KeyModifiers::SHIFT);
        line.text("\u{1b}[1;2D");
        line.text("看下");
        assert!(line.command);
        line.text("\u{15}");
        assert!(!line.command);
    }

    #[test]
    fn newline_keys_do_not_submit() {
        let mut state = State::new("a".to_string());
        for mods in [KeyModifiers::SHIFT, KeyModifiers::SUPER] {
            assert_eq!(state.key(KeyCode::Enter, mods), Action::None);
        }
        assert_eq!(state.source.text, "a\n\n");
    }

    #[test]
    fn editing_keys_work_on_wide_text() {
        let mut editor = Editor::new("修复 这个 测试".to_string());
        editor.key(KeyCode::Backspace, KeyModifiers::ALT);
        assert_eq!(editor.text, "修复 这个 ");
        editor.key(KeyCode::Home, NONE);
        editor.key(KeyCode::Delete, NONE);
        editor.insert("恢");
        assert_eq!(editor.text, "恢复 这个 ");
        editor.key(KeyCode::Char('a'), KeyModifiers::SUPER);
        editor.key(KeyCode::Char('x'), NONE);
        assert_eq!((editor.text.as_str(), editor.cursor), ("x", 1));

        let mut editor = Editor::new("abc\nd\nefg".to_string());
        editor.key(KeyCode::UpArrow, NONE);
        assert_eq!(editor.cursor, 5);
        editor.key(KeyCode::UpArrow, NONE);
        assert_eq!(editor.cursor, 1);
        editor.key(KeyCode::DownArrow, NONE);
        editor.key(KeyCode::DownArrow, NONE);
        assert_eq!(editor.cursor, 7);
    }

    #[test]
    fn wrapping_counts_cells_and_prefers_spaces() {
        let rows = |text: &str, cols| {
            wrap(text, cols)
                .into_iter()
                .map(|(start, end)| slice(text, start, end))
                .collect::<Vec<_>>()
        };
        assert_eq!(rows("fix the test", 8), ["fix the ", "test"]);
        assert_eq!(rows("修复测试", 5), ["修复", "测试"]);
        assert_eq!(rows("ab 修复测试", 8), ["ab 修复", "测试"]);
        assert_eq!(rows("a\n\nb", 5), ["a", "", "b"]);
        assert_eq!(rows("", 5), [""]);
        assert_eq!(rows("abcdefg", 3), ["abc", "def", "g"]);
        // Too narrow for a wide character still makes progress.
        assert_eq!(rows("修复", 1), ["修", "复"]);
    }

    #[test]
    fn cursor_stays_visible_in_long_text() {
        let rows = wrap("abcdef", 3);
        assert_eq!(cursor_row(&rows, 3), 1);
        assert_eq!(cursor_row(&rows, 6), 1);

        let mut view = View::new();
        let mut layout = Layout {
            total: 20,
            cursor: 19,
            english: 0,
            breakdown: 20,
        };
        // One of the seven rows is the one that says there is more.
        view.place(7, &layout);
        assert_eq!(view.range(), 14..20);
        // Moving up inside the view does not scroll it.
        layout.cursor = 15;
        view.place(7, &layout);
        assert_eq!(view.range(), 14..20);
        layout.cursor = 0;
        view.place(7, &layout);
        assert_eq!(view.range(), 0..6);
        view.place(20, &layout);
        assert_eq!(view.range(), 0..20);
        assert!(!view.overflows());
        // Too small a pane still shows something.
        view.place(0, &layout);
        assert_eq!(view.range(), 0..1);
    }

    #[test]
    fn long_text_scrolls_until_it_is_edited() {
        let mut state = State::new("行\n".repeat(30));
        let layout = |cursor| Layout {
            total: 31,
            cursor,
            english: 0,
            breakdown: 31,
        };
        state.view.place(11, &layout(30));
        assert_eq!(state.view.range(), 21..31);
        state.key(KeyCode::PageUp, NONE);
        state.view.place(11, &layout(30));
        assert_eq!(state.view.range(), 12..22);
        state.view.scroll_by(-100);
        assert_eq!(state.view.range(), 0..10);
        state.view.scroll_by(100);
        assert_eq!(state.view.range(), 21..31);
        state.view.scroll_by(-5);
        type_text(&mut state, "a");
        state.view.place(11, &layout(30));
        assert_eq!(state.view.range(), 21..31);
        // Text that fits has nowhere to go.
        state.view.place(40, &layout(30));
        state.key(KeyCode::PageUp, NONE);
        assert_eq!(state.view.anchor, Anchor::Cursor);
    }

    #[test]
    fn review_starts_at_the_english_and_its_breakdown() {
        let mut state = State::new("直して".to_string());
        let request = translate(&mut state);
        state.finish(request, Ok("Fix it".to_string()));
        let mut layout = Layout {
            total: 50,
            cursor: 44,
            english: 20,
            breakdown: 50,
        };
        state.view.place(11, &layout);
        assert_eq!(state.view.range(), 20..30);
        let request = break_down(&mut state, "Fix it");
        state.finish_breakdown(request, Ok(vec![sentence()]));
        layout.total = 70;
        state.view.place(11, &layout);
        assert_eq!(state.view.range(), 50..60);
        // Short English stays in sight above its breakdown.
        layout.breakdown = 22;
        state.view.place(11, &layout);
        assert_eq!(state.view.range(), 20..30);
        assert_eq!(box_rows(30, false), 20);
        assert_eq!(box_rows(30, true), 30);
        assert_eq!(box_rows(9, false), 8);
        assert_eq!(box_rows(5, false), 5);
    }

    #[test]
    fn only_input_methods_open_the_buffer() {
        for text in ["zhong", "に", "ㅎ", "中"] {
            assert!(is_input_method_text(text), "{}", text);
        }
        for text in ["", "´", "`", "¨", "ˆ", "˜"] {
            assert!(!is_input_method_text(text), "{}", text);
        }
    }

    #[test]
    fn command_shortcuts_leave_the_buffer_except_editing_ones() {
        let paste = KeyAssignment::PasteFrom(ClipboardPasteSource::Clipboard);
        let toggle = KeyAssignment::EmitEvent(EVENT_NAME.to_string());
        let newline = KeyAssignment::SendString("\n".to_string());
        let cmd = Modifiers::SUPER;
        assert!(!edits_buffer(Some(PhysKeyCode::V), cmd, &paste));
        assert!(!edits_buffer(Some(PhysKeyCode::E), cmd, &toggle));
        assert!(edits_buffer(Some(PhysKeyCode::Return), cmd, &newline));
        assert!(edits_buffer(Some(PhysKeyCode::A), cmd, &toggle));
        assert!(!edits_buffer(
            Some(PhysKeyCode::A),
            cmd | Modifiers::SHIFT,
            &toggle
        ));
    }
}
