//! json.rs — JSON-constrained sampling.
//!
//! A prefix validator over the JSON grammar. Each decode step, candidate
//! tokens whose decoded text would push the accumulated output off the
//! grammar are masked to -inf before sampling, so the model can only emit
//! structurally valid JSON. EOS is held back until the JSON is complete,
//! which forces the model to close what it opens; if the vocabulary cannot
//! produce any valid continuation the mask is dropped for that step rather
//! than feeding an all--inf distribution through softmax.
//!
//! Structure (objects/arrays/strings/literals/escapes) is strict; numbers
//! are accepted leniently (any run of [0-9.eE+-] that doesn't end on a
//! punctuation char) — the hot path stays simple, and the failure mode is
//! a syntactically odd number, not broken structure.

const LITERALS: [&str; 3] = ["true", "false", "null"];
const MAX_DEPTH: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ctx {
    Object,
    Array,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Expecting any value (root, after '[', or after a comma in an array).
    Value,
    /// Array: first element or ']'.
    ValueOrEnd,
    /// Object: first key or '}'.
    KeyOrEnd,
    /// Object after a comma: must be a key.
    Key,
    /// After a key: ':'.
    Colon,
    /// After a completed value inside a container.
    CommaOrEnd,
    /// Root value complete; only whitespace (or EOS) from here.
    Done,
}

/// Plain Copy state: the container stack is a fixed array so per-candidate
/// validation clones by value, no allocation on the per-token hot path.
#[derive(Clone, Copy)]
struct State {
    stack: [Ctx; MAX_DEPTH],
    depth: usize,
    phase: Phase,
    in_string: bool,
    escaped: bool,
    string_is_key: bool,
    /// Partial "true"/"false"/"null": (literal id, chars already matched).
    pending: Option<(u8, u8)>,
    number_active: bool,
    number_has_digit: bool,
    number_last: Option<char>,
}

impl State {
    fn new() -> Self {
        State {
            stack: [Ctx::Array; MAX_DEPTH],
            depth: 0,
            phase: Phase::Value,
            in_string: false,
            escaped: false,
            string_is_key: false,
            pending: None,
            number_active: false,
            number_has_digit: false,
            number_last: None,
        }
    }

    fn top(&self) -> Ctx {
        self.stack[self.depth - 1]
    }

    fn after_value(&mut self) {
        self.phase = if self.depth == 0 {
            Phase::Done
        } else {
            Phase::CommaOrEnd
        };
    }

    fn end_number(&mut self) -> Result<(), ()> {
        if !self.number_has_digit
            || matches!(
                self.number_last,
                Some('.') | Some('-') | Some('+') | Some('e') | Some('E')
            )
        {
            return Err(());
        }
        self.number_active = false;
        self.number_has_digit = false;
        self.number_last = None;
        // A terminated number is a completed value.
        self.after_value();
        Ok(())
    }

    fn feed(&mut self, c: char) -> Result<(), ()> {
        if self.in_string {
            if self.escaped {
                self.escaped = false;
                return Ok(());
            }
            match c {
                '\\' => {
                    self.escaped = true;
                    Ok(())
                }
                '"' => {
                    self.in_string = false;
                    if self.string_is_key {
                        self.phase = Phase::Colon;
                    } else {
                        self.after_value();
                    }
                    Ok(())
                }
                c if (c as u32) < 0x20 => Err(()),
                _ => Ok(()),
            }
        } else if let Some((lit, matched)) = self.pending {
            let full = LITERALS[lit as usize];
            let expect = full.as_bytes()[matched as usize] as char;
            if c != expect {
                return Err(());
            }
            let m = matched + 1;
            if m as usize == full.len() {
                self.pending = None;
                self.after_value();
            } else {
                self.pending = Some((lit, m));
            }
            Ok(())
        } else if self.number_active {
            if c.is_ascii_digit() {
                self.number_has_digit = true;
                self.number_last = Some(c);
                return Ok(());
            }
            if matches!(c, '.' | 'e' | 'E' | '+' | '-') {
                self.number_last = Some(c);
                return Ok(());
            }
            self.end_number()?;
            self.feed(c)
        } else {
            match c {
                ' ' | '\t' | '\n' | '\r' => Ok(()),
                '{' if matches!(self.phase, Phase::Value | Phase::ValueOrEnd) => {
                    if self.depth >= MAX_DEPTH {
                        return Err(());
                    }
                    self.stack[self.depth] = Ctx::Object;
                    self.depth += 1;
                    self.phase = Phase::KeyOrEnd;
                    Ok(())
                }
                '[' if matches!(self.phase, Phase::Value | Phase::ValueOrEnd) => {
                    if self.depth >= MAX_DEPTH {
                        return Err(());
                    }
                    self.stack[self.depth] = Ctx::Array;
                    self.depth += 1;
                    self.phase = Phase::ValueOrEnd;
                    Ok(())
                }
                '"'
                    if matches!(
                        self.phase,
                        Phase::Value | Phase::ValueOrEnd | Phase::KeyOrEnd | Phase::Key
                    ) =>
                {
                    self.in_string = true;
                    self.escaped = false;
                    self.string_is_key = matches!(self.phase, Phase::KeyOrEnd | Phase::Key);
                    Ok(())
                }
                't' if matches!(self.phase, Phase::Value | Phase::ValueOrEnd) => {
                    self.pending = Some((0, 1));
                    Ok(())
                }
                'f' if matches!(self.phase, Phase::Value | Phase::ValueOrEnd) => {
                    self.pending = Some((1, 1));
                    Ok(())
                }
                'n' if matches!(self.phase, Phase::Value | Phase::ValueOrEnd) => {
                    self.pending = Some((2, 1));
                    Ok(())
                }
                c
                    if matches!(self.phase, Phase::Value | Phase::ValueOrEnd)
                        && (c.is_ascii_digit() || c == '-') =>
                {
                    self.number_active = true;
                    self.number_has_digit = c.is_ascii_digit();
                    self.number_last = Some(c);
                    Ok(())
                }
                '}' if self.depth > 0
                    && self.top() == Ctx::Object
                    && matches!(self.phase, Phase::KeyOrEnd | Phase::CommaOrEnd) =>
                {
                    self.depth -= 1;
                    self.after_value();
                    Ok(())
                }
                ']' if self.depth > 0
                    && self.top() == Ctx::Array
                    && matches!(self.phase, Phase::ValueOrEnd | Phase::CommaOrEnd) =>
                {
                    self.depth -= 1;
                    self.after_value();
                    Ok(())
                }
                ':' if self.phase == Phase::Colon => {
                    self.phase = Phase::Value;
                    Ok(())
                }
                ',' if self.phase == Phase::CommaOrEnd => {
                    self.phase = match self.top() {
                        Ctx::Object => Phase::Key,
                        Ctx::Array => Phase::Value,
                    };
                    Ok(())
                }
                _ => Err(()),
            }
        }
    }
}

/// JSON prefix constraint for one generation. Feed token text through
/// `accepts`/`advance` around each sampling step.
#[derive(Clone, Copy)]
pub struct JsonConstraint {
    state: State,
}

impl Default for JsonConstraint {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonConstraint {
    pub fn new() -> Self {
        JsonConstraint { state: State::new() }
    }

    /// Would appending `text` keep the accumulated output a valid JSON prefix?
    pub fn accepts(&self, text: &str) -> bool {
        let mut s = self.state;
        for c in text.chars() {
            if s.feed(c).is_err() {
                return false;
            }
        }
        true
    }

    /// Commit `text` (already validated by `accepts`) to the constraint state.
    pub fn advance(&mut self, text: &str) {
        for c in text.chars() {
            let _ = self.state.feed(c);
        }
    }

    /// True when the output so far is complete JSON — the point where EOS
    /// becomes acceptable. A number still counts as complete when it ends
    /// mid-run: text ending is itself a valid terminator ("-12.5e3" + EOS
    /// is valid JSON), as long as the run isn't hanging on punctuation.
    pub fn is_complete(&self) -> bool {
        let s = &self.state;
        if s.in_string || s.pending.is_some() {
            return false;
        }
        if s.number_active {
            return s.number_has_digit
                && !matches!(
                    s.number_last,
                    Some('.') | Some('-') | Some('+') | Some('e') | Some('E')
                );
        }
        s.phase == Phase::Done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts_seq(steps: &[&str]) -> bool {
        let mut c = JsonConstraint::new();
        for s in steps {
            if !c.accepts(s) {
                return false;
            }
            c.advance(s);
        }
        true
    }

    #[test]
    fn simple_object_streamed_token_by_token() {
        assert!(accepts_seq(&["{", "\"a\"", ":", " ", "1", "}"]));
        let mut c = JsonConstraint::new();
        for s in ["{", "\"a\"", ":", "1", "}"] {
            assert!(c.accepts(s), "rejected {s}");
            c.advance(s);
        }
        assert!(c.is_complete());
    }

    #[test]
    fn whole_object_in_fewer_tokens() {
        let mut c = JsonConstraint::new();
        assert!(c.accepts("{\"name\": [1, true, null]}"));
        c.advance("{\"name\": [1, true, null]}");
        assert!(c.is_complete());
    }

    #[test]
    fn mismatched_and_misplaced_closers_rejected() {
        assert!(!JsonConstraint::new().accepts("]"));
        let mut c = JsonConstraint::new();
        c.advance("[");
        assert!(!c.accepts("}"));
        assert!(c.accepts("]"));
        let mut o = JsonConstraint::new();
        o.advance("{");
        assert!(!o.accepts("]"));
        assert!(o.accepts("\"k\""));
    }

    #[test]
    fn object_requires_key_after_comma_not_value() {
        let mut c = JsonConstraint::new();
        c.advance("{\"a\": 1");
        assert!(!c.accepts(", 2"));
        assert!(c.accepts(", \"b\""));
    }

    #[test]
    fn literals_accept_partial_then_complete() {
        let mut c = JsonConstraint::new();
        assert!(c.accepts("tru"));
        c.advance("tru");
        assert!(!c.accepts("x"));
        assert!(c.accepts("e"));
        c.advance("e");
        assert!(c.is_complete());
        assert!(!c.accepts("t"));
    }

    #[test]
    fn numbers_lenient_but_must_not_end_on_punctuation() {
        let mut c = JsonConstraint::new();
        assert!(c.accepts("-12.5e3"));
        c.advance("-12.5e3");
        assert!(c.is_complete());
        let mut b = JsonConstraint::new();
        assert!(b.accepts("1."));
        b.advance("1.");
        assert!(!b.accepts(" "));
        let mut s = JsonConstraint::new();
        assert!(s.accepts("{\"a\": 1e"));
        s.advance("{\"a\": 1e");
        assert!(!s.accepts("}"));
        assert!(s.accepts("+4"));
        s.advance("+4");
        assert!(s.accepts("}"));
        s.advance("}");
        assert!(s.is_complete());
    }

    #[test]
    fn strings_handle_escapes_and_reject_control_chars() {
        let mut c = JsonConstraint::new();
        assert!(c.accepts("\"a\\\"b\\\\\""));
        c.advance("\"a\\\"b\\\\\"");
        assert!(c.is_complete());
        let mut s = JsonConstraint::new();
        assert!(!s.accepts("\"a\nb\""));
    }

    #[test]
    fn whitespace_allowed_between_structural_tokens() {
        assert!(accepts_seq(&["{ ", " \"a\" ", " : ", " 1 ", "} "]));
    }

    #[test]
    fn nested_containers() {
        let mut c = JsonConstraint::new();
        let json = "{\"a\": [{\"b\": [[1], {\"c\": null}]}]}";
        assert!(c.accepts(json));
        c.advance(json);
        assert!(c.is_complete());
    }

    #[test]
    fn depth_cap_rejects_extreme_nesting() {
        let mut c = JsonConstraint::new();
        for _ in 0..MAX_DEPTH {
            assert!(c.accepts("["));
            c.advance("[");
        }
        assert!(!c.accepts("["));
    }

    #[test]
    fn eos_gating_tracks_completeness() {
        let mut c = JsonConstraint::new();
        assert!(!c.is_complete());
        c.advance("{");
        assert!(!c.is_complete());
        c.advance("}");
        assert!(c.is_complete());
        c.advance("  ");
        assert!(c.is_complete());
        let mut s = JsonConstraint::new();
        s.advance("\"open");
        assert!(!s.is_complete());
        s.advance("\"");
        assert!(s.is_complete());
    }
}
