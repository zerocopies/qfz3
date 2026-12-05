//! menu.rs — keyboard-navigable selection menu for the CLI.
//!
//! Arrow keys move a highlighted row, Enter selects, q/Esc/Ctrl-C cancels.
//! Implemented over termios raw-ish mode (ICANON|ECHO off) — libc is already
//! a dependency, no TUI crate. Returns None when stdin/stdout is not a TTY
//! so callers can fall back to plain help text.

use std::io::{self, IsTerminal, Read, Write};

use crate::banner;

#[derive(Debug, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    Enter,
    Quit,
    Ignore,
}

fn parse_key(buf: &[u8]) -> Key {
    match buf {
        [b'\x1b', b'[', b'A'] | [b'\x1b', b'O', b'A'] => Key::Up,
        [b'\x1b', b'[', b'B'] | [b'\x1b', b'O', b'B'] => Key::Down,
        [b'\r'] | [b'\n'] => Key::Enter,
        [b'q'] | [b'\x03'] | [b'\x04'] | [b'\x1b'] => Key::Quit,
        _ => Key::Ignore,
    }
}

/// Restores the original termios settings on drop, even on early returns.
struct RawGuard {
    original: libc::termios,
}

impl RawGuard {
    fn enable() -> Option<Self> {
        unsafe {
            let mut t: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(0, &mut t) != 0 {
                return None;
            }
            let original = t;
            // ISIG off too: Ctrl-C arrives as a byte, the Quit path restores
            // the terminal, and a SIGINT kill mid-menu never leaves it raw.
            t.c_lflag &= !(libc::ICANON | libc::ECHO | libc::ISIG);
            t.c_cc[libc::VMIN] = 1;
            t.c_cc[libc::VTIME] = 0;
            if libc::tcsetattr(0, libc::TCSANOW, &t) != 0 {
                return None;
            }
            Some(RawGuard { original })
        }
    }

    /// VMIN/VTIME tune the read that distinguishes a lone Esc keypress from
    /// an escape sequence: VTIME=1 gives reads a 100ms window instead of
    /// blocking forever.
    fn set_read_window(&self, vmin: u8, vtime: u8) {
        unsafe {
            let mut t: libc::termios = std::mem::zeroed();
            if libc::tcgetattr(0, &mut t) != 0 {
                return;
            }
            t.c_cc[libc::VMIN] = vmin;
            t.c_cc[libc::VTIME] = vtime;
            libc::tcsetattr(0, libc::TCSANOW, &t);
        }
    }
}

impl Drop for RawGuard {
    fn drop(&mut self) {
        unsafe {
            libc::tcsetattr(0, libc::TCSANOW, &self.original);
        }
    }
}

fn read_key(guard: &RawGuard) -> Key {
    let mut first = [0u8; 1];
    if io::stdin().read(&mut first).unwrap_or(0) != 1 {
        return Key::Quit;
    }
    if first[0] != b'\x1b' {
        return parse_key(&first);
    }
    // Escape — read up to two more bytes with a short timeout so a lone Esc
    // press cancels instead of hanging.
    guard.set_read_window(0, 1);
    let mut rest = [0u8; 2];
    let mut n = 0;
    while n < 2 {
        match io::stdin().read(&mut rest[n..n + 1]) {
            Ok(1) => n += 1,
            _ => break,
        }
    }
    guard.set_read_window(1, 0);
    if n < 2 {
        return Key::Quit;
    }
    parse_key(&[b'\x1b', rest[0], rest[1]])
}

/// Show `options` under `prompt` and return the chosen index, or None if the
/// user cancelled (q / Esc / Ctrl-C / Ctrl-D) or no TTY is attached.
pub fn pick(prompt: &str, options: &[&str]) -> Option<usize> {
    if options.is_empty() || !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return None;
    }
    let guard = RawGuard::enable()?;
    let color = banner::colors_enabled();
    let mut out = io::stdout();
    let _ = write!(out, "\x1b[?25l");
    let _ = out.flush();

    let mut selected = 0usize;
    let mut drawn = false;
    let chosen = loop {
        if drawn {
            let _ = write!(out, "\x1b[{}A\r", options.len() + 1);
        }
        drawn = true;
        let _ = writeln!(out, "{prompt}\x1b[K");
        for (i, opt) in options.iter().enumerate() {
            if i == selected {
                if color {
                    let _ = writeln!(out, "\x1b[7m\x1b[38;5;183m ● {opt}\x1b[0m\x1b[K");
                } else {
                    let _ = writeln!(out, "> {opt}\x1b[K");
                }
            } else {
                let _ = writeln!(out, "   {opt}\x1b[K");
            }
        }
        let _ = out.flush();

        match read_key(&guard) {
            Key::Up => selected = (selected + options.len() - 1) % options.len(),
            Key::Down => selected = (selected + 1) % options.len(),
            Key::Enter => break selected,
            Key::Quit => {
                let _ = write!(out, "\x1b[{}A\r\x1b[J", options.len() + 1);
                let _ = write!(out, "\x1b[?25h");
                let _ = out.flush();
                return None;
            }
            Key::Ignore => {}
        }
    };

    let _ = write!(out, "\x1b[{}A\r", options.len() + 1);
    let _ = writeln!(out, "{prompt}\x1b[K");
    for (i, opt) in options.iter().enumerate() {
        if i == chosen {
            if color {
                let _ = writeln!(out, "\x1b[38;5;183m ● {opt}\x1b[0m\x1b[K");
            } else {
                let _ = writeln!(out, " ● {opt}\x1b[K");
            }
        } else {
            let _ = writeln!(out, "   {opt}\x1b[K");
        }
    }
    let _ = write!(out, "\x1b[?25h");
    let _ = out.flush();
    Some(chosen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrow_keys_parse_via_csi_and_ss3() {
        assert_eq!(parse_key(&[0x1b, b'[', b'A']), Key::Up);
        assert_eq!(parse_key(&[0x1b, b'O', b'A']), Key::Up);
        assert_eq!(parse_key(&[0x1b, b'[', b'B']), Key::Down);
        assert_eq!(parse_key(&[0x1b, b'O', b'B']), Key::Down);
    }

    #[test]
    fn enter_selects_and_quitters_quit() {
        assert_eq!(parse_key(&[b'\r']), Key::Enter);
        assert_eq!(parse_key(&[b'\n']), Key::Enter);
        assert_eq!(parse_key(&[b'q']), Key::Quit);
        assert_eq!(parse_key(&[0x03]), Key::Quit);
        assert_eq!(parse_key(&[0x04]), Key::Quit);
        assert_eq!(parse_key(&[0x1b]), Key::Quit);
    }

    #[test]
    fn other_bytes_are_ignored() {
        assert_eq!(parse_key(&[b'x']), Key::Ignore);
        assert_eq!(parse_key(&[b'j']), Key::Ignore);
        assert_eq!(parse_key(&[]), Key::Ignore);
    }
}
