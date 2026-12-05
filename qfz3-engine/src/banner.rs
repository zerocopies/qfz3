//! banner.rs — startup logo for the CLI.
//!
//! The "qfz3" mark is a dot-matrix: on-dots render as ● in a light-red →
//! purple gradient, off-dots as faint background dots, so the logo reads as
//! a dotted texture on a terminal. Color is skipped when stdout is not a TTY
//! or NO_COLOR is set (https://no-color.org).

use std::io::{self, IsTerminal, Write};

/// 5x5 dot-matrix glyphs for "qfz3", '#' = dot on, '.' = dot off.
const LOGO: [&str; 5] = [
    ".###. ##### ##### ####.",
    "#...# #.... ....# ....#",
    "#...# ###.. ..#.. .###.",
    ".###. #.... .#... ....#",
    "...#. #.... ##### ####.",
];

/// One ANSI-256 color per logo row: light red fading into light purple.
const ROW_COLORS: [u8; 5] = [211, 206, 213, 176, 183];

const TAGLINE: &str = "zero-copy local inference — no wrapper, no cloud";

pub fn colors_enabled() -> bool {
    std::env::var_os("NO_COLOR").is_none() && io::stdout().is_terminal()
}

fn render_row(row: &str, color: Option<u8>) -> String {
    let mut line = String::new();
    let mut run: Option<char> = None;
    for ch in row.chars() {
        if Some(ch) != run {
            match (ch, color) {
                ('#', Some(c)) => line.push_str(&format!("\x1b[38;5;{c}m")),
                ('.', Some(_)) => line.push_str("\x1b[2m"),
                _ => {}
            }
            run = Some(ch);
        }
        line.push(match ch {
            '#' => '●',
            '.' => '·',
            _ => ' ',
        });
    }
    if color.is_some() {
        line.push_str("\x1b[0m");
    }
    line
}

/// Print the dotted qfz3 logo (plus tagline) to stdout.
pub fn print_logo() {
    let color = colors_enabled().then_some(());
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for (row, code) in LOGO.iter().zip(ROW_COLORS.iter()) {
        let _ = writeln!(out, "{}", render_row(row, color.map(|_| *code)));
    }
    let tagline = if color.is_some() {
        format!("\x1b[2m{TAGLINE}\x1b[0m")
    } else {
        TAGLINE.to_string()
    };
    let _ = writeln!(out, "\n{tagline}\n");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_rectangular_and_five_high() {
        assert_eq!(LOGO.len(), 5);
        let width = LOGO[0].len();
        for row in LOGO {
            assert_eq!(row.len(), width);
        }
    }

    #[test]
    fn plain_render_has_no_escape_codes() {
        let row = render_row(LOGO[0], None);
        assert!(!row.contains('\x1b'));
        assert!(row.contains('●'));
        assert!(row.contains('·'));
    }

    #[test]
    fn colored_render_carries_ansi_codes() {
        let row = render_row(LOGO[0], Some(211));
        assert!(row.contains("\x1b[38;5;211m"));
        assert!(row.ends_with("\x1b[0m"));
    }
}
