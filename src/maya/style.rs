//! UserStyleProfile: learning preferences the user states, and a coding style measured locally
//! from their own code (statistics only, never the code itself).

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LearningProfile {
    /// "fast" | "steady" | "step_by_step"
    pub pace: String,
    /// "intuition" | "first_principles" | "formal"
    pub depth: String,
    pub formats: Vec<String>,
    pub max_session_minutes: u32,
    pub avoid: Vec<String>,
}

impl Default for LearningProfile {
    fn default() -> Self {
        Self {
            pace: "steady".into(),
            depth: "intuition".into(),
            formats: vec!["video".into()],
            max_session_minutes: 180,
            avoid: Vec::new(),
        }
    }
}

impl LearningProfile {
    pub fn validate(&self) -> Result<(), String> {
        let ok = |v: &str, allowed: &[&str]| allowed.contains(&v);
        if !ok(&self.pace, &["fast", "steady", "step_by_step"])
            || !ok(&self.depth, &["intuition", "first_principles", "formal"])
            || !(10..=600).contains(&self.max_session_minutes)
            || self.formats.len() > 4
            || self.avoid.len() > 10
            || self.avoid.iter().chain(&self.formats).any(|s| s.len() > 40)
        {
            return Err("Invalid learning profile".into());
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        format!(
            "pace {}, depth {}, prefers {}, at most {} minutes{}",
            self.pace.replace('_', " "),
            self.depth.replace('_', " "),
            self.formats.join("/"),
            self.max_session_minutes,
            if self.avoid.is_empty() { String::new() } else { format!(", avoid {}", self.avoid.join(", ")) }
        )
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CodingStyle {
    pub function_case: String,
    pub variable_case: String,
    pub indent: String,
    pub quotes: String,
    pub max_line: usize,
    pub comment_density: f32,
    pub docstrings: bool,
    pub type_hints: String,
    pub sampled_files: usize,
    pub sampled_lines: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UserStyleProfile {
    pub learning: LearningProfile,
    pub coding: Option<CodingStyle>,
}

fn case_of(name: &str) -> Option<&'static str> {
    let n = name.trim_start_matches('_');
    if n.is_empty() || !n.chars().next().is_some_and(char::is_alphabetic) {
        return None;
    }
    let has_lower = n.chars().any(|c| c.is_ascii_lowercase());
    let has_upper = n.chars().any(|c| c.is_ascii_uppercase());
    Some(if n.contains('_') {
        if has_upper && !has_lower { "upper_snake" } else { "snake" }
    } else if has_upper && n.starts_with(|c: char| c.is_ascii_uppercase()) {
        "pascal"
    } else if has_upper {
        "camel"
    } else {
        // One lowercase word fits both; snake is the safer default to imitate.
        "snake"
    })
}

fn majority(counts: &[(&'static str, usize)]) -> String {
    counts
        .iter()
        .filter(|(_, n)| *n > 0)
        .max_by_key(|(_, n)| *n)
        .map(|(k, _)| (*k).to_string())
        .unwrap_or_else(|| "unknown".into())
}

fn ident_after<'a>(line: &'a str, kw: &str) -> Option<&'a str> {
    let rest = line.trim_start().strip_prefix(kw)?;
    let name: &str = rest.split(|c: char| !(c.is_alphanumeric() || c == '_')).next()?;
    (!name.is_empty()).then_some(name)
}

/// Measures style over the given source texts.
pub fn analyze(sources: &[String]) -> CodingStyle {
    let mut fn_case = [("snake", 0), ("camel", 0), ("pascal", 0), ("upper_snake", 0)];
    let mut var_case = fn_case;
    let (mut spaces2, mut spaces4, mut tabs) = (0usize, 0usize, 0usize);
    let (mut single, mut double) = (0usize, 0usize);
    let (mut comments, mut code_lines, mut docstrings, mut hinted_defs, mut defs) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut lengths = Vec::new();
    let bump = |arr: &mut [(&'static str, usize); 4], c: &str| {
        if let Some(e) = arr.iter_mut().find(|(k, _)| *k == c) {
            e.1 += 1;
        }
    };
    for src in sources {
        for line in src.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            lengths.push(line.chars().count());
            if t.starts_with('#') || t.starts_with("//") {
                comments += 1;
                continue;
            }
            code_lines += 1;
            let lead = &line[..line.len() - line.trim_start().len()];
            if lead.starts_with('\t') {
                tabs += 1;
            } else if !lead.is_empty() && lead.len() % 4 == 0 {
                spaces4 += 1;
            } else if !lead.is_empty() && lead.len() % 2 == 0 {
                spaces2 += 1;
            }
            single += t.matches('\'').count() / 2;
            double += t.matches('"').count().saturating_sub(t.matches("\"\"\"").count() * 3) / 2;
            if t.starts_with("\"\"\"") || t.starts_with("'''") || t.starts_with("/**") {
                docstrings += 1;
            }
            for kw in ["def ", "fn ", "function ", "async def ", "pub fn "] {
                if let Some(name) = ident_after(t, kw) {
                    defs += 1;
                    if t.contains("->") || t.contains(": ") {
                        hinted_defs += 1;
                    }
                    if let Some(c) = case_of(name) {
                        bump(&mut fn_case, c);
                    }
                }
            }
            let decl = ["let ", "const ", "var "].iter().find_map(|kw| ident_after(t, kw)).or_else(|| {
                let (lhs, _) = t.split_once(" = ")?;
                let lhs = lhs.trim().trim_start_matches("self.");
                lhs.chars().all(|c| c.is_alphanumeric() || c == '_').then_some(lhs)
            });
            if let Some(c) = decl.and_then(case_of) {
                bump(&mut var_case, c);
            }
        }
    }
    lengths.sort_unstable();
    let p95 = lengths.get((lengths.len() * 95 / 100).min(lengths.len().saturating_sub(1))).copied().unwrap_or(0);
    CodingStyle {
        function_case: majority(&fn_case),
        variable_case: majority(&var_case),
        indent: majority(&[("4 spaces", spaces4), ("2 spaces", spaces2), ("tabs", tabs)]),
        quotes: if single + double == 0 {
            "unknown".into()
        } else if single > double * 2 {
            "single".into()
        } else if double > single * 2 {
            "double".into()
        } else {
            "mixed".into()
        },
        max_line: p95,
        comment_density: if code_lines == 0 { 0.0 } else { comments as f32 / code_lines as f32 },
        docstrings: docstrings > 0,
        type_hints: match (hinted_defs, defs) {
            (_, 0) => "unknown".into(),
            (h, d) if h * 10 >= d * 8 => "full".into(),
            (0, _) => "none".into(),
            _ => "partial".into(),
        },
        sampled_files: sources.len(),
        sampled_lines: lengths.len(),
    }
}

impl CodingStyle {
    /// Short instruction for the code team's prompt.
    pub fn summary(&self) -> String {
        format!(
            "Match the user's coding style: functions {}, variables {}, indent {}, {} quotes, lines under {} chars, {} comments{}{}.",
            self.function_case,
            self.variable_case,
            self.indent,
            self.quotes,
            self.max_line.max(60),
            if self.comment_density >= 0.15 { "frequent" } else if self.comment_density >= 0.03 { "occasional" } else { "few" },
            if self.docstrings { ", docstrings" } else { "" },
            match self.type_hints.as_str() {
                "full" => ", full type hints",
                "partial" => ", some type hints",
                _ => "",
            }
        )
    }
}

const SOURCE_EXT: &[&str] = &["py", "js", "ts", "tsx", "jsx", "rs"];
const SKIP_DIRS: &[&str] = &[".git", "node_modules", "target", "venv", ".venv", "__pycache__", "dist", "build"];

/// Reads up to `max_files` source files (each under 200 KB) below `dir`.
pub fn collect_sources(dir: &Path, max_files: usize) -> Result<Vec<String>, String> {
    if !dir.is_dir() {
        return Err(format!("Not a folder: {}", dir.display()));
    }
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for e in entries.flatten() {
            if out.len() >= max_files {
                return Ok(out);
            }
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            // Never follow links out of the chosen folder.
            if ft.is_symlink() {
                continue;
            }
            let name = e.file_name().to_string_lossy().to_string();
            if ft.is_dir() {
                if !SKIP_DIRS.contains(&name.as_str()) {
                    stack.push(p);
                }
            } else if p.extension().and_then(|x| x.to_str()).is_some_and(|x| SOURCE_EXT.contains(&x))
                && e.metadata().map(|m| m.len() < 200_000).unwrap_or(false)
            {
                if let Ok(s) = std::fs::read_to_string(&p) {
                    out.push(s);
                }
            }
        }
    }
    Ok(out)
}

pub fn load(space: &Path) -> UserStyleProfile {
    std::fs::read_to_string(space.join("style.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn save(space: &Path, p: &UserStyleProfile) -> Result<(), String> {
    std::fs::create_dir_all(space).map_err(|e| e.to_string())?;
    let json = serde_json::to_string_pretty(p).map_err(|e| e.to_string())?;
    std::fs::write(space.join("style.json"), json).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_python_snake_style() {
        let src = "def count_vowels(text: str) -> int:\n    \"\"\"Count vowels.\"\"\"\n    total = 0\n    # check each char\n    for ch in text.lower():\n        if ch in 'aeiou':\n            total += 1\n    return total\n";
        let s = analyze(&[src.to_string()]);
        assert_eq!(s.function_case, "snake");
        assert_eq!(s.variable_case, "snake");
        assert_eq!(s.indent, "4 spaces");
        assert_eq!(s.quotes, "single");
        assert!(s.docstrings);
        assert_eq!(s.type_hints, "full");
        assert!(s.summary().contains("functions snake"));
    }

    #[test]
    fn test_js_camel_style_and_learning_validation() {
        let src = "function countVowels(text) {\n  let vowelCount = 0;\n  const isVowel = (c) => \"aeiou\".includes(c);\n  return vowelCount;\n}\n";
        let s = analyze(&[src.to_string()]);
        assert_eq!(s.function_case, "camel");
        assert_eq!(s.variable_case, "camel");
        assert_eq!(s.indent, "2 spaces");
        assert_eq!(s.quotes, "double");
        assert_eq!(s.type_hints, "none");

        let mut l = LearningProfile::default();
        assert!(l.validate().is_ok());
        l.pace = "warp".into();
        assert!(l.validate().is_err());
    }
}
