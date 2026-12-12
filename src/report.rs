//! Structured reports: written findings and dose reports, flattened into lines to read.

use dicom_core::Tag;
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject;

use crate::dicom::{item, person_name, pretty_date, text};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub title: String,
    /// Where the report comes from: date, status, author.
    pub facts: Vec<(&'static str, String)>,
    pub lines: Vec<Line>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Line {
    /// The title of a section. Level 0 is the outermost.
    Heading {
        level: usize,
        text: String,
    },
    /// Written text with paragraphs.
    Text {
        name: String,
        text: String,
    },
    Field {
        name: String,
        value: String,
    },
}

impl Report {
    /// Returns `None` when there is nothing to read, only references to other files.
    pub fn read(object: &InMemDicomObject) -> Option<Self> {
        let mut lines = Vec::new();
        add_lines(object, "", 0, &mut lines);
        if lines.is_empty() {
            return None;
        }

        let date = [
            pretty_date(&text(object, tags::CONTENT_DATE)),
            pretty_time(&text(object, tags::CONTENT_TIME)),
        ];
        let flags = [
            text(object, tags::COMPLETION_FLAG),
            text(object, tags::VERIFICATION_FLAG),
        ];
        let observers = items(object, tags::VERIFYING_OBSERVER_SEQUENCE)
            .iter()
            .map(|observer| text(observer, tags::VERIFYING_OBSERVER_NAME))
            .filter(|name| !name.is_empty())
            .map(|name| person_name(&name))
            .collect::<Vec<_>>();
        let facts = [
            ("Date", join(&date, " ")),
            ("Status", join(&flags, ", ").to_lowercase()),
            ("Verified by", observers.join("; ")),
            ("Institution", text(object, tags::INSTITUTION_NAME)),
        ];
        let title = [
            code_meaning(object, tags::CONCEPT_NAME_CODE_SEQUENCE),
            text(object, tags::SERIES_DESCRIPTION),
            "Report".into(),
        ];
        Some(Self {
            title: title.into_iter().find(|title| !title.is_empty())?,
            facts: facts
                .into_iter()
                .filter(|(_, value)| !value.is_empty())
                .collect(),
            lines,
        })
    }
}

fn add_lines(parent: &InMemDicomObject, section: &str, level: usize, lines: &mut Vec<Line>) {
    // Damaged files could nest without end.
    if level > 32 {
        return;
    }
    for object in items(parent, tags::CONTENT_SEQUENCE) {
        let name = code_meaning(object, tags::CONCEPT_NAME_CODE_SEQUENCE);
        let value = match text(object, tags::VALUE_TYPE).as_str() {
            "CONTAINER" => {
                let start = lines.len();
                if !name.is_empty() {
                    lines.push(Line::Heading {
                        level,
                        text: name.clone(),
                    });
                }
                let empty = lines.len();
                add_lines(object, &name, level + 1, lines);
                if lines.len() == empty {
                    lines.truncate(start);
                }
                continue;
            }
            "TEXT" => {
                let value = text(object, tags::TEXT_VALUE)
                    .replace("\r\n", "\n")
                    .replace('\r', "\n");
                let value = value
                    .lines()
                    .map(str::trim_end)
                    .collect::<Vec<_>>()
                    .join("\n");
                let value = value.trim().to_owned();
                // Sections often repeat their title as the name of the text inside.
                if name == section || value.contains('\n') || value.len() > 80 {
                    if !value.is_empty() {
                        lines.push(Line::Text {
                            name: if name == section { String::new() } else { name },
                            text: value,
                        });
                    }
                    add_lines(object, "", level + 1, lines);
                    continue;
                }
                value
            }
            "NUM" => item(object, tags::MEASURED_VALUE_SEQUENCE, 0)
                .map(|measured| {
                    let number = pretty_number(&text(measured, tags::NUMERIC_VALUE));
                    let unit = code_meaning(measured, tags::MEASUREMENT_UNITS_CODE_SEQUENCE);
                    if matches!(unit.as_str(), "" | "1" | "no units") {
                        number
                    } else {
                        format!("{number} {unit}")
                    }
                })
                .unwrap_or_default(),
            "CODE" => code_meaning(object, tags::CONCEPT_CODE_SEQUENCE),
            "PNAME" => person_name(&text(object, tags::PERSON_NAME)),
            "DATE" => pretty_date(&text(object, tags::DATE)),
            "TIME" => pretty_time(&text(object, tags::TIME)),
            "DATETIME" => {
                let value = text(object, tags::DATE_TIME);
                match value.split_at_checked(8) {
                    Some((date, time)) => join(&[pretty_date(date), pretty_time(time)], " "),
                    None => value,
                }
            }
            // References to images and other files.
            _ => String::new(),
        };
        if !value.is_empty() {
            lines.push(Line::Field { name, value });
        }
        add_lines(object, "", level + 1, lines);
    }
}

fn items(object: &InMemDicomObject, tag: Tag) -> &[InMemDicomObject] {
    object
        .get(tag)
        .and_then(|element| element.items())
        .unwrap_or_default()
}

fn code_meaning(object: &InMemDicomObject, tag: Tag) -> String {
    item(object, tag, 0)
        .map(|code| {
            let meaning = text(code, tags::CODE_MEANING);
            if meaning.is_empty() {
                text(code, tags::CODE_VALUE)
            } else {
                meaning
            }
        })
        .unwrap_or_default()
}

fn join(parts: &[String], separator: &str) -> String {
    let parts: Vec<&str> = parts
        .iter()
        .map(String::as_str)
        .filter(|part| !part.is_empty())
        .collect();
    parts.join(separator)
}

/// `082515.000` to `08:25`.
fn pretty_time(raw: &str) -> String {
    match raw.get(..4) {
        Some(time) if time.bytes().all(|byte| byte.is_ascii_digit()) => {
            format!("{}:{}", &time[..2], &time[2..])
        }
        _ => raw.to_owned(),
    }
}

/// Plain decimals with at most six significant digits: `3.6000000000E-06` to `0.0000036`.
fn pretty_number(raw: &str) -> String {
    match raw.trim().parse::<f64>() {
        Ok(value) if value.is_finite() => format!("{value:.5e}")
            .parse::<f64>()
            .map_or_else(|_| raw.to_owned(), |rounded| rounded.to_string()),
        _ => raw.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_times_are_readable() {
        assert_eq!(pretty_number("3.6000000000E-06"), "0.0000036");
        assert_eq!(pretty_number("0.00072399999999"), "0.000724");
        assert_eq!(pretty_number(" 2 "), "2");
        assert_eq!(pretty_number("n/a"), "n/a");
        assert_eq!(pretty_time("082515.000"), "08:25");
        assert_eq!(pretty_time(""), "");
    }
}
