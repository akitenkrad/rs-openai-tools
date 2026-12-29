use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CompletionTokenDetails {
    pub reasoning_tokens: Option<usize>,
    pub audio_tokens: Option<usize>,
    pub accepted_prediction_tokens: Option<usize>,
    pub rejected_prediction_tokens: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PromptTokenDetails {
    pub cached_tokens: Option<usize>,
    pub audio_tokens: Option<usize>,
}

/// Reads a token breakdown, tolerating shapes added by the API over time.
///
/// Nested objects are flattened into dotted keys
/// (`cache_write_tokens_details.ttl_12h_tokens`). Values that are not token
/// counts are skipped, so a new field can never fail the whole response.
fn deserialize_token_details<'de, D>(deserializer: D) -> Result<Option<HashMap<String, usize>>, D::Error>
where
    D: Deserializer<'de>,
{
    fn collect(prefix: &str, object: serde_json::Map<String, Value>, details: &mut HashMap<String, usize>) {
        for (key, value) in object {
            let name = if prefix.is_empty() { key } else { format!("{prefix}.{key}") };
            match value {
                Value::Object(nested) => collect(&name, nested, details),
                other => {
                    if let Some(count) = other.as_u64().and_then(|count| usize::try_from(count).ok()) {
                        details.insert(name, count);
                    }
                }
            }
        }
    }

    let object = Option::<serde_json::Map<String, Value>>::deserialize(deserializer)?;
    Ok(object.map(|object| {
        let mut details = HashMap::new();
        collect("", object, &mut details);
        details
    }))
}

/// Token usage statistics for OpenAI API requests.
///
/// This structure contains detailed information about token consumption during
/// API requests, including both input (prompt) and output (completion) tokens.
/// Different fields may be populated depending on the specific API endpoint
/// and model used.
///
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Usage {
    pub input_tokens: Option<usize>,
    /// Breakdown of the input tokens. Nested API objects use dotted keys, such as
    /// `cache_write_tokens_details.ttl_12h_tokens`.
    #[serde(default, deserialize_with = "deserialize_token_details")]
    pub input_tokens_details: Option<HashMap<String, usize>>,
    pub output_tokens: Option<usize>,
    /// Breakdown of the output tokens. Nested API objects use dotted keys, such as
    /// `cache_write_tokens_details.ttl_12h_tokens`.
    #[serde(default, deserialize_with = "deserialize_token_details")]
    pub output_tokens_details: Option<HashMap<String, usize>>,
    pub prompt_tokens: Option<usize>,
    pub prompt_tokens_details: Option<PromptTokenDetails>,
    pub completion_tokens: Option<usize>,
    pub total_tokens: Option<usize>,
    pub completion_tokens_details: Option<CompletionTokenDetails>,
}

#[cfg(test)]
mod token_details_tests {
    use super::Usage;

    /// Shape returned by `/v1/responses` since December 2026.
    #[test]
    fn nested_token_details_are_flattened() {
        let usage: Usage = serde_json::from_str(
            r#"{"input_tokens":8,"input_tokens_details":{"cache_write_tokens":5,"cache_write_tokens_details":{"ttl_12h_tokens":3,"ttl_30m_tokens":2},"cached_tokens":1},"output_tokens":6,"output_tokens_details":{"reasoning_tokens":4},"total_tokens":14}"#,
        )
        .unwrap();
        let input = usage.input_tokens_details.unwrap();
        assert_eq!(input["cached_tokens"], 1);
        assert_eq!(input["cache_write_tokens"], 5);
        assert_eq!(input["cache_write_tokens_details.ttl_12h_tokens"], 3);
        assert_eq!(input["cache_write_tokens_details.ttl_30m_tokens"], 2);
        assert_eq!(usage.output_tokens_details.unwrap()["reasoning_tokens"], 4);
    }

    #[test]
    fn missing_null_and_unknown_token_details_are_accepted() {
        let usage: Usage = serde_json::from_str(r#"{"input_tokens_details":null}"#).unwrap();
        assert!(usage.input_tokens_details.is_none());
        assert!(usage.output_tokens_details.is_none());

        let usage: Usage = serde_json::from_str(r#"{"input_tokens_details":{"cached_tokens":1,"label":"x","other":null}}"#).unwrap();
        assert_eq!(usage.input_tokens_details.unwrap().len(), 1);
    }
}
