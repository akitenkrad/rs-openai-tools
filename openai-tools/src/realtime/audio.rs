//! Audio types for the Realtime API.

use serde::{Deserialize, Serialize};

/// Audio formats supported by the Realtime API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AudioFormat {
    /// PCM 16-bit linear encoding (24kHz, mono)
    #[default]
    Pcm16,
    /// G.711 mu-law encoding
    G711Ulaw,
    /// G.711 A-law encoding
    G711Alaw,
}

/// Voice options for text-to-speech output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Voice {
    #[default]
    Alloy,
    Ash,
    Ballad,
    Coral,
    Echo,
    Sage,
    Shimmer,
    Verse,
}

/// Transcription model options for input audio.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub enum TranscriptionModel {
    /// Scheduled to shut down on api.openai.com on 2027-02-26.
    #[serde(rename = "whisper-1")]
    #[default]
    Whisper1,

    /// GPT Transcribe.
    #[serde(rename = "gpt-transcribe")]
    GptTranscribe,

    /// GPT Live Transcribe.
    ///
    /// Omit `turn_detection` when using this model. It does not support
    /// `server_vad` or `semantic_vad`.
    #[serde(rename = "gpt-live-transcribe")]
    GptLiveTranscribe,

    /// GPT Realtime Whisper.
    #[serde(rename = "gpt-realtime-whisper")]
    GptRealtimeWhisper,

    /// GPT-4o Transcribe.
    ///
    /// Scheduled to shut down on api.openai.com on 2027-02-26.
    #[serde(rename = "gpt-4o-transcribe")]
    Gpt4oTranscribe,

    /// GPT-4o Mini Transcribe.
    ///
    /// Scheduled to shut down on api.openai.com on 2027-02-26.
    #[serde(rename = "gpt-4o-mini-transcribe")]
    Gpt4oMiniTranscribe,

    /// A transcription model ID without a dedicated variant.
    #[serde(untagged)]
    Custom(String),
}

/// Input audio transcription configuration.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InputAudioTranscription {
    /// The transcription model to use.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<TranscriptionModel>,

    /// Language hint for transcription (ISO-639-1 code).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,

    /// Optional prompt to guide transcription.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
}

impl InputAudioTranscription {
    /// Create a new transcription configuration with the specified model.
    pub fn new(model: TranscriptionModel) -> Self {
        Self { model: Some(model), language: None, prompt: None }
    }

    /// Set the language hint.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Set the transcription prompt.
    pub fn with_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = Some(prompt.into());
        self
    }
}

/// Input audio noise reduction configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputAudioNoiseReduction {
    /// Type of noise reduction to apply.
    #[serde(rename = "type")]
    pub noise_type: NoiseReductionType,
}

/// Noise reduction type options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NoiseReductionType {
    /// Optimized for near-field audio (close microphone).
    NearField,
    /// Optimized for far-field audio (distant microphone).
    FarField,
}

#[cfg(test)]
mod tests {
    use super::TranscriptionModel;

    #[test]
    fn test_transcription_model_roundtrip() {
        assert_eq!(TranscriptionModel::default(), TranscriptionModel::Whisper1);
        for (model, id) in [
            (TranscriptionModel::Whisper1, "whisper-1"),
            (TranscriptionModel::GptTranscribe, "gpt-transcribe"),
            (TranscriptionModel::GptLiveTranscribe, "gpt-live-transcribe"),
            (TranscriptionModel::GptRealtimeWhisper, "gpt-realtime-whisper"),
            (TranscriptionModel::Gpt4oTranscribe, "gpt-4o-transcribe"),
            (TranscriptionModel::Gpt4oMiniTranscribe, "gpt-4o-mini-transcribe"),
            (TranscriptionModel::Custom("future-transcribe".into()), "future-transcribe"),
        ] {
            let json = serde_json::to_value(&model).unwrap();
            assert_eq!(json, id);
            assert_eq!(serde_json::from_value::<TranscriptionModel>(json).unwrap(), model);
        }
    }
}
