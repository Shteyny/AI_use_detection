"""Inference adapter for the expanded_002 WavLM experiment."""

from ai_use_detection.core.domain.detection_result import DetectionResult
from ai_use_detection.core.domain.labels import DetectionLabel
from ai_use_detection.models.transfer import SpeechEncoder
from experiments.audio_research.experimental_head import ExperimentalHead


class ExpandedAudioClassifier:
    model_name = "WavLM Base Plus / expanded_002"

    def __init__(self, path, encoder_path, device):
        self.head = ExperimentalHead(path)
        self.encoder = SpeechEncoder(str(encoder_path), device)

    def predict(self, samples, sample_rate):
        if sample_rate != 16000 or samples.shape != (32000,):
            raise ValueError("expanded_002 requires 2 seconds of mono 16 kHz audio")
        score = float(self.head.scores(self.encoder.encode([samples]))[0])
        label = DetectionLabel.TTS if score >= self.head.threshold else DetectionLabel.LIVE
        scores = {DetectionLabel.TTS: score, DetectionLabel.LIVE: 1 - score}
        return DetectionResult(
            label, scores[label], scores, f"expanded_002: порог TTS {self.head.threshold:.10f}"
        )
