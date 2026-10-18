from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import get_settings
from app.services.role_inputs import predict_document_roles

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SentenceRolePrediction:
    sentence: str
    label: str  # BACKGROUND, OBJECTIVE, METHOD, RESULT, OTHER (or uppercase variant)
    confidence: float


class SciBERTService:
    """Singleton service for rhetorical sentence role classification (P1_SentenceRoles).

    Two input shapes (DEC-MODEL-08):
    - per sentence (default): each sentence classified alone by the CSAbstruct checkpoint
      `SCIBERT_CSABSTRUCT_MODEL` (currently a DistilBERT uncased, not SciBERT, despite the class name);
    - per document: the whole abstract in one sequence `[CLS] s1 [SEP] s2 [SEP] ...`, each sentence
      classified from its own [SEP] token (Cohan et al. 2019). Enabled by `SCIBERT_ROLE_DOCUMENT_MODEL`
      (`repo@revision`, trained by scripts/train_role_model.py). `predict_roles` picks the shape.
    """

    _instance: Optional[SciBERTService] = None

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name_or_path or settings.scibert_csabstruct_model

        if device:
            self.device = torch.device(device)
        elif settings.encoder_device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(settings.encoder_device)

        logger.info("Initializing SciBERTService with model '%s' on %s", self.model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

    @classmethod
    def get_instance(
        cls,
        model_name_or_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> SciBERTService:
        if cls._instance is None:
            cls._instance = cls(model_name_or_path=model_name_or_path, device=device)
        elif model_name_or_path and model_name_or_path != cls._instance.model_name:
            # Reinitialize if a different model path is explicitly requested
            cls._instance = cls(model_name_or_path=model_name_or_path, device=device)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (primarily for testing)."""
        cls._instance = None

    def predict_roles(
        self,
        sentences: list[str],
        batch_size: Optional[int] = None,
    ) -> list[SentenceRolePrediction]:
        """Roles of all sentences of ONE abstract, in the input shape the configuration selects."""
        if get_settings().scibert_role_document_model:
            return self.predict_roles_document(sentences)
        return self.predict_roles_batch(sentences, batch_size=batch_size)

    def _load_document_model(self):
        """Load the document-level checkpoint lazily; `repo@revision` pins a Hugging Face commit."""
        if getattr(self, "_document_model", None) is None:
            from transformers import AutoModelForTokenClassification

            name = get_settings().scibert_role_document_model
            repo, _, revision = name.partition("@")
            revision = revision or None
            logger.info("Loading document-level role model '%s' on %s", name, self.device)
            self._document_tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
            self._document_model = AutoModelForTokenClassification.from_pretrained(repo, revision=revision).to(self.device)
            self._document_model.eval()
        return self._document_model, self._document_tokenizer

    def predict_roles_document(self, sentences: list[str]) -> list[SentenceRolePrediction]:
        """Classify every sentence of one abstract with the whole abstract as context (Cohan et al. 2019)."""
        if not sentences:
            return []
        model, tokenizer = self._load_document_model()
        predictions = predict_document_roles(model, tokenizer, sentences)
        return [
            SentenceRolePrediction(sentence=sentence, label=label, confidence=confidence)
            for sentence, (label, confidence) in zip(sentences, predictions)
        ]

    def predict_roles_batch(
        self,
        sentences: list[str],
        batch_size: Optional[int] = None,
    ) -> list[SentenceRolePrediction]:
        """Classify rhetorical roles for a list of sentences in batched forward passes."""
        if not sentences:
            return []

        settings = get_settings()
        eff_batch_size = batch_size or settings.encoder_batch_size
        results: list[SentenceRolePrediction] = []

        for i in range(0, len(sentences), eff_batch_size):
            batch = sentences[i : i + eff_batch_size]
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                preds = torch.argmax(probs, dim=-1).cpu().tolist()

            for idx, (sent, pred_id) in enumerate(zip(batch, preds)):
                raw_label = self.model.config.id2label.get(pred_id, str(pred_id))
                confidence = float(probs[idx][pred_id].item())
                results.append(
                    SentenceRolePrediction(
                        sentence=sent,
                        label=raw_label.upper(),
                        confidence=confidence,
                    )
                )

        return results
