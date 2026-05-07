

from pathlib import Path
from typing import Any, Dict, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer


class Model(nn.Module):
    """TF-IDF + linear binary classifier for news headline classification."""

    def __init__(
        self,
        max_word_features: int = 20000,
        max_char_features: int = 40000,
        word_ngram_range: tuple = (1, 2),
        char_ngram_range: tuple = (3, 5),
        word_min_df: int = 2,
        char_min_df: int = 4,
        auto_load: bool = True,
    ):
        super().__init__()

        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.word_ngram_range = word_ngram_range
        self.char_ngram_range = char_ngram_range
        self.word_min_df = word_min_df
        self.char_min_df = char_min_df

        self.word_vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=self.word_ngram_range,
            lowercase=False,
            stop_words="english",
            token_pattern=r"(?u)\b\w+\b",
            max_features=self.max_word_features,
            min_df=self.word_min_df,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            dtype=np.float32,
        )

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=self.char_ngram_range,
            lowercase=False,
            max_features=self.max_char_features,
            min_df=self.char_min_df,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            dtype=np.float32,
        )

        self.linear = None
        self.vectorizer_ready = False
        self._autoload_attempted = False

        if auto_load:
            self._try_auto_load_checkpoint()

    def fit_vectorizer(self, train_texts: Sequence[str]) -> None:
        """Fit TF-IDF vectorizers and initialize the linear layer."""
        if not isinstance(train_texts, (list, tuple)):
            train_texts = list(train_texts)

        x_word = self.word_vectorizer.fit_transform(train_texts)
        x_char = self.char_vectorizer.fit_transform(train_texts)

        input_dim = x_word.shape[1] + x_char.shape[1]
        self.linear = nn.Linear(input_dim, 1)
        self.vectorizer_ready = True

    def _restore_vectorizer(self, vectorizer, vocabulary, idf_tensor) -> None:
        """Restore a fitted TfidfVectorizer from saved vocabulary and IDF."""
        vectorizer.vocabulary_ = dict(vocabulary)
        vectorizer.fixed_vocabulary_ = True

        if isinstance(idf_tensor, torch.Tensor):
            idf = idf_tensor.detach().cpu().numpy()
        else:
            idf = np.asarray(idf_tensor)
        vectorizer.idf_ = idf.astype(np.float32)

    def export_state(self) -> Dict[str, Any]:
        """Export all objects needed for backend inference."""
        if self.linear is None or not self.vectorizer_ready:
            raise RuntimeError("Model must be fitted before export_state().")

        return {
            "format_version": 1,
            "model_config": {
                "max_word_features": self.max_word_features,
                "max_char_features": self.max_char_features,
                "word_ngram_range": list(self.word_ngram_range),
                "char_ngram_range": list(self.char_ngram_range),
                "word_min_df": self.word_min_df,
                "char_min_df": self.char_min_df,
            },
            "word_vocabulary": {
                str(k): int(v) for k, v in self.word_vectorizer.vocabulary_.items()
            },
            "char_vocabulary": {
                str(k): int(v) for k, v in self.char_vectorizer.vocabulary_.items()
            },
            "word_idf": torch.tensor(self.word_vectorizer.idf_, dtype=torch.float32),
            "char_idf": torch.tensor(self.char_vectorizer.idf_, dtype=torch.float32),
            "linear_state_dict": self.linear.state_dict(),
        }

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load either the full exported checkpoint or a plain torch state dict."""
        if isinstance(state_dict, dict) and "linear_state_dict" in state_dict:
            config = state_dict.get("model_config", {})
            self.max_word_features = config.get(
                "max_word_features", self.max_word_features
            )
            self.max_char_features = config.get(
                "max_char_features", self.max_char_features
            )
            self.word_ngram_range = tuple(
                config.get("word_ngram_range", self.word_ngram_range)
            )
            self.char_ngram_range = tuple(
                config.get("char_ngram_range", self.char_ngram_range)
            )
            self.word_min_df = config.get("word_min_df", self.word_min_df)
            self.char_min_df = config.get("char_min_df", self.char_min_df)

            self._restore_vectorizer(
                self.word_vectorizer,
                state_dict["word_vocabulary"],
                state_dict["word_idf"],
            )
            self._restore_vectorizer(
                self.char_vectorizer,
                state_dict["char_vocabulary"],
                state_dict["char_idf"],
            )

            input_dim = (
                len(self.word_vectorizer.vocabulary_)
                + len(self.char_vectorizer.vocabulary_)
            )
            self.linear = nn.Linear(input_dim, 1)
            result = self.linear.load_state_dict(
                state_dict["linear_state_dict"], strict=strict, assign=assign
            )
            self.vectorizer_ready = True
            return result

        if isinstance(state_dict, dict) and "linear.weight" in state_dict:
            input_dim = state_dict["linear.weight"].shape[1]
            self.linear = nn.Linear(input_dim, 1)
            return super().load_state_dict(state_dict, strict=False, assign=assign)

        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _load_checkpoint_file(self, checkpoint_path: Path) -> bool:
        """Load model.pt from a path. Return True if a full checkpoint loaded."""
        try:
            try:
                checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=False
                )
            except TypeError:
                checkpoint = torch.load(checkpoint_path, map_location="cpu")

            self.load_state_dict(checkpoint, strict=False)
            return self.linear is not None and self.vectorizer_ready
        except Exception:
            return False

    def _try_auto_load_checkpoint(self) -> None:
        """Try to load model.pt from the submission directory automatically."""
        if self._autoload_attempted:
            return
        self._autoload_attempted = True

        candidates = [
            Path(__file__).resolve().with_name("model.pt"),
            Path.cwd() / "model.pt",
        ]

        for checkpoint_path in candidates:
            if checkpoint_path.exists() and self._load_checkpoint_file(checkpoint_path):
                break

    def texts_to_tfidf_tensor(
        self,
        texts: Sequence[str],
        device: Union[str, torch.device, None] = None,
    ) -> torch.Tensor:
        if not self.vectorizer_ready:
            self._try_auto_load_checkpoint()

        if not self.vectorizer_ready:
            raise RuntimeError(
                "TF-IDF vectorizer is not fitted. The submitted model.pt must be "
                "saved with model.export_state(), not only model.state_dict()."
            )

        if not isinstance(texts, (list, tuple)):
            texts = list(texts)

        x_word = self.word_vectorizer.transform(texts).astype(np.float32).toarray()
        x_char = self.char_vectorizer.transform(texts).astype(np.float32).toarray()
        x = np.hstack([x_word, x_char]).astype(np.float32)
        x = torch.from_numpy(x)

        if device is not None:
            x = x.to(device)

        return x

    def forward(self, batch: Sequence[str]) -> torch.Tensor:
        if self.linear is None:
            self._try_auto_load_checkpoint()

        if self.linear is None:
            raise RuntimeError(
                "Linear layer is not initialized. The evaluator could not load "
                "a compatible model.pt checkpoint."
            )

        device = self.linear.weight.device
        x = self.texts_to_tfidf_tensor(batch, device=device)
        logits = self.linear(x).squeeze(-1)
        return logits

    @torch.no_grad()
    def predict_proba(self, batch: Sequence[str]) -> torch.Tensor:
        self.eval()
        logits = self.forward(batch)
        probs = torch.sigmoid(logits)
        return probs

    @torch.no_grad()
    def predict(self, batch: Sequence[str]):
        probs = self.predict_proba(batch)
        preds = (probs >= 0.5).long()
        return preds.cpu().numpy()


class NewsClassifier(Model):
    pass


def get_model():
    return Model(auto_load=True)
