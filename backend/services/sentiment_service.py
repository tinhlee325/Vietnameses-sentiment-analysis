from backend.models.sentiment_model import MODEL_CONFIGS, load_model_by_key
from backend.utils.text_preprocessing import clean_text, replace_teencode


class SentimentService:
    """Connect the web layer to preprocessing and trained ML models."""

    def __init__(self):
        # Load once at startup so each request does not read models from disk.
        self.models = {
            model_key: load_model_by_key(model_key)
            for model_key in MODEL_CONFIGS
        }

    def list_models(self):
        """Return all models available on the web interface."""
        return [
            {"key": key, "name": config["name"]}
            for key, config in MODEL_CONFIGS.items()
        ]

    def has_model(self, model_key: str) -> bool:
        """Check whether a model key is supported."""
        return model_key in MODEL_CONFIGS

    def predict(self, model_key: str, comment: str) -> dict:
        """Clean a comment and predict its sentiment."""
        cleaned_comment = clean_text(comment)
        prediction = self.models[model_key].predict([cleaned_comment])[0]

        return {
            "model_key": model_key,
            "model_name": MODEL_CONFIGS[model_key]["name"],
            "comment": comment,
            "clean_comment": cleaned_comment,
            "sentiment": prediction,
        }

    def preprocess(self, text: str) -> dict:
        """Return the teencode replacement and fully cleaned text."""
        return {
            "text": text,
            "replaced_text": replace_teencode(text.lower()),
            "cleaned_text": clean_text(text),
        }
